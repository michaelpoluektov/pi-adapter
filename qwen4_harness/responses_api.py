"""Stateful OpenAI Responses API (`/v1/responses`) execution engine.

No Chat Completions endpoint — state is managed explicitly via `previous_response_id`
backed by `StateStore` (SQLite DAG + append-only `.kv` + checkpoint `.gdn`).
"""
from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .engine import EngineClient, EngineError
from .manager import EngineManager, InsufficientMemoryError
from .qwen4_format import (
    ParsedToolCall,
    Qwen4StreamParser,
    encode_delta_prompt,
    encode_full_prompt,
    normalize_effort,
)
from .state_store import ResponseNotFoundError, StateStore
from .tokenizer import Qwen4Tokenizer


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        code: str = "invalid_request_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.details = details

    def to_body(self) -> dict[str, Any]:
        err: dict[str, Any] = {
            "message": self.message,
            "type": "invalid_request_error" if self.status < 500 else "server_error",
            "code": self.code,
        }
        if self.details is not None:
            err["details"] = self.details
        return {"error": err}


@dataclass
class HarnessConfig:
    model_id: str = "qwen4-35b-a3b-compact"
    default_effort: str = "high"
    default_max_output_tokens: int = 8192
    default_temperature: float = 1.0
    default_top_p: float = 0.95
    default_top_k: int = 20
    default_min_p: float = 0.0
    default_spec: int = 1


EmitSseFn = Callable[[str, dict[str, Any]], None]


class ResponsesService:
    """Handles `/v1/responses`, `/v1/models`, and `/health`."""

    def __init__(
        self,
        *,
        engine: EngineClient,
        tokenizer: Qwen4Tokenizer,
        store: StateStore,
        config: HarnessConfig | None = None,
        manager: EngineManager | None = None,
    ) -> None:
        self.engine = engine
        self.manager = manager if manager is not None else (engine if isinstance(engine, EngineManager) else None)
        self.tok = tokenizer
        self.store = store
        self.cfg = config or HarnessConfig()
        # Serializes active GPU slot-0 turns and engine load/unload; GET/HEAD stay lock-free.
        self._exec_lock = self.manager.exec_lock if self.manager is not None else threading.Lock()
        if self.manager is not None:
            self.manager.add_before_unload_hook(self._on_before_engine_unload)

    def _on_before_engine_unload(self) -> None:
        try:
            self.store.flush_hot_slot()
        finally:
            self.store.invalidate_hot_slot()

    def engine_status(self) -> dict[str, Any]:
        if self.manager is not None:
            return self.manager.status_payload()
        return {
            "loaded": True,
            "active_leases": 0,
            "leases": [],
            "lease_grace_s": 0.0,
            "grace_remaining_s": 0.0,
            "idle_timeout_s": 0.0,
            "loaded_at": None,
            "load_count": 1,
            "unload_count": 0,
            "last_unload_reason": None,
            "memory": None,
        }

    def acquire_lease(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ApiError(400, "Request body must be a JSON object")
        client_id = str(body.get("client_id") or "").strip()
        if not client_id:
            raise ApiError(400, "`client_id` must be a non-empty string")
        ttl_raw = body.get("ttl_s")
        ttl_s = float(ttl_raw) if ttl_raw is not None else None
        load = bool(body.get("load", True))
        force = bool(body.get("force", False))
        if self.manager is None:
            return self.engine_status()
        try:
            return self.manager.acquire_lease(client_id, ttl_s=ttl_s, load=load, force=force)
        except InsufficientMemoryError as exc:
            raise ApiError(507, str(exc), code=exc.code, details=exc.check.to_dict()) from exc
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        except EngineError as exc:
            raise ApiError(500, str(exc), code=exc.code) from exc

    def release_lease(self, client_id: str, *, immediate: bool = False) -> dict[str, Any]:
        if self.manager is None:
            return self.engine_status()
        return self.manager.release_lease(client_id, immediate=immediate)

    def unload_engine(self) -> dict[str, Any]:
        if self.manager is None:
            return {"unloaded": False, "status": self.engine_status()}
        unloaded = self.manager.unload(reason="manual", clear_leases=True, blocking=True)
        return {"unloaded": unloaded, "status": self.manager.status_payload()}

    def models_payload(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.cfg.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local",
                    "context_window": self.engine.info.max_ctx,
                    "spec": self.engine.info.spec,
                    "vision": self.engine.info.images,
                }
            ],
        }

    def health_payload(self) -> dict[str, Any]:
        loaded = self.manager.is_loaded if self.manager is not None else True
        mem = {}
        vision = {}
        if loaded and self._exec_lock.acquire(blocking=False):
            try:
                if self.manager is None or self.manager.is_loaded:
                    mem = self.engine.mem_stats()
                    vision = self.engine.vision_status()
            except Exception:
                pass
            finally:
                self._exec_lock.release()
        return {
            "status": "ok",
            "model": self.cfg.model_id,
            "tokenizer_backend": self.tok.backend,
            "engine_loaded": loaded,
            "engine": self.engine_status(),
            "max_ctx": self.engine.info.max_ctx,
            "spec": self.engine.info.spec,
            "hot_response_id": self.store.hot_response_id,
            "disk_cache_bytes": self.store.disk_usage_bytes(),
            "mem": mem,
            "vision": vision,
        }

    def get_response_object(self, response_id: str) -> dict[str, Any] | None:
        if not self.store.is_resumable(response_id):
            return None
        node = self.store.get_response(response_id)
        if node is None:
            return None
        if node.response_json is not None:
            return node.response_json
        return {
            "id": node.response_id,
            "object": "response",
            "status": "completed",
            "model": self.cfg.model_id,
            "created_at": int(node.created_at),
            "output": [],
        }

    def delete_response(self, response_id: str) -> bool:
        return self.store.delete_response(response_id)

    def create_response(
        self,
        body: dict[str, Any],
        *,
        emit_sse: EmitSseFn | None = None,
        abort_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ApiError(400, "Request body must be a JSON object")

        req_model = str(body.get("model") or self.cfg.model_id)
        prev_id = body.get("previous_response_id")
        if prev_id is not None:
            prev_id = str(prev_id).strip() or None

        instructions = body.get("instructions")
        if instructions is not None and not isinstance(instructions, str):
            raise ApiError(400, "`instructions` must be a string")

        raw_input = body.get("input")
        tools = body.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ApiError(400, "`tools` must be a list")

        # Validate previous_response_id early (before acquiring GPU / starting SSE stream)
        if prev_id is not None and not self.store.is_resumable(prev_id):
            raise ApiError(
                404,
                f"Previous response '{prev_id}' was not found or has been evicted.",
                code="previous_response_not_found",
            )

        effort = normalize_effort(body.get("reasoning"), default=self.cfg.default_effort)
        max_out = int(body.get("max_output_tokens") or body.get("max_tokens") or self.cfg.default_max_output_tokens)
        max_out = max(1, max_out)

        temp_raw = body.get("temperature")
        temperature = self.cfg.default_temperature if temp_raw is None else float(temp_raw)
        top_p_raw = body.get("top_p")
        top_p = self.cfg.default_top_p if top_p_raw is None else float(top_p_raw)
        top_k_raw = body.get("top_k")
        top_k = self.cfg.default_top_k if top_k_raw is None else int(top_k_raw)
        min_p_raw = body.get("min_p")
        min_p = self.cfg.default_min_p if min_p_raw is None else float(min_p_raw)
        seed = int(body.get("seed") or 0)
        spec_val = body.get("spec")
        spec = self.cfg.default_spec if spec_val is None else int(spec_val)
        store_flag = bool(body.get("store", True))

        resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        created_at = int(time.time())

        # Temporary directory for materialized data-URI images (cleaned up right after prefill)
        img_tmpdir = Path(tempfile.mkdtemp(prefix="qwen4_img_"))
        try:
            with self._exec_lock:
                if self.manager is not None:
                    try:
                        self.manager.ensure_loaded_exec_locked(force=False, reason="request")
                    except InsufficientMemoryError as exc:
                        raise ApiError(507, str(exc), code=exc.code, details=exc.check.to_dict()) from exc
                    except EngineError as exc:
                        raise ApiError(500, str(exc), code=exc.code) from exc
                try:
                    return self._execute_locked(
                        resp_id=resp_id,
                        created_at=created_at,
                        req_model=req_model,
                        prev_id=prev_id,
                        instructions=instructions,
                        raw_input=raw_input,
                        tools=tools,
                        effort=effort,
                        max_out=max_out,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        seed=seed,
                        spec=spec,
                        store_flag=store_flag,
                        img_tmpdir=img_tmpdir,
                        emit_sse=emit_sse,
                        abort_event=abort_event,
                    )
                finally:
                    if self.manager is not None:
                        self.manager.mark_activity_done()
        finally:
            shutil.rmtree(img_tmpdir, ignore_errors=True)

    def _execute_locked(
        self,
        *,
        resp_id: str,
        created_at: int,
        req_model: str,
        prev_id: str | None,
        instructions: str | None,
        raw_input: Any,
        tools: list[dict[str, Any]] | None,
        effort: str,
        max_out: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        seed: int,
        spec: int,
        store_flag: bool,
        img_tmpdir: Path,
        emit_sse: EmitSseFn | None,
        abort_event: threading.Event | None,
    ) -> dict[str, Any]:
        # 1. Restore or reset slot 0 via StateStore
        try:
            parent, branch_id = self.store.prepare_for_request(prev_id)
        except ResponseNotFoundError as exc:
            raise ApiError(404, str(exc), code="previous_response_not_found") from exc

        # 2. Encode prompt (full initial vs pure delta)
        try:
            if parent is None:
                enc = encode_full_prompt(
                    self.tok,
                    instructions=instructions,
                    raw_input=raw_input,
                    tools=tools,
                    effort=effort,
                    image_temp_dir=img_tmpdir,
                )
                cached_tokens = 0
            else:
                # Preserve parent's effort if caller omitted reasoning
                eff = effort or parent.effort
                enc = encode_delta_prompt(
                    self.tok,
                    raw_input=raw_input,
                    effort=eff,
                    prev_ended_with_im_end=parent.ended_with_im_end,
                    image_temp_dir=img_tmpdir,
                )
                cached_tokens = parent.pos
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc

        if not enc.token_ids:
            raise ApiError(400, "Encoded prompt is empty")

        if cached_tokens + len(enc.token_ids) >= self.engine.info.max_ctx:
            raise ApiError(
                400,
                f"Context length exceeded ({cached_tokens} cached + {len(enc.token_ids)} new >= max_ctx {self.engine.info.max_ctx})",
                code="context_length_exceeded",
            )

        seq = 0

        def send(ev_type: str, payload: dict[str, Any]) -> None:
            nonlocal seq
            if emit_sse is None:
                return
            payload = dict(payload)
            payload["type"] = ev_type
            payload["sequence_number"] = seq
            seq += 1
            emit_sse(ev_type, payload)

        base_resp: dict[str, Any] = {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "in_progress",
            "model": req_model,
            "previous_response_id": prev_id,
            "output": [],
            "usage": None,
        }
        send("response.created", {"response": base_resp})
        send("response.in_progress", {"response": base_resp})

        # 3. Run PREFILL on slot 0
        try:
            pf = self.engine.prefill(0, enc.token_ids, images=enc.images or None)
        except EngineError as exc:
            self.store.invalidate_hot_slot()
            status = 507 if exc.code == "oom_kv_pages" else 500
            raise ApiError(status, str(exc), code=exc.code) from exc

        # 4. Run streaming DECODE + OpenAI Responses SSE state machine
        parser = Qwen4StreamParser(
            self.tok,
            thinking_open=(enc.effort != "off"),
            tools=tools,
        )

        output_items: list[dict[str, Any]] = []
        output_index = 0

        # Active item trackers
        rs_open = False
        rs_id = ""
        rs_idx = -1
        rs_chunks: list[str] = []

        msg_open = False
        msg_id = ""
        msg_idx = -1
        msg_chunks: list[str] = []

        tool_calls_seen: list[ParsedToolCall] = []

        def open_reasoning() -> None:
            nonlocal rs_open, rs_id, rs_idx, output_index
            if rs_open:
                return
            rs_open = True
            rs_id = f"rs_{uuid.uuid4().hex[:24]}"
            rs_idx = output_index
            output_index += 1
            send(
                "response.output_item.added",
                {
                    "output_index": rs_idx,
                    "item": {"id": rs_id, "type": "reasoning", "status": "in_progress", "summary": []},
                },
            )
            send(
                "response.reasoning_summary_part.added",
                {
                    "item_id": rs_id,
                    "output_index": rs_idx,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                },
            )

        def close_reasoning() -> None:
            nonlocal rs_open
            if not rs_open:
                return
            rs_open = False
            full_rs = "".join(rs_chunks)
            part = {"type": "summary_text", "text": full_rs}
            item = {"id": rs_id, "type": "reasoning", "status": "completed", "summary": [part]}
            send(
                "response.reasoning_summary_text.done",
                {"item_id": rs_id, "output_index": rs_idx, "summary_index": 0, "text": full_rs},
            )
            send(
                "response.reasoning_summary_part.done",
                {"item_id": rs_id, "output_index": rs_idx, "summary_index": 0, "part": part},
            )
            send("response.output_item.done", {"output_index": rs_idx, "item": item})
            output_items.append(item)

        def open_message() -> None:
            nonlocal msg_open, msg_id, msg_idx, output_index
            if msg_open:
                return
            close_reasoning()
            msg_open = True
            msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            msg_idx = output_index
            output_index += 1
            send(
                "response.output_item.added",
                {
                    "output_index": msg_idx,
                    "item": {
                        "id": msg_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
            )
            send(
                "response.content_part.added",
                {
                    "item_id": msg_id,
                    "output_index": msg_idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )

        def close_message() -> None:
            nonlocal msg_open
            if not msg_open:
                return
            msg_open = False
            full_txt = "".join(msg_chunks)
            part = {"type": "output_text", "text": full_txt, "annotations": []}
            item = {
                "id": msg_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [part],
            }
            send(
                "response.output_text.done",
                {"item_id": msg_id, "output_index": msg_idx, "content_index": 0, "text": full_txt},
            )
            send(
                "response.content_part.done",
                {"item_id": msg_id, "output_index": msg_idx, "content_index": 0, "part": part},
            )
            send("response.output_item.done", {"output_index": msg_idx, "item": item})
            output_items.append(item)

        def emit_tool_call(tc: ParsedToolCall) -> None:
            nonlocal output_index
            close_reasoning()
            close_message()
            tool_calls_seen.append(tc)
            fc_id = f"fc_{uuid.uuid4().hex[:24]}"
            idx = output_index
            output_index += 1
            in_prog = {
                "id": fc_id,
                "type": "function_call",
                "status": "in_progress",
                "call_id": tc.call_id,
                "name": tc.name,
                "arguments": "",
            }
            done_item = {
                "id": fc_id,
                "type": "function_call",
                "status": "completed",
                "call_id": tc.call_id,
                "name": tc.name,
                "arguments": tc.arguments_json,
            }
            send("response.output_item.added", {"output_index": idx, "item": in_prog})
            send(
                "response.function_call_arguments.delta",
                {"item_id": fc_id, "output_index": idx, "delta": tc.arguments_json},
            )
            send(
                "response.function_call_arguments.done",
                {"item_id": fc_id, "output_index": idx, "name": tc.name, "arguments": tc.arguments_json},
            )
            send("response.output_item.done", {"output_index": idx, "item": done_item})
            output_items.append(done_item)

        def handle_parser_events(evs) -> None:
            for ev in evs:
                if ev.kind == "reasoning_delta":
                    open_reasoning()
                    rs_chunks.append(ev.text)
                    send(
                        "response.reasoning_summary_text.delta",
                        {"item_id": rs_id, "output_index": rs_idx, "summary_index": 0, "delta": ev.text},
                    )
                elif ev.kind == "text_delta":
                    open_message()
                    msg_chunks.append(ev.text)
                    send(
                        "response.output_text.delta",
                        {"item_id": msg_id, "output_index": msg_idx, "content_index": 0, "delta": ev.text},
                    )
                elif ev.kind == "tool_call" and ev.tool_call is not None:
                    emit_tool_call(ev.tool_call)

        try:
            dec = self.engine.decode(
                0,
                max_out,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                seed=seed,
                spec=spec,
                on_token=lambda tid: handle_parser_events(parser.push_token(tid)),
                abort_event=abort_event,
            )
        except EngineError as exc:
            self.store.invalidate_hot_slot()
            status = 507 if exc.code == "oom_kv_pages" else 500
            raise ApiError(status, str(exc), code=exc.code) from exc

        handle_parser_events(parser.finish())
        close_reasoning()
        close_message()

        # Compute exact final position (q4_serve feeds all emitted tokens incl. final <|im_end|>)
        final_pos = pf.pos + len(dec.tokens)
        ended_with_im_end = bool(dec.tokens) and dec.tokens[-1] in (self.tok.id_im_end, self.tok.id_endoftext)

        if dec.finish_reason == "stop":
            resp_status = "completed"
            incomplete_details = None
        elif dec.finish_reason == "length":
            resp_status = "incomplete"
            incomplete_details = {"reason": "max_output_tokens"}
        elif dec.finish_reason == "cancel":
            resp_status = "incomplete"
            incomplete_details = {"reason": "cancelled"}
        elif dec.finish_reason == "oom":
            resp_status = "incomplete"
            incomplete_details = {"reason": "oom_kv_pages"}
        else:
            resp_status = "failed"
            incomplete_details = {"reason": dec.finish_reason}

        total_input_tokens = cached_tokens + len(enc.token_ids)
        output_tokens = len(dec.tokens)
        final_resp: dict[str, Any] = {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": resp_status,
            "incomplete_details": incomplete_details,
            "model": req_model,
            "previous_response_id": prev_id,
            "output": output_items,
            "usage": {
                "input_tokens": total_input_tokens,
                "input_tokens_details": {"cached_tokens": cached_tokens},
                "output_tokens": output_tokens,
                "output_tokens_details": {"reasoning_tokens": parser.reasoning_tokens},
                "total_tokens": total_input_tokens + output_tokens,
            },
            "metadata": {
                "branch_id": branch_id,
                "slot_pos": final_pos,
                "prefill_ms": round(pf.ms, 2),
                "prefill_tps": round(pf.tps, 1),
                "decode_ms": round(dec.decode_ms, 2),
                "decode_tps": round(dec.tps, 2),
            },
        }

        # 5. Commit DAG node & apply harness checkpoint policy (only when slot state is valid)
        if store_flag and dec.finish_reason not in ("oom", "nonfinite"):
            turn_delta_tokens = enc.token_ids + dec.tokens
            self.store.commit_response(
                response_id=resp_id,
                parent_id=parent.response_id if parent else None,
                branch_id=branch_id,
                pos=final_pos,
                ended_with_im_end=ended_with_im_end,
                delta_tokens=turn_delta_tokens,
                effort=enc.effort,
                has_tool_calls=bool(tool_calls_seen),
                response_json=final_resp,
            )
        elif dec.finish_reason in ("oom", "nonfinite"):
            self.store.invalidate_hot_slot()

        terminal_event = "response.completed" if resp_status == "completed" else "response.incomplete"
        send(terminal_event, {"response": final_resp})
        return final_resp
