"""Threaded HTTP/1.1 + SSE server exposing stateful `/v1/responses`."""
from __future__ import annotations

import json
import logging
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .responses_api import ApiError, ResponsesService

log = logging.getLogger("qwen4_harness.server")


def create_http_server(
    host: str,
    port: int,
    service: ResponsesService,
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            log.info("%s - %s", self.address_string(), fmt % args)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            if not raw.strip():
                return {}
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
            return body

        def _parse_path(self) -> str:
            return urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"

        def do_HEAD(self) -> None:
            path = self._parse_path()
            if path.startswith("/v1/responses/"):
                rid = urllib.parse.unquote(path[len("/v1/responses/") :])
                exists = service.get_response_object(rid) is not None
                self.send_response(200 if exists else 404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:
            path = self._parse_path()
            if path == "/health":
                self._send_json(200, service.health_payload())
                return
            if path == "/v1/engine/status":
                self._send_json(200, service.engine_status())
                return
            if path == "/v1/models":
                self._send_json(200, service.models_payload())
                return
            if path.startswith("/v1/responses/"):
                rid = urllib.parse.unquote(path[len("/v1/responses/") :])
                obj = service.get_response_object(rid)
                if obj is None:
                    self._send_json(
                        404,
                        ApiError(404, f"Response '{rid}' not found", code="response_not_found").to_body(),
                    )
                    return
                self._send_json(200, obj)
                return
            self._send_json(404, ApiError(404, f"Not found: {path}", code="not_found").to_body())

        def do_DELETE(self) -> None:
            path = self._parse_path()
            if path.startswith("/v1/engine/leases/"):
                cid = urllib.parse.unquote(path[len("/v1/engine/leases/") :])
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                immediate = qs.get("immediate", ["0"])[0] in ("1", "true", "yes")
                self._send_json(200, service.release_lease(cid, immediate=immediate))
                return
            if path.startswith("/v1/responses/"):
                rid = urllib.parse.unquote(path[len("/v1/responses/") :])
                ok = service.delete_response(rid)
                if not ok:
                    self._send_json(
                        404,
                        ApiError(404, f"Response '{rid}' not found", code="response_not_found").to_body(),
                    )
                    return
                self._send_json(200, {"id": rid, "object": "response.deleted", "deleted": True})
                return
            self._send_json(404, ApiError(404, f"Not found: {path}", code="not_found").to_body())

        def do_POST(self) -> None:
            path = self._parse_path()
            if path == "/v1/engine/leases":
                try:
                    body = self._read_json_body()
                except Exception as exc:
                    self._send_json(400, ApiError(400, f"Malformed JSON body: {exc}").to_body())
                    return
                try:
                    status = service.acquire_lease(body)
                    self._send_json(200, status)
                except ApiError as exc:
                    self._send_json(exc.status, exc.to_body())
                except Exception as exc:
                    log.exception("Unhandled error in POST /v1/engine/leases")
                    self._send_json(500, ApiError(500, str(exc), code="internal_error").to_body())
                return

            if path == "/v1/engine/unload":
                try:
                    self._send_json(200, service.unload_engine())
                except ApiError as exc:
                    self._send_json(exc.status, exc.to_body())
                except Exception as exc:
                    log.exception("Unhandled error in POST /v1/engine/unload")
                    self._send_json(500, ApiError(500, str(exc), code="internal_error").to_body())
                return

            if path != "/v1/responses":
                self._send_json(
                    404,
                    ApiError(
                        404,
                        f"Unsupported endpoint '{path}'. Only stateful POST /v1/responses and /v1/engine/* are enabled.",
                        code="not_found",
                    ).to_body(),
                )
                return

            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, ApiError(400, f"Malformed JSON body: {exc}").to_body())
                return

            stream = bool(body.get("stream", False))
            if not stream:
                try:
                    resp = service.create_response(body)
                    self._send_json(200, resp)
                except ApiError as exc:
                    self._send_json(exc.status, exc.to_body())
                except Exception as exc:
                    log.exception("Unhandled error in POST /v1/responses")
                    self._send_json(500, ApiError(500, str(exc), code="internal_error").to_body())
                return

            # Validate `previous_response_id` before sending 200 SSE headers so client sees proper 404.
            prev_id = body.get("previous_response_id")
            if prev_id is not None:
                prev_id_s = str(prev_id).strip() or None
                if prev_id_s and not service.store.is_resumable(prev_id_s):
                    self._send_json(
                        404,
                        ApiError(
                            404,
                            f"Previous response '{prev_id_s}' was not found or has been evicted.",
                            code="previous_response_not_found",
                        ).to_body(),
                    )
                    return

            abort = threading.Event()
            headers_sent = False

            def ensure_sse_headers() -> None:
                nonlocal headers_sent
                if headers_sent:
                    return
                headers_sent = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

            def emit_sse(ev_type: str, payload: dict[str, Any]) -> None:
                if abort.is_set():
                    return
                ensure_sse_headers()
                frame = f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(frame)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    abort.set()

            try:
                service.create_response(body, emit_sse=emit_sse, abort_event=abort)
            except ApiError as exc:
                if not headers_sent:
                    self._send_json(exc.status, exc.to_body())
                else:
                    emit_sse("error", exc.to_body())
            except Exception as exc:
                log.exception("Unhandled SSE error in POST /v1/responses")
                if not headers_sent:
                    self._send_json(500, ApiError(500, str(exc), code="internal_error").to_body())
                else:
                    emit_sse("error", ApiError(500, str(exc), code="internal_error").to_body())

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _Server((host, port), Handler)
