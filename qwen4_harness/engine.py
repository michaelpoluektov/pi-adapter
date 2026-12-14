"""Line-IPC client for `qwen4-engine --serve` (radeon-slop-engine)."""
from __future__ import annotations

import collections
import hashlib
import os
import shlex
import subprocess
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol


class EngineError(RuntimeError):
    """Raised on an engine protocol error or unexpected exit."""

    def __init__(self, message: str, code: str = "engine_error") -> None:
        super().__init__(message)
        self.code = code


@dataclass
class EngineInfo:
    max_ctx: int = 8192
    kv_pages: int = 0
    chunk: int = 1024
    vocab: int = 248320
    spec: str = "off"
    images: bool = False
    model: str = ""
    raw_info: dict[str, str] = field(default_factory=dict)


@dataclass
class PrefillResult:
    pos: int
    ms: float
    tps: float


@dataclass
class DecodeResult:
    tokens: list[int]
    made: int
    finish_reason: str  # "stop" | "length" | "cancel" | "oom" | "nonfinite"
    decode_ms: float
    tps: float


@dataclass
class SaveResult:
    bytes_written: int
    ms: float
    pages_written: int = 0
    total_pages: int = 0


@dataclass
class LoadResult:
    pos: int
    ms: float
    pages_loaded: int = 0


class EngineClient(Protocol):
    info: EngineInfo
    model_fingerprint: str

    def prefill(self, slot: int, ids: list[int], images: list[str] | None = None) -> PrefillResult: ...

    def decode(
        self,
        slot: int,
        max_new: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 20,
        min_p: float = 0.0,
        seed: int = 0,
        spec: int = -1,
        stop_ids: list[int] | None = None,
        on_token: Callable[[int], None] | None = None,
        abort_event: threading.Event | None = None,
    ) -> DecodeResult: ...

    def slot_reset(self, slot: int) -> None: ...
    def slot_truncate(self, slot: int, new_pos: int) -> int: ...
    def gdn_save(self, slot: int, path: str | Path) -> SaveResult: ...
    def gdn_load(self, slot: int, path: str | Path) -> LoadResult: ...
    def kv_save(self, slot: int, path: str | Path, from_page: int = 0) -> SaveResult: ...
    def kv_load(self, slot: int, path: str | Path, pages: int = -1) -> LoadResult: ...
    def mem_stats(self) -> dict[str, str]: ...
    def vision_status(self) -> dict[str, str]: ...
    def close(self) -> None: ...


@dataclass
class EngineLaunchConfig:
    engine_bin: str
    model_path: str
    ple_path: str | None = None
    ple_io: str = "direct"
    embed_io: str = "disk"
    mtp_path: str | None = None
    vision_path: str | None = None
    pool_mib: int = 18432
    kv_format: str = "int8"
    max_ctx: int = 32768
    chunk: int = 1024
    spec: int = 2
    lookup: int = 4
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    def build_argv(self) -> list[str]:
        cmd = [
            self.engine_bin,
            "--model",
            self.model_path,
            "--serve",
            "--pool-mib",
            str(self.pool_mib),
            "--kv",
            self.kv_format,
            "--max-ctx",
            str(self.max_ctx),
            "--chunk",
            str(self.chunk),
            "--embed-io",
            self.embed_io,
        ]
        if self.ple_path:
            cmd.extend(["--ple-gguf", self.ple_path, "--ple-io", self.ple_io])
        if self.mtp_path:
            cmd.extend(["--mtp", self.mtp_path])
            if self.spec > 0:
                cmd.extend(["--spec", str(self.spec)])
        if self.lookup > 0:
            cmd.extend(["--lookup", str(self.lookup)])
        if self.vision_path:
            cmd.extend(["--vision", self.vision_path])
        cmd.extend(self.extra_args)
        return cmd

    def fingerprint(self) -> str:
        """Stable fingerprint invalidating disk KV/GDN cache if model or KV format changes."""
        h = hashlib.sha256()
        h.update(self.kv_format.encode("utf-8"))
        mp = Path(self.model_path)
        h.update(mp.name.encode("utf-8"))
        try:
            st = mp.stat()
            h.update(f"{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
            with mp.open("rb") as f:
                h.update(f.read(65536))
        except OSError:
            h.update(str(mp).encode("utf-8"))
        return h.hexdigest()[:16]


def _pct_encode_path(p: str | Path) -> str:
    # q4_serve parses whitespace-separated tokens and percent-decodes paths.
    s = str(p)
    return urllib.parse.quote(s, safe="/:@.-_~")


def _parse_kv_pairs(parts: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for w in parts:
        if "=" in w:
            k, v = w.split("=", 1)
            out[k] = v
    return out


class SubprocessEngine:
    """Thread-safe subprocess supervisor for `qwen4-engine --serve`."""

    def __init__(self, cfg: EngineLaunchConfig, ready_timeout_s: float = 180.0) -> None:
        self.cfg = cfg
        self.model_fingerprint = cfg.fingerprint()
        self.info = EngineInfo(max_ctx=cfg.max_ctx, chunk=cfg.chunk)
        self._lock = threading.Lock()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=120)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._start(ready_timeout_s)

    def _start(self, ready_timeout_s: float) -> None:
        argv = self.cfg.build_argv()
        env = os.environ.copy()
        env.update(self.cfg.env)
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self._proc.stderr is not None
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,), daemon=True
        )
        self._stderr_thread.start()

        deadline = time.monotonic() + ready_timeout_s
        while True:
            if time.monotonic() > deadline:
                self.close()
                raise EngineError(f"Engine timed out waiting for READY ({shlex.join(argv)})")
            line = self._readline()
            if line.startswith("INFO "):
                kv = _parse_kv_pairs(line.split()[1:])
                self.info.raw_info = kv
                self.info.model = kv.get("model", "")
                self.info.spec = kv.get("spec", "off")
                self.info.images = kv.get("images", "0") == "1"
                if "kv_pages" in kv:
                    self.info.kv_pages = int(kv["kv_pages"])
                if "chunk" in kv:
                    self.info.chunk = int(kv["chunk"])
                if "vocab" in kv:
                    self.info.vocab = int(kv["vocab"])
            elif line.startswith("READY "):
                toks = line.split()
                if len(toks) >= 2:
                    self.info.max_ctx = int(toks[1])
                return
            elif line.startswith("ERR "):
                raise EngineError(f"Engine failed during startup: {line}")

    def _drain_stderr(self, pipe) -> None:
        try:
            for line in pipe:
                self._stderr_tail.append(line.rstrip("\n"))
        except Exception:
            pass

    def _stderr_summary(self) -> str:
        if not self._stderr_tail:
            return "(no stderr)"
        return "\n".join(list(self._stderr_tail)[-15:])

    def _send(self, line: str) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise EngineError(f"Engine process not running:\n{self._stderr_summary()}")
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    def _readline(self) -> str:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise EngineError("Engine process not initialized")
        line = proc.stdout.readline()
        if not line:
            rc = proc.poll()
            raise EngineError(f"Engine EOF (rc={rc}):\n{self._stderr_summary()}")
        return line.rstrip("\r\n")

    @staticmethod
    def _raise_err(line: str) -> None:
        code = "oom_kv_pages" if "OOM_KV_PAGES" in line else "engine_error"
        raise EngineError(line, code=code)

    def prefill(self, slot: int, ids: list[int], images: list[str] | None = None) -> PrefillResult:
        if not ids:
            raise EngineError("PREFILL requires at least 1 token id")
        with self._lock:
            parts = ["PREFILL", str(slot)]
            for img in images or []:
                parts.append(f"image={_pct_encode_path(img)}")
            parts.append(",".join(str(t) for t in ids))
            self._send(" ".join(parts))
            while True:
                line = self._readline()
                if line.startswith("PP "):
                    continue
                if line.startswith("PREFILLED "):
                    toks = line.split()
                    return PrefillResult(pos=int(toks[2]), ms=float(toks[3]), tps=float(toks[4]))
                if line.startswith("ERR "):
                    self._raise_err(line)

    def decode(
        self,
        slot: int,
        max_new: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 20,
        min_p: float = 0.0,
        seed: int = 0,
        spec: int = -1,
        stop_ids: list[int] | None = None,
        on_token: Callable[[int], None] | None = None,
        abort_event: threading.Event | None = None,
    ) -> DecodeResult:
        with self._lock:
            parts = [
                "DECODE",
                str(slot),
                str(max(1, max_new)),
                f"temp={temperature:.6g}",
                f"top_p={top_p:.6g}",
                f"top_k={int(top_k)}",
                f"min_p={min_p:.6g}",
            ]
            if seed:
                parts.append(f"seed={int(seed)}")
            if spec in (0, 1):
                parts.append(f"spec={spec}")
            if stop_ids:
                parts.append("stop=" + ",".join(str(x) for x in stop_ids))
            self._send(" ".join(parts))

            stop_sent = False
            stop_watcher_done = threading.Event()

            def _watch_abort() -> None:
                nonlocal stop_sent
                if abort_event is None:
                    return
                while not stop_watcher_done.is_set():
                    if abort_event.wait(timeout=0.02):
                        if not stop_watcher_done.is_set() and not stop_sent:
                            stop_sent = True
                            try:
                                self._send(f"STOP {slot}")
                            except Exception:
                                pass
                        return

            watcher: threading.Thread | None = None
            if abort_event is not None:
                watcher = threading.Thread(target=_watch_abort, daemon=True)
                watcher.start()

            tokens: list[int] = []
            try:
                while True:
                    line = self._readline()
                    if line.startswith("T "):
                        toks = line.split()
                        tid = int(toks[2])
                        tokens.append(tid)
                        if on_token is not None:
                            on_token(tid)
                    elif line.startswith("DONE "):
                        # q4_serve.hpp:766 -> DONE <slot> <made> <decode_ms> <finish>
                        toks = line.split()
                        made = int(toks[2])
                        dec_ms = float(toks[3])
                        reason = toks[4]
                        tps = made / max(1e-9, dec_ms / 1000.0)
                        return DecodeResult(
                            tokens=tokens,
                            made=made,
                            finish_reason=reason,
                            decode_ms=dec_ms,
                            tps=tps,
                        )
                    elif line.startswith("ERR "):
                        if "OOM_KV_PAGES" in line:
                            # Engine still emits DONE ... oom right after ERR OOM_KV_PAGES
                            continue
                        self._raise_err(line)
            finally:
                stop_watcher_done.set()
                if watcher is not None:
                    watcher.join(timeout=0.2)

    def slot_reset(self, slot: int) -> None:
        with self._lock:
            self._send(f"SLOT_RESET {slot}")
            line = self._readline()
            if not line.startswith("OK SLOT_RESET"):
                self._raise_err(line)

    def slot_truncate(self, slot: int, new_pos: int) -> int:
        with self._lock:
            self._send(f"SLOT_TRUNCATE {slot} {new_pos}")
            line = self._readline()
            if not line.startswith("OK SLOT_TRUNCATE"):
                self._raise_err(line)
            toks = line.split()
            return int(toks[4]) if len(toks) >= 5 else 0

    def gdn_save(self, slot: int, path: str | Path) -> SaveResult:
        with self._lock:
            self._send(f"GDN_SAVE {slot} {_pct_encode_path(path)}")
            line = self._readline()
            if not line.startswith("OK GDN_SAVE"):
                self._raise_err(line)
            toks = line.split()
            return SaveResult(bytes_written=int(toks[3]), ms=float(toks[4]))

    def gdn_load(self, slot: int, path: str | Path) -> LoadResult:
        with self._lock:
            self._send(f"GDN_LOAD {slot} {_pct_encode_path(path)}")
            line = self._readline()
            if not line.startswith("OK GDN_LOAD"):
                self._raise_err(line)
            toks = line.split()
            return LoadResult(pos=int(toks[3]), ms=float(toks[4]))

    def kv_save(self, slot: int, path: str | Path, from_page: int = 0) -> SaveResult:
        with self._lock:
            cmd = f"KV_SAVE {slot} {_pct_encode_path(path)}"
            if from_page > 0:
                cmd += f" from_page={from_page}"
            self._send(cmd)
            line = self._readline()
            if not line.startswith("OK KV_SAVE"):
                self._raise_err(line)
            # OK KV_SAVE <slot> <written> <total> <bytes> <ms>
            toks = line.split()
            return SaveResult(
                pages_written=int(toks[3]),
                total_pages=int(toks[4]),
                bytes_written=int(toks[5]),
                ms=float(toks[6]),
            )

    def kv_load(self, slot: int, path: str | Path, pages: int = -1) -> LoadResult:
        with self._lock:
            cmd = f"KV_LOAD {slot} {_pct_encode_path(path)}"
            if pages > 0:
                cmd += f" pages={pages}"
            self._send(cmd)
            line = self._readline()
            if not line.startswith("OK KV_LOAD"):
                self._raise_err(line)
            # OK KV_LOAD <slot> <loaded> <pos> <ms>
            toks = line.split()
            return LoadResult(pages_loaded=int(toks[3]), pos=int(toks[4]), ms=float(toks[5]))

    def mem_stats(self) -> dict[str, str]:
        with self._lock:
            self._send("MEM_STATS")
            line = self._readline()
            if not line.startswith("MEM "):
                self._raise_err(line)
            return _parse_kv_pairs(line.split()[1:])

    def vision_status(self) -> dict[str, str]:
        with self._lock:
            self._send("VISION_STATUS")
            line = self._readline()
            if not line.startswith("VISION "):
                self._raise_err(line)
            return _parse_kv_pairs(line.split()[1:])

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=5.0)
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
