"""On-demand `qwen4-engine` lifecycle manager with session leases and RAM pre-flight checks.

Responsibilities:
- Keeps `qwen4-harness` resident at ~40 MiB while no `pi` session holds a lease.
- Tracks refcounted, TTL-heartbeated leases per client (`POST /v1/engine/leases`,
  `DELETE /v1/engine/leases/{client_id}`).
- Performs a `/proc/meminfo` pre-flight check before spawning `qwen4-engine` so
  insufficient RAM returns a clean HTTP 507 payload (allowing `pi` to prompt with
  Retry / Load anyway / Cancel) instead of triggering OOM or swap thrashing.
- Flushes any uncheckpointed active KV/GDN slot via `on_before_unload` before
  exiting `qwen4-engine`, guaranteeing full reclamation of pinned UMA/GTT memory.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .engine import (
    DecodeResult,
    EngineClient,
    EngineError,
    EngineInfo,
    EngineLaunchConfig,
    LoadResult,
    PrefillResult,
    SaveResult,
    SubprocessEngine,
)

log = logging.getLogger("qwen4_harness.manager")


@dataclass(frozen=True)
class MemoryCheck:
    mem_total_mib: int
    mem_available_mib: int
    swap_free_mib: int
    required_mib: int
    headroom_mib: int
    threshold_mib: int
    shortfall_mib: int
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mem_total_mib": self.mem_total_mib,
            "mem_available_mib": self.mem_available_mib,
            "swap_free_mib": self.swap_free_mib,
            "required_mib": self.required_mib,
            "headroom_mib": self.headroom_mib,
            "threshold_mib": self.threshold_mib,
            "shortfall_mib": self.shortfall_mib,
            "ok": self.ok,
        }


class InsufficientMemoryError(EngineError):
    """Raised when host `MemAvailable` is below `required_mib + headroom_mib`."""

    def __init__(self, check: MemoryCheck) -> None:
        self.check = check
        msg = (
            f"Insufficient available RAM to load model: need {check.threshold_mib} MiB "
            f"({check.required_mib} MiB model + {check.headroom_mib} MiB headroom), "
            f"{check.mem_available_mib} MiB available (short by {check.shortfall_mib} MiB)."
        )
        super().__init__(msg, code="insufficient_memory")


def read_proc_meminfo(path: str | Path = "/proc/meminfo") -> dict[str, int]:
    """Read key memory counters from `/proc/meminfo`, returning values in MiB."""
    wanted = ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree")
    out: dict[str, int] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                if k in wanted:
                    parts = rest.strip().split()
                    if parts:
                        out[k] = int(parts[0]) // 1024
    except OSError:
        return {}
    return out


def estimate_required_mib(cfg: EngineLaunchConfig, override_mib: int = 0) -> int:
    """Estimate resident OS RAM (MiB) needed by `qwen4-engine` for `cfg`."""
    if override_mib > 0:
        return int(override_mib)

    mib = 0
    try:
        model_mib = Path(cfg.model_path).stat().st_size // (1024 * 1024)
        # With `--embed-io disk`, ~920 MiB of `embed_tokens` stays on NVMe (8 MiB LRU in RAM).
        if cfg.embed_io == "disk":
            model_mib = max(0, model_mib - 920)
        mib += model_mib
    except OSError:
        mib += max(0, cfg.pool_mib - 1536)

    if cfg.mtp_path:
        try:
            mib += Path(cfg.mtp_path).stat().st_size // (1024 * 1024)
        except OSError:
            mib += 360

    # KV cache + GDN states + prefill scratch + HIP/ROCm runtime overhead.
    # Empirically ~3300 MiB above disk-offloaded weights for Compact-v3 + int8 KV @ 32K ctx (~16.86 GiB total).
    kv_scale = 2.0 if cfg.kv_format == "fp16" else 1.0
    ctx_scale = max(1.0, cfg.max_ctx / 32768.0)
    overhead_mib = int(2700 + 600 * kv_scale * ctx_scale)
    mib += overhead_mib

    return max(256, min(mib, cfg.pool_mib + 512))


class EngineManager:
    """On-demand supervisor implementing `EngineClient` with refcounted leases and RAM checks."""

    def __init__(
        self,
        launch_cfg: EngineLaunchConfig,
        *,
        exec_lock: threading.Lock | None = None,
        engine_factory: Callable[[EngineLaunchConfig], EngineClient] | None = None,
        meminfo_reader: Callable[[], dict[str, int]] | None = None,
        ram_headroom_mib: int = 1536,
        required_ram_mib: int = 0,
        lease_grace_s: float = 15.0,
        idle_timeout_s: float = 0.0,
        default_lease_ttl_s: float = 60.0,
        eager_load: bool = False,
        watchdog_interval_s: float = 2.0,
    ) -> None:
        self.cfg = launch_cfg
        self.exec_lock = exec_lock or threading.Lock()
        self._engine_factory = engine_factory or SubprocessEngine
        self._meminfo_reader = meminfo_reader or read_proc_meminfo
        self.ram_headroom_mib = max(0, int(ram_headroom_mib))
        self.required_ram_mib = estimate_required_mib(launch_cfg, override_mib=required_ram_mib)
        self.lease_grace_s = max(0.0, float(lease_grace_s))
        self.idle_timeout_s = max(0.0, float(idle_timeout_s))
        self.default_lease_ttl_s = max(5.0, float(default_lease_ttl_s))
        self._watchdog_interval_s = max(0.05, float(watchdog_interval_s))

        self.model_fingerprint = launch_cfg.fingerprint()
        self._static_info = EngineInfo(
            max_ctx=launch_cfg.max_ctx,
            kv_pages=0,
            chunk=launch_cfg.chunk,
            vocab=248320,
            spec="mtp" if (launch_cfg.mtp_path and launch_cfg.spec > 0) else "off",
            images=bool(launch_cfg.vision_path),
            model=Path(launch_cfg.model_path).name,
        )

        self._state_lock = threading.RLock()
        self._engine: EngineClient | None = None
        self._leases: dict[str, float] = {}
        self._last_activity_mono: float = time.monotonic()
        self._last_zero_leases_mono: float | None = None
        self._loaded_at: float | None = None
        self._load_count: int = 0
        self._unload_count: int = 0
        self._last_unload_reason: str | None = None
        self._before_unload_hooks: list[Callable[[], None]] = []

        self._stop_event = threading.Event()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop,
            name="qwen4-engine-watchdog",
            daemon=True,
        )
        self._watchdog.start()

        if eager_load:
            self.ensure_loaded(force=False, reason="startup")

    def add_before_unload_hook(self, fn: Callable[[], None]) -> None:
        with self._state_lock:
            self._before_unload_hooks.append(fn)

    @property
    def info(self) -> EngineInfo:
        with self._state_lock:
            if self._engine is not None:
                return self._engine.info
            return self._static_info

    @property
    def is_loaded(self) -> bool:
        with self._state_lock:
            return self._engine is not None

    def check_memory(self) -> MemoryCheck:
        mi = self._meminfo_reader()
        total = int(mi.get("MemTotal", 0))
        avail = int(mi.get("MemAvailable", mi.get("MemFree", 0)))
        swap_free = int(mi.get("SwapFree", 0))
        req = self.required_ram_mib
        headroom = self.ram_headroom_mib
        threshold = req + headroom
        # If `/proc/meminfo` is unavailable (non-Linux test), don't spuriously block.
        if total <= 0 and avail <= 0:
            ok = True
            shortfall = 0
        else:
            ok = avail >= threshold
            shortfall = max(0, threshold - avail)
        return MemoryCheck(
            mem_total_mib=total,
            mem_available_mib=avail,
            swap_free_mib=swap_free,
            required_mib=req,
            headroom_mib=headroom,
            threshold_mib=threshold,
            shortfall_mib=shortfall,
            ok=ok,
        )

    def _prune_expired_leases_locked(self, now: float) -> None:
        expired = [cid for cid, exp in self._leases.items() if now >= exp]
        for cid in expired:
            self._leases.pop(cid, None)
            log.info("Engine lease expired: client_id=%s (active=%d)", cid, len(self._leases))
        if not self._leases and self._engine is not None and self._last_zero_leases_mono is None:
            self._last_zero_leases_mono = now

    def active_lease_count(self) -> int:
        with self._state_lock:
            self._prune_expired_leases_locked(time.monotonic())
            return len(self._leases)

    def status_payload(self) -> dict[str, Any]:
        with self._state_lock:
            now = time.monotonic()
            self._prune_expired_leases_locked(now)
            loaded = self._engine is not None
            lease_ids = sorted(self._leases.keys())
            loaded_at = self._loaded_at
            load_count = self._load_count
            unload_count = self._unload_count
            last_reason = self._last_unload_reason
            grace_remaining = 0.0
            if loaded and not lease_ids and self._last_zero_leases_mono is not None:
                grace_remaining = max(0.0, self.lease_grace_s - (now - self._last_zero_leases_mono))

        mc = self.check_memory()
        return {
            "loaded": loaded,
            "active_leases": len(lease_ids),
            "leases": lease_ids,
            "lease_grace_s": self.lease_grace_s,
            "grace_remaining_s": round(grace_remaining, 2),
            "idle_timeout_s": self.idle_timeout_s,
            "loaded_at": loaded_at,
            "load_count": load_count,
            "unload_count": unload_count,
            "last_unload_reason": last_reason,
            "memory": mc.to_dict(),
        }

    def acquire_lease(
        self,
        client_id: str,
        *,
        ttl_s: float | None = None,
        load: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """Acquire or renew a client lease, optionally loading `qwen4-engine`."""
        cid = client_id.strip()
        if not cid:
            raise ValueError("client_id must be non-empty")
        ttl = max(5.0, min(float(ttl_s if ttl_s is not None else self.default_lease_ttl_s), 3600.0))
        now = time.monotonic()

        # Fast path: engine already loaded, or heartbeat-only renewal (`load=False`).
        with self._state_lock:
            self._prune_expired_leases_locked(now)
            if self._engine is not None:
                self._leases[cid] = now + ttl
                self._last_zero_leases_mono = None
                return self.status_payload()
            if not load:
                # Heartbeat after manual/idle unload: do NOT reload or re-add stale lease.
                return self.status_payload()

        # Slow path: need to load engine (serialized with inference/unload via exec_lock).
        with self.exec_lock:
            self._ensure_loaded_exec_locked(force=force, reason=f"lease:{cid}")
            with self._state_lock:
                t_done = time.monotonic()
                self._leases[cid] = t_done + ttl
                self._last_zero_leases_mono = None
                self._last_activity_mono = t_done
        return self.status_payload()

    def release_lease(self, client_id: str, *, immediate: bool = False) -> dict[str, Any]:
        """Release a client lease; unloads after `lease_grace_s` (or immediately if requested)."""
        cid = client_id.strip()
        now = time.monotonic()
        should_immediate_unload = False
        with self._state_lock:
            self._prune_expired_leases_locked(now)
            existed = self._leases.pop(cid, None) is not None
            if existed:
                log.info("Engine lease released: client_id=%s (active=%d)", cid, len(self._leases))
            if not self._leases and self._engine is not None:
                self._last_zero_leases_mono = now
                if immediate or self.lease_grace_s <= 0.0:
                    should_immediate_unload = True

        if should_immediate_unload:
            self.unload(reason="leases_released", clear_leases=False, blocking=False)
        return self.status_payload()

    def ensure_loaded(self, *, force: bool = False, reason: str = "request") -> None:
        """Ensure `qwen4-engine` is running. Caller may or may not hold `exec_lock`."""
        with self._state_lock:
            if self._engine is not None:
                self._last_activity_mono = time.monotonic()
                return
        with self.exec_lock:
            self._ensure_loaded_exec_locked(force=force, reason=reason)

    def ensure_loaded_exec_locked(self, *, force: bool = False, reason: str = "request") -> None:
        """Ensure `qwen4-engine` is running when caller ALREADY holds `exec_lock`."""
        self._ensure_loaded_exec_locked(force=force, reason=reason)

    def _ensure_loaded_exec_locked(self, *, force: bool = False, reason: str = "request") -> None:
        with self._state_lock:
            if self._engine is not None:
                self._last_activity_mono = time.monotonic()
                return

        if not force:
            mc = self.check_memory()
            if not mc.ok:
                log.warning(
                    "Refusing engine load (%s): MemAvailable=%d MiB < threshold=%d MiB (%d + %d headroom)",
                    reason,
                    mc.mem_available_mib,
                    mc.threshold_mib,
                    mc.required_mib,
                    mc.headroom_mib,
                )
                raise InsufficientMemoryError(mc)

        t0 = time.monotonic()
        log.info("Loading qwen4-engine (reason=%s, force=%s)...", reason, force)
        eng = self._engine_factory(self.cfg)
        dt = time.monotonic() - t0
        now = time.monotonic()
        with self._state_lock:
            self._engine = eng
            self._loaded_at = time.time()
            self._load_count += 1
            self._last_activity_mono = now
            if not self._leases:
                self._last_zero_leases_mono = now
        log.info(
            "Engine loaded in %.2fs (max_ctx=%d, kv_pages=%d, spec=%s, images=%s)",
            dt,
            eng.info.max_ctx,
            eng.info.kv_pages,
            eng.info.spec,
            eng.info.images,
        )

    def mark_activity_done(self) -> None:
        """Record end of an inference request (starts grace timer if no lease is held)."""
        now = time.monotonic()
        with self._state_lock:
            self._last_activity_mono = now
            self._prune_expired_leases_locked(now)
            if not self._leases and self._engine is not None:
                self._last_zero_leases_mono = now

    def unload(
        self,
        *,
        reason: str = "manual",
        clear_leases: bool = True,
        blocking: bool = True,
    ) -> bool:
        """Flush hot state and stop `qwen4-engine`. Returns True if an engine was unloaded."""
        if not self.exec_lock.acquire(blocking=blocking):
            return False
        try:
            with self._state_lock:
                eng = self._engine
                if eng is None:
                    if clear_leases:
                        self._leases.clear()
                    return False
                # Guard against a lease re-acquired while waiting for exec_lock
                if not clear_leases:
                    now = time.monotonic()
                    self._prune_expired_leases_locked(now)
                    if reason == "leases_released" and self._leases:
                        return False
                hooks = list(self._before_unload_hooks)

            # Flush hot slot KV/GDN to disk before exiting the engine subprocess.
            for fn in hooks:
                try:
                    fn()
                except Exception:
                    log.exception("before_unload hook failed")

            try:
                eng.close()
            except Exception:
                log.exception("Engine close failed during unload")

            with self._state_lock:
                self._engine = None
                self._loaded_at = None
                self._last_zero_leases_mono = None
                self._unload_count += 1
                self._last_unload_reason = reason
                if clear_leases:
                    self._leases.clear()

            log.info("Engine unloaded (reason=%s, total_unloads=%d)", reason, self._unload_count)
            return True
        finally:
            self.exec_lock.release()

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(self._watchdog_interval_s):
            unload_reason: str | None = None
            clear_leases = False
            now = time.monotonic()
            with self._state_lock:
                self._prune_expired_leases_locked(now)
                if self._engine is None:
                    continue
                if not self._leases:
                    if self._last_zero_leases_mono is None:
                        self._last_zero_leases_mono = now
                    elif now - self._last_zero_leases_mono >= self.lease_grace_s:
                        unload_reason = "leases_released"
                        clear_leases = False
                elif self.idle_timeout_s > 0.0 and (now - self._last_activity_mono) >= self.idle_timeout_s:
                    unload_reason = "idle_timeout"
                    clear_leases = True

            if unload_reason is not None:
                self.unload(reason=unload_reason, clear_leases=clear_leases, blocking=False)

    def _require_live_engine(self) -> EngineClient:
        with self._state_lock:
            if self._engine is None:
                raise EngineError("Engine is not loaded", code="engine_unloaded")
            return self._engine

    # ---- EngineClient delegation ----

    def prefill(self, slot: int, ids: list[int], images: list[str] | None = None) -> PrefillResult:
        return self._require_live_engine().prefill(slot, ids, images=images)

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
        return self._require_live_engine().decode(
            slot,
            max_new,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            spec=spec,
            stop_ids=stop_ids,
            on_token=on_token,
            abort_event=abort_event,
        )

    def slot_reset(self, slot: int) -> None:
        self._require_live_engine().slot_reset(slot)

    def slot_truncate(self, slot: int, new_pos: int) -> int:
        return self._require_live_engine().slot_truncate(slot, new_pos)

    def gdn_save(self, slot: int, path: str | Path) -> SaveResult:
        return self._require_live_engine().gdn_save(slot, path)

    def gdn_load(self, slot: int, path: str | Path) -> LoadResult:
        return self._require_live_engine().gdn_load(slot, path)

    def kv_save(self, slot: int, path: str | Path, from_page: int = 0) -> SaveResult:
        return self._require_live_engine().kv_save(slot, path, from_page=from_page)

    def kv_load(self, slot: int, path: str | Path, pages: int = -1) -> LoadResult:
        return self._require_live_engine().kv_load(slot, path, pages=pages)

    def mem_stats(self) -> dict[str, str]:
        with self._state_lock:
            eng = self._engine
        if eng is None:
            return {}
        return eng.mem_stats()

    def vision_status(self) -> dict[str, str]:
        with self._state_lock:
            eng = self._engine
        if eng is None:
            return {}
        return eng.vision_status()

    def close(self) -> None:
        self._stop_event.set()
        self._watchdog.join(timeout=3.0)
        self.unload(reason="shutdown", clear_leases=True, blocking=True)
