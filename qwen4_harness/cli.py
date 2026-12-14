"""CLI entrypoint for `qwen4-harness`."""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from .engine import EngineLaunchConfig
from .manager import EngineManager
from .responses_api import HarnessConfig, ResponsesService
from .server import create_http_server
from .state_store import StateStore
from .tokenizer import Qwen4Tokenizer


def default_cache_dir() -> str:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return str(base / "qwen4-harness")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="qwen4-harness",
        description="Stateful OpenAI Responses API daemon for radeon-slop-engine (qwen4-engine).",
    )
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8787, help="HTTP listen port (default: 8787)")
    p.add_argument("--engine", default="qwen4-engine", help="Path to qwen4-engine binary")
    p.add_argument("--model", required=True, help="Path to Qwen4 .strata checkpoint")
    p.add_argument("--tokenizer", required=True, help="Path to Qwen4 tokenizer.json")
    p.add_argument("--ple-gguf", default=None, help="Path to PLE GGUF table")
    p.add_argument("--ple-io", default="direct", choices=["auto", "direct", "ram", "mmap"])
    p.add_argument("--embed-io", default="disk", choices=["auto", "disk", "host", "gpu"])
    p.add_argument("--mtp", default=None, help="Path to MTP drafter .strata checkpoint")
    p.add_argument("--vision", default=None, help="Path to Vision .strata checkpoint")
    p.add_argument("--pool-mib", type=int, default=18432, help="StaticPool memory cap in MiB (default: 18432)")
    p.add_argument("--kv", default="int8", choices=["fp16", "int8", "fp8", "k8v4", "q4_0"])
    p.add_argument("--max-ctx", type=int, default=32768, help="Max context window tokens (default: 32768)")
    p.add_argument("--chunk", type=int, default=1024, help="Prefill chunk size (default: 1024)")
    p.add_argument("--spec", type=int, default=2, help="MTP draft depth (default: 2)")
    p.add_argument("--lookup", type=int, default=4, help="Suffix lookup min match (default: 4)")
    p.add_argument("--model-id", default="qwen4-35b-a3b-compact", help="Model ID advertised by /v1/models")
    p.add_argument("--default-effort", default="high", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--cache-dir", default=default_cache_dir(), help="Disk KV/GDN checkpoint directory")
    p.add_argument("--cache-max-gib", type=float, default=16.0, help="Max disk cache size in GiB (default: 16.0)")
    p.add_argument(
        "--checkpoint-interval",
        type=int,
        default=4096,
        help="Auto-checkpoint interval in tokens during long tool loops (default: 4096)",
    )
    p.add_argument(
        "--eager-load",
        action="store_true",
        help="Load model weights immediately on startup instead of waiting for a lease/request",
    )
    p.add_argument(
        "--ram-headroom-mib",
        type=int,
        default=1536,
        help="Required free RAM headroom (MiB) above model footprint before loading (default: 1536)",
    )
    p.add_argument(
        "--required-ram-mib",
        type=int,
        default=0,
        help="Override estimated model RAM footprint in MiB (0 = auto-estimate)",
    )
    p.add_argument(
        "--lease-grace",
        type=float,
        default=15.0,
        help="Seconds to keep weights loaded after the last client lease closes (default: 15.0)",
    )
    p.add_argument(
        "--idle-timeout",
        type=float,
        default=0.0,
        help="Optional idle unload timeout in seconds even with active leases (0 = disabled)",
    )
    p.add_argument("--extra-engine-arg", action="append", default=[], help="Extra flag passed to qwen4-engine")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("qwen4_harness")

    log.info("Loading tokenizer from %s", args.tokenizer)
    tok = Qwen4Tokenizer(args.tokenizer)
    log.info("Tokenizer ready (backend=%s)", tok.backend)

    eng_cfg = EngineLaunchConfig(
        engine_bin=args.engine,
        model_path=args.model,
        ple_path=args.ple_gguf,
        ple_io=args.ple_io,
        embed_io=args.embed_io,
        mtp_path=args.mtp,
        vision_path=args.vision,
        pool_mib=args.pool_mib,
        kv_format=args.kv,
        max_ctx=args.max_ctx,
        chunk=args.chunk,
        spec=args.spec,
        lookup=args.lookup,
        extra_args=list(args.extra_engine_arg),
    )
    manager = EngineManager(
        eng_cfg,
        ram_headroom_mib=args.ram_headroom_mib,
        required_ram_mib=args.required_ram_mib,
        lease_grace_s=args.lease_grace,
        idle_timeout_s=args.idle_timeout,
        eager_load=args.eager_load,
    )
    log.info(
        "EngineManager ready (mode=%s, required_mib=%d, headroom_mib=%d, lease_grace=%.1fs, idle_timeout=%.1fs)",
        "eager" if args.eager_load else "lazy",
        manager.required_ram_mib,
        manager.ram_headroom_mib,
        manager.lease_grace_s,
        manager.idle_timeout_s,
    )

    store = StateStore(
        args.cache_dir,
        manager,
        max_cache_gib=args.cache_max_gib,
        checkpoint_interval_tokens=args.checkpoint_interval,
    )
    service = ResponsesService(
        engine=manager,
        manager=manager,
        tokenizer=tok,
        store=store,
        config=HarnessConfig(
            model_id=args.model_id,
            default_effort=args.default_effort,
            default_spec=1 if args.mtp and args.spec > 0 else 0,
        ),
    )
    httpd = create_http_server(args.host, args.port, service)

    def _shutdown(signum: int, _frame) -> None:
        log.info("Signal %d received, shutting down...", signum)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    log.info("Listening on http://%s:%d/v1/responses (cache=%s)", args.host, args.port, args.cache_dir)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        manager.close()
        store.close()
        log.info("Shutdown complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
