# chardx

100% native Rust stateful OpenAI Responses API (`/v1/responses`) daemon and interactive coding-agent TUI for [radeon-slop-engine](https://github.com/michaelpoluektov/radeon-slop-engine) (`qwen4-engine`), replacing both Python `qwen4-harness` and Node `pi-coding-agent` (`pi-qwen4`) with zero Python or Node runtime dependencies.

## Architecture

- **`chardx daemon` (`chardx serve` / compat alias `qwen4-harness`):**
  - Native Axum HTTP/1.1 + SSE daemon exposing stateful `POST /v1/responses`, `GET`/`HEAD`/`DELETE /v1/responses/{id}`, `GET /v1/models`, `GET /health`, and session-leased engine residency (`GET /v1/engine/status`, `GET /v1/engine/progress` SSE, `POST /v1/engine/leases`, `DELETE /v1/engine/leases/{client_id}`, `POST /v1/engine/unload`).
  - Starts lazily and spawns `qwen4-engine --serve` only while a session holds a lease (or a direct request arrives). Performs a `/proc/meminfo` pre-flight check before loading (returning HTTP `507 insufficient_memory` with exact shortfall details), parses `LOAD_PROGRESS <stage> <done_bytes> <total_bytes>` during weight loading (gracefully falling back to stage hints + elapsed display on older engines), and flushes dirty KV/GDN state before unloading after the last lease closes.
  - Uses native Rust HuggingFace `tokenizers` (`fancy-regex`, zero C `onig`) with strict `allow_special=false` anti-injection on untrusted data text, Qwen4 prompt/delta framing, and token-ID-aware `<think>`/`<tool_call>` streaming parser.
  - Streams live prefill/decode TPS and exact context usage (`used_tokens`, `max_ctx`, `cached_tokens`, `prefill_tps`, `decode_tps`, `live_tps`) via `chardx.metrics` SSE events, `response.metadata`, and `/v1/engine/status`.
  - Manages on-disk checkpoints via SQLite (`index.sqlite`, linked against system `libsqlite3`), append-only `branches/<branch_id>.kv`, and `gdn/<response_id>.gdn` snapshots bounded by an LRU disk quota (`--cache-max-gib`).
- **`chardx` (`chardx chat` / compat alias `pi-qwen4`):**
  - Native `ratatui` + `crossterm` coding-agent TUI matching the `pi` 1.8.0 model-visible interface (see [docs/PI_SPEC.md](docs/PI_SPEC.md)): exact system prompt (`AGENTS.md`/`CLAUDE.md` discovery, `<tools>`, `<rules>`, `<cwd>`), native Rust implementations of `read`, `write`, `edit`, `bash`, `grep`, `find`, `ls`, stateful `previous_response_id` delta turns with 250 ms `HEAD` resumability probe, and interactive write-approval gate (`read`/`grep`/`find`/`ls` auto-approved; `write`/`edit`/`bash`/others require approval; fail-closed headless).
  - Live UI indicators:
    1. **Model weight-loading progress bar** (byte-accurate progress, stage, GiB/s, elapsed via `/v1/engine/progress` SSE).
    2. **Live model TPS indicator** (prefill tok/s + smooth rolling-window decode tok/s + average).
    3. **Context-used gauge** (`ctx: used / max (pct%)` color-coded green/yellow/red).
  - Interactive HTTP 507 low-RAM modal (`Retry` / `Load anyway (ignore RAM check)` / `Cancel`), `/load`, `/unload`, `/compact`, `/thinking`, `/new`, `/session`, `/tools`, `/quit`, and `!<cmd>`/`!!<cmd>` shell execution.
- **`chardx download-weights` (compat alias `qwen4-download-weights`):**
  - Native Rust resumable weight downloader and SHA-256 verifier.

## NixOS Wiring

Backward-compatible with `services.qwen4-harness` (`nixosModules.default`) and `programs.pi-qwen4` (`homeManagerModules.default`), packaged via `rustPlatform.buildRustPackage` with zero Python or Node dependencies:

```nix
services.qwen4-harness = {
  enable = true;
  user = "michael";
  group = "users";
  createUser = false;

  modelPath = "/home/michael/.local/share/qwen4/Qwen4-35B-A3B-Compact-v3.strata";
  tokenizerPath = "/home/michael/.local/share/qwen4/tokenizer.json";
  plePath = "/home/michael/.local/share/qwen4/Qwen4-35B-A3B-PLE-Q4.gguf";
  mtpPath = "/home/michael/.local/share/qwen4/Qwen4-35B-A3B-MTP.strata";
  visionPath = "/home/michael/.local/share/qwen4/Qwen4-35B-A3B-Vision.strata";

  poolMib = 18432;
  maxContext = 32768;
  spec = 2;
  lookup = 4;
  cacheMaxGib = 16;
};
```

## Local Build & Tests

```bash
# Run unit and integration tests (bounded compile parallelism)
CARGO_BUILD_JOBS=2 cargo test

# Build release binary
CARGO_BUILD_JOBS=2 cargo build --release

# Run daemon
./target/release/chardx daemon \
  --engine /path/to/qwen4-engine \
  --model /var/lib/qwen4/Qwen4-35B-A3B-Compact-v3.strata \
  --tokenizer /var/lib/qwen4/tokenizer.json \
  --ple-gguf /var/lib/qwen4/Qwen4-35B-A3B-PLE-Q4.gguf \
  --mtp /var/lib/qwen4/Qwen4-35B-A3B-MTP.strata \
  --vision /var/lib/qwen4/Qwen4-35B-A3B-Vision.strata

# Launch interactive coding-agent TUI
./target/release/chardx
```
