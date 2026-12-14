# chardx

100% native Rust stateful OpenAI Responses API (`/v1/responses`) daemon and interactive coding-agent TUI for [radeon-slop-engine](https://github.com/michaelpoluektov/radeon-slop-engine) (`qwen4-engine`), replacing both the legacy Python `qwen4-harness` and Node `pi-coding-agent` (`pi-qwen4`) with zero Python or Node runtime dependencies.

## Footprint

- **Single stripped release binary:** `~8.9 MiB` (`target/release/chardx`), linked only against system `libsqlite3`, `libssl`/`libcrypto`, and standard C/math runtime libraries.
- **Idle daemon memory:** **`13.0 MiB` RSS / `9.4 MiB` PSS** (`1.8 MiB` anonymous PSS; `12.5–13.2 MiB` RSS / `8.1–9.4 MiB` PSS measured) while `qwen4-engine` is unloaded. Startup validates Qwen4's 10 control tokens via streaming `added_tokens` deserialization, loads the HuggingFace BPE table lazily on first encode/decode, and drops it (+ `malloc_trim(0)`) automatically when the engine unloads (pass `--eager-load` to preload eagerly).
- **Engine lifecycle:** `~10.3 s` cold load of `Compact-v3` + MTP into zero-ROCm `qwen4-engine` with monotonic byte-accurate `/v1/engine/progress` SSE (`0 → 13.92 GiB`, peak `1.70 GiB/s`), and immediate RAM reclamation (`+14.8 GiB`) on `POST /v1/engine/unload`.

## Architecture

- **`chardx daemon` (`chardx serve` / compat binary `qwen4-harness`):**
  - Native Axum HTTP/1.1 + SSE daemon exposing stateful `POST /v1/responses`, `GET`/`HEAD`/`DELETE /v1/responses/{id}`, `GET /v1/models`, `GET /health`, and session-leased engine residency (`GET /v1/engine/status`, `GET /v1/engine/progress` SSE, `POST /v1/engine/leases`, `DELETE /v1/engine/leases/{client_id}`, `POST /v1/engine/unload`).
  - Spawns `qwen4-engine --serve` (direct `/dev/kfd` + HSA AQL zero-ROCm runtime) lazily when a session holds a lease or a request arrives. Performs a `/proc/meminfo` pre-flight check before loading (returning HTTP `507 insufficient_memory` with exact shortfall details), streams byte-accurate `LOAD_PROGRESS <stage> <done_bytes> <total_bytes>` updates over `/v1/engine/progress` SSE (gracefully falling back to stage hints + elapsed display on older engines), and flushes dirty KV/GDN checkpoints before unloading after the last lease closes.
  - Uses native Rust HuggingFace `tokenizers` (`fancy-regex`, zero C `onig`) with strict `allow_special=false` anti-injection on untrusted data text, Qwen4 prompt/delta framing, a deterministic per-tool-output exact token cap (`--max-tool-output-tokens`, default `2048` tokens / ~6.25% of 32K context, middle-truncating ~40% head + ~60% tail on clean UTF-8/line boundaries; `0` disables), and a token-ID-aware `<think>`/`<tool_call>` streaming parser.
  - Streams live prefill/decode throughput and exact context usage (`used_tokens`, `max_ctx`, `cached_tokens`, `prefill_tps`, `decode_tps`, `live_tps`) via `chardx.metrics` SSE events, `response.metadata`, and `/v1/engine/status`.
  - Manages on-disk checkpoints via SQLite (`index.sqlite`, system `libsqlite3`), append-only `branches/<branch_id>.kv`, and `gdn/<response_id>.gdn` snapshots bounded by an LRU disk quota (`--cache-max-gib`).
- **`chardx` (`chardx chat` / compat binary `pi-qwen4`):**
  - Native `ratatui` + `crossterm` coding-agent TUI with exact `pi 1.8.0` model-visible prompt and tool parity (see [docs/PI_SPEC.md](docs/PI_SPEC.md)): exact system prompt sections (`AGENTS.md`/`CLAUDE.md` discovery, `<tools>`, `<rules>`, `<cwd>`), native Rust implementations of `read`, `write`, `edit`, `bash`, `grep`, `find`, `ls`, stateful `previous_response_id` delta turns with 250 ms `HEAD` resumability probe, and a write-approval gate (`read`/`grep`/`find`/`ls` auto-approved; `write`/`edit`/`bash`/others require interactive confirmation; fail-closed in headless `-p` mode unless `--allow-unconfirmed-writes`).
  - Live UI indicators:
    1. **Top header context bar & live TPS** (full-width stretching `ctx used/max (pct%)` gauge to the right of `think:<level>`, color-coded green/yellow/red, with concise live prefill/decode `tok/s` on the right edge and zero footer clutter).
    2. **Model weight-loading progress bar** (prominent banner beneath the top bar showing byte-accurate progress, stage, GiB/s, and elapsed time via `/v1/engine/progress` SSE, disappearing automatically once ready).
  - Interactive HTTP 507 low-RAM modal (`Retry` / `Load anyway (ignore RAM check)` / `Cancel`), slash commands (`/help`, `/load`, `/unload`, `/compact`, `/thinking`, `/new`, `/session`, `/tools`, `/quit`), keybindings documented behind `/help` (including `Shift+Enter`/`Alt+Enter` multiline input), and `!<cmd>`/`!!<cmd>` shell execution.
- **`chardx download-weights` (compat binary `qwen4-download-weights`):**
  - Native Rust resumable weight downloader and SHA-256 verifier for Qwen4 Strata checkpoints and tokenizer files.

## NixOS & Home-Manager Wiring

Packaged via `rustPlatform.buildRustPackage` with zero Python or Node dependencies and backward-compatible NixOS (`services.qwen4-harness`, `nixosModules.default`) and Home-Manager (`programs.pi-qwen4`, `homeManagerModules.default`) modules plus compatibility wrappers (`qwen4-harness`, `pi-qwen4`, `qwen4-download-weights`):

```nix
# NixOS host configuration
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
  maxToolOutputTokens = 2048;
  spec = 3;
  mtpConf = 0.50;
  lookup = 4;
  lookupMaxT = 8;
  cacheMaxGib = 16;
};

# Home-Manager configuration
programs.pi-qwen4 = {
  enable = true;
  confirmWrites = true;
  harnessUrl = "http://127.0.0.1:8787/v1";
};
```

## Local Build, Tests & Usage

```bash
# Run unit and integration tests (30 tests; bounded compile parallelism)
CARGO_BUILD_JOBS=2 cargo test

# Build stripped release binary
CARGO_BUILD_JOBS=2 cargo build --release

# Download and SHA-256 verify weights (defaults to ~/.local/share/qwen4)
./target/release/chardx download-weights ~/.local/share/qwen4

# Run stateful Responses API daemon
./target/release/chardx daemon \
  --engine /path/to/qwen4-engine \
  --model ~/.local/share/qwen4/Qwen4-35B-A3B-Compact-v3.strata \
  --tokenizer ~/.local/share/qwen4/tokenizer.json \
  --ple-gguf ~/.local/share/qwen4/Qwen4-35B-A3B-PLE-Q4.gguf \
  --mtp ~/.local/share/qwen4/Qwen4-35B-A3B-MTP.strata \
  --vision ~/.local/share/qwen4/Qwen4-35B-A3B-Vision.strata

# Launch interactive coding-agent TUI
./target/release/chardx

# Headless one-shot prompt (read-only tools; writes fail closed)
./target/release/chardx -p "Summarize Cargo.toml" --tools read
```
