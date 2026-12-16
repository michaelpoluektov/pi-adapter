# chardx

100% native Rust stateful OpenAI Responses API (`/v1/responses`) daemon and interactive coding-agent TUI for [radeon-slop-engine](https://github.com/michaelpoluektov/radeon-slop-engine) (`qwen4-engine`), replacing both the legacy Python `qwen4-harness` and Node `pi-coding-agent` (`pi-qwen4`) with zero Python or Node runtime dependencies.

## Footprint

- **Single stripped release binary:** linked only against system `libsqlite3` and standard C/math runtime libraries (zero Python, Node, OpenSSL, or C Oniguruma dependencies; Nix wrapper provides `bubblewrap` and `curl` via `--suffix PATH`).
- **Idle daemon memory:** **`13.0 MiB` RSS / `9.4 MiB` PSS** (`1.8 MiB` anonymous PSS; `12.5–13.2 MiB` RSS / `8.1–9.4 MiB` PSS measured) while `qwen4-engine` is unloaded. Startup validates Qwen4's 10 control tokens via streaming `added_tokens` deserialization, loads the HuggingFace BPE table lazily on first encode/decode, and drops it (+ `malloc_trim(0)`) automatically when the engine unloads (pass `--eager-load` to preload eagerly).
- **Engine lifecycle:** `~6.1 s` cold load of `Compact-v3` + MTP (`32K` default ctx) into zero-ROCm `qwen4-engine` (non-coherent GTT experts + double-buffered async GPU blit, no 16.1% stall) with monotonic byte-accurate `/v1/engine/progress` SSE, `MEM_STATS` telemetry (`untracked_allocs=0`, `host_untracked_allocs=0`), stdin-EOF / drop cleanup (plus automatic respawn on unexpected child exit), and immediate RAM reclamation (`~14.75 GiB`) on `POST /v1/engine/unload`.

## Architecture

- **`chardx daemon` (`chardx serve` / compat binary `qwen4-harness`):**
  - Native Axum HTTP/1.1 + SSE daemon exposing stateful `POST /v1/responses`, `POST /v1/responses/warmup`, `GET`/`HEAD`/`DELETE /v1/responses/{id}`, `GET /v1/models`, `GET /health`, and session-leased engine residency (`GET /v1/engine/status`, `GET /v1/engine/progress` SSE with paused idle polling, `POST /v1/engine/leases`, `DELETE /v1/engine/leases/{client_id}`, `POST /v1/engine/unload`).
  - **Engine-dictated defaults:** Spawns `qwen4-engine --serve` (direct `/dev/kfd` + HSA AQL zero-ROCm runtime) lazily when a session holds a lease or a request arrives, emitting **zero engine tuning flags** unless explicitly overridden by the user (`--pool-mib`, `--kv`, `--max-ctx`, `--chunk`, `--ple-io`, `--embed-io`, `--lookup`, `--mtp-tree`/`--no-mtp-tree`, `--mtp-max-n`, `--mtp-expert-model`, `--mtp-screen`/`--no-mtp-screen`; legacy static MTP flags `--spec`, `--mtp-conf`, `--lookup-max-t` are removed). Performs a `/proc/meminfo` pre-flight check before loading (`~14.8 GiB` model / `~16.3 GiB` default RAM gate with `1.5 GiB` headroom, self-calibrating from live `MEM_STATS` after load and returning HTTP `507 insufficient_memory` with exact shortfall details), streams byte-accurate `LOAD_PROGRESS <stage> <done_bytes> <total_bytes>` updates over `/v1/engine/progress` SSE, and flushes dirty KV/GDN checkpoints before unloading after the last lease closes.
  - **Phase-dependent sampling defaults:** When the caller omits `temperature`:
    - **Thinking ON (default):** `temp=1.0`, `top_p=0.95`, `top_k=20`, with `post_temp=0.3` outside `</think>` (`<tool_call>` and final response) via `DECODE` phase fields (`post_temp`, `think_start_id`, `think_end_id`, `in_think`, dynamically resolved from `tokenizer.json` with clean fallback if absent).
    - **Thinking OFF (`reasoning.effort=off|none` or `thinking: false`):** `temp=0.7`, `top_p=0.80`, `top_k=20` (no `post_temp`).
    - **Explicit caller `temperature`:** forwarded untouched with `post_temp` omitted (phase switching disabled).
  - Uses native Rust HuggingFace `tokenizers` (`fancy-regex`, zero C `onig`) with strict `allow_special=false` anti-injection on untrusted data text, Qwen4 prompt/delta framing, a single-pass offset-based per-tool-output exact token cap (`--max-tool-output-tokens`, default `2048` tokens / ~6.25% of 32K context, middle-truncating ~40% head + ~60% tail on clean UTF-8/line boundaries; `0` disables), and a token-ID-aware `<think>`/`<tool_call>` streaming parser that suppresses inter-tool whitespace deltas and rejects truncated/unclosed tool calls when `stop_reason != "completed"`.
  - Streams live prefill/decode throughput and exact context usage (`used_tokens`, `max_ctx`, `cached_tokens`, `prefill_tps`, `decode_tps`, `live_tps`) via `chardx.metrics` SSE events, `response.metadata`, and `/v1/engine/status`.
  - **Low-write-amplification state store:** Manages on-disk checkpoints via batched SQLite WAL transactions (`index.sqlite`, system `libsqlite3`), append-only `branches/<branch_id>.kv`, `gdn/<response_id>.gdn`, and `prefixes/<hash>.{kv,gdn}` system-prompt/tools prefix caches bounded by an incrementally tracked LRU disk quota (`--cache-max-gib`). Checkpointing is lazy while a thread stays hot in slot 0 (zero SSD writes per turn; flushes on `--checkpoint-interval`, branch switch, unload, or shutdown), cancelled turns are not committed, and ephemeral `-p` runs clean up their server-side response via `DELETE /v1/responses/{id}`.
- **`chardx` (`chardx chat` / `chardx resume` / compat binary `pi-qwen4`):**
  - Native `ratatui` + `crossterm` coding-agent TUI derived from the `pi 1.8.0` model-visible prompt and tool interface (historical upstream reference in [docs/PI_SPEC.md](docs/PI_SPEC.md)): system prompt sections (`AGENTS.md`/`CLAUDE.md` discovery, `<tools>`, `<rules>`, `<cwd>`), **4 core native Rust tools** (`read`, `bash`, `edit`, `write`; opt-in `grep`/`find`/`ls` removed in favor of sandboxed read-only `bash` with `rg`/`fd`/`ls`), strict `selected_tools` validation, stateful `previous_response_id` delta turns with 250 ms `HEAD` resumability probe, and background system-prefix warmup on startup.
  - **Parallel read-only tool batches & single batched prefill:** Contiguous read-only tool calls (`read`) execute concurrently while preserving exact `call_id` order, mutating tools (`bash`/`edit`/`write`) serialize strictly, and all tool responses from a multi-tool turn are appended in a **single batched `PREFILL`** (with streaming `>8 MiB` `read` + `32 MiB` image cap and `16 MiB` rolling `bash` capture).
  - **`bwrap` Copy-on-Write sandbox & extensible permissions (`src/tools/sandbox.rs`):** `read` is always auto-approved; `bash` commands execute speculatively inside an isolated `bwrap` CoW overlay staged on `/tmp` first (falling back to `~/.cache`, `--unshare-pid --unshare-net --die-with-parent --new-session --info-fd`) that inspects actual filesystem changes (creates, edits, deletes, `chmod`, RO-path write attempts, and network isolation blocks). Provably read-only commands pass automatically (including in headless `-p` mode, which also maintains lease heartbeats) without touching the host; commands that mutate files or require network fail closed in headless mode and show exact detected changes in the interactive approval modal before running on the host.
  - **Session persistence & `chardx resume`:** Compact, deduplicated session transcripts and `latest_response_id` metadata are persisted asynchronously (`spawn_blocking` with clean exit `fsync`, backward-compatible with older session files) to `$XDG_DATA_HOME/chardx/sessions/` (`~/.local/share/chardx/sessions/`). Run `chardx resume` (or `/resume` inside the TUI) to list saved conversations for the current directory (or `--all` / `--last` / `<id>`) badged with `[cached]` (instant KV+GDN disk resume) vs `[replay]` (automatic full replay + prefix cache).
  - **Robust, cached terminal rendering & input:**
    - Full display sanitization (`sanitize_for_tui`: strips ANSI CSI/OSC/DCS/ESC sequences, applies bare `\r` overwrite semantics, expands `\t`, drops remaining C0/C1/DEL controls) across all transcript and modal output so raw `bash` output never desyncs or overwrites adjacent rows.
    - Single-source-of-truth width-aware line wrapping and bottom-anchored, resize-safe transcript scrolling (zero overshoot debt, reading anchor preserved while streaming, `↑N lines` indicator + right-border scrollbar), backed by event-driven redraws (zero idle wakeups, ~30 fps streaming throttle) and per-entry rendered-line & modal diff caches.
    - Auto-expanding wrapped multi-line input box (UTF-8/wide-char cursor, internal vertical scrolling with `[row/total]` hint, multi-line `Up`/`Down` cursor navigation vs single-line transcript scroll, and `\r`-safe bracketed paste).
    - Live & completed assistant Markdown (`pulldown-cmark`), pure-Rust `syntect` (`regex-fancy`) syntax highlighting for fenced code blocks and `bash`/`!cmd` commands, and `similar`-powered syntax-highlighted unified diffs in `edit` previews and approval modals — preserving transparent `Color::Reset` backgrounds and zero emojis.
  - Live UI indicators:
    1. **Top header context bar & live TPS** (full-width stretching `ctx used/max (pct%)` gauge to the right of `think:<level>`, color-coded green/yellow/red, with concise live prefill/decode `tok/s` on the right edge and zero footer clutter).
    2. **Model weight-loading progress bar** (prominent banner beneath the top bar showing byte-accurate progress, stage, GiB/s, and elapsed time via `/v1/engine/progress` SSE, disappearing automatically once ready).
  - Interactive HTTP 507 low-RAM modal (`Retry` / `Load anyway (ignore RAM check)` / `Cancel`), slash commands (`/help`, `/load`, `/unload`, `/compact`, `/thinking`, `/new`, `/resume`, `/session`, `/tools`, `/quit`), keybindings documented behind `/help` (including `Shift+Enter`/`Alt+Enter` multiline input), and `!<cmd>`/`!!<cmd>` shell execution.
- **`chardx download-weights` (compat binary `qwen4-download-weights`):**
  - Resumable weight downloader (`curl -L -f -C -`) and native Rust SHA-256 verifier for Qwen4 Strata checkpoints and tokenizer files.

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

  # Engine runtime parameters (poolMib, kvFormat, maxContext, chunkSize, pleIo, embedIo,
  # lookup, mtpTree, mtpMaxN, mtpExpertModel, mtpScreen) default to null so qwen4-engine
  # dictates its own optimal defaults unless explicitly overridden.
  # Legacy static MTP options (spec, mtpConf, lookupMaxT) have been removed.
  maxToolOutputTokens = 2048;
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
# Run unit and integration tests (74 tests: 54 unit + 20 integration; bounded compile parallelism)
CARGO_BUILD_JOBS=2 cargo test

# Build stripped release binary
CARGO_BUILD_JOBS=2 cargo build --release

# Download and SHA-256 verify weights (defaults to ~/.local/share/qwen4)
./target/release/chardx download-weights ~/.local/share/qwen4

# Run stateful Responses API daemon (engine dictates all runtime defaults)
./target/release/chardx daemon \
  --engine /path/to/qwen4-engine \
  --model ~/.local/share/qwen4/Qwen4-35B-A3B-Compact-v3.strata \
  --tokenizer ~/.local/share/qwen4/tokenizer.json \
  --ple-gguf ~/.local/share/qwen4/Qwen4-35B-A3B-PLE-Q4.gguf \
  --mtp ~/.local/share/qwen4/Qwen4-35B-A3B-MTP.strata \
  --vision ~/.local/share/qwen4/Qwen4-35B-A3B-Vision.strata

# Launch interactive coding-agent TUI
./target/release/chardx

# Resume a saved conversation for the current directory (or --all / --last / <id>)
./target/release/chardx resume

# Headless one-shot prompt (read & read-only bash auto-pass via bwrap; writes fail closed)
./target/release/chardx -p "Summarize Cargo.toml" --tools read,bash
```
