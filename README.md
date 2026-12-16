# chardx

100% native Rust stateful OpenAI Responses API (`/v1/responses`) daemon and interactive coding-agent TUI for [radeon-slop-engine](https://github.com/michaelpoluektov/radeon-slop-engine) (`qwen4-engine`), replacing both the legacy Python `qwen4-harness` and Node `pi-coding-agent` (`pi-qwen4`) with zero Python or Node runtime dependencies.

## Footprint & Dependencies

- **Single stripped release binary (`5.4 MiB` / `5,670,248 bytes`):** linked only against system `libsqlite3`, `libz`, and standard C/math runtime libraries (zero Python, Node, OpenSSL, or C Oniguruma dependencies; Nix wrapper provides `bubblewrap` and `curl` via `--suffix PATH`).
- **Lean Rust dependency tree (`11` direct crates, `69` total packages in `Cargo.lock`):** `crossterm` (`events` + `bracketed-paste` only), `libc`, `log`, `pulldown-cmark`, `regex`, `rusqlite`, `serde`, `serde_json`, `sha2`, `similar`, and `unicode-normalization` — **zero** `ratatui`, `tokio`, `axum`, `hyper`, `reqwest`, `tokenizers`, `syntect`, `clap`, `ignore`, `globset`, or `tempfile`.
- **Idle daemon memory:** Startup validates Qwen4's 10 control tokens via streaming `added_tokens` deserialization, loads the in-tree HuggingFace BPE tokenizer (`src/tokenizer.rs` + UCD 16.0.0 `src/tokenizer_unicode.rs`) lazily on first encode/decode, and drops it (+ `malloc_trim(0)`) automatically when the engine unloads (pass `--eager-load` to preload eagerly).
- **Engine lifecycle:** `~6.1 s` cold load of `Compact-v3` + MTP (`32K` default ctx) into zero-ROCm `qwen4-engine` (non-coherent GTT experts + double-buffered async GPU blit, no 16.1% stall) with monotonic byte-accurate `/v1/engine/progress` SSE, `MEM_STATS` telemetry (`untracked_allocs=0`, `host_untracked_allocs=0`), stdin-EOF / drop cleanup (plus automatic respawn on unexpected child exit), and immediate RAM reclamation (`~14.75 GiB`) on `POST /v1/engine/unload`.

## Architecture

- **`chardx daemon` (`chardx serve` / compat binary `qwen4-harness`):**
  - Native `std::thread` + in-tree HTTP/1.1 & SSE server/client (`src/http_lite.rs`, zero `tokio`/`axum`/`hyper`/`reqwest`) exposing stateful `POST /v1/responses`, `POST /v1/responses/warmup`, `GET`/`HEAD`/`DELETE /v1/responses/{id}`, `GET /v1/models`, `GET /health`, and session-leased engine residency (`GET /v1/engine/status`, `GET /v1/engine/progress` SSE with paused idle polling, `POST /v1/engine/leases`, `DELETE /v1/engine/leases/{client_id}`, `POST /v1/engine/unload`).
  - **Engine-dictated defaults & `512 MiB` RAM floor (`src/manager.rs`, `src/config.rs`):** Spawns `qwen4-engine --serve` (direct `/dev/kfd` + HSA AQL zero-ROCm runtime) lazily when a session holds a lease or a request arrives, emitting **zero engine tuning flags** unless explicitly overridden via the in-tree CLI/env parser (`--pool-mib`, `--kv`, `--max-ctx`, `--chunk`, `--ple-io`, `--embed-io`, `--lookup`, `--mtp-tree`/`--no-mtp-tree`, `--mtp-max-n`, `--mtp-expert-model`, `--mtp-screen`/`--no-mtp-screen`; legacy static MTP flags `--spec`, `--mtp-conf`, `--lookup-max-t` are removed).
    - **Pre-model RAM gate:** Performs a `/proc/meminfo` pre-flight check before loading (`~14.8 GiB` model + **`512 MiB`** headroom floor = **`~15.3 GiB`** default text/code gate, self-calibrating from live `MEM_STATS` after load and returning HTTP `507 insufficient_memory` with exact shortfall details).
    - **Pre-Vision RAM gate:** Before loading the on-demand Vision encoder shard for image inputs, checks `/proc/meminfo` (`vision file size + 41 MiB` host buffer, or `900 MiB` fallback, plus the `512 MiB` headroom floor), returning HTTP `507 insufficient_memory` (`for_vision: true`) so the TUI can prompt before retrying with `force_vision: true`.
    - Streams byte-accurate `LOAD_PROGRESS <stage> <done_bytes> <total_bytes>` updates over `/v1/engine/progress` SSE, and flushes dirty KV/GDN checkpoints before unloading after the last lease closes.
  - **Phase-dependent sampling defaults:** When the caller omits `temperature`:
    - **Thinking ON (default):** `temp=1.0`, `top_p=0.95`, `top_k=20`, with `post_temp=0.3` outside `</think>` (`<tool_call>` and final response) via `DECODE` phase fields (`post_temp`, `think_start_id`, `think_end_id`, `in_think`, dynamically resolved from `tokenizer.json` with clean fallback if absent).
    - **Thinking OFF (`reasoning.effort=off|none` or `thinking: false`):** `temp=0.7`, `top_p=0.80`, `top_k=20` (no `post_temp`).
    - **Explicit caller `temperature`:** forwarded untouched with `post_temp` omitted (phase switching disabled).
  - **In-tree BPE tokenizer & Qwen4 framing:** Zero-DOM streaming HuggingFace `tokenizer.json` BPE loader + Unicode 16.0.0 pre-tokenizer (`src/tokenizer.rs`, `src/tokenizer_unicode.rs`) with strict `allow_special=false` anti-injection on untrusted data text, Qwen4 prompt/delta framing, a single-pass offset-based per-tool-output exact token cap (`--max-tool-output-tokens`, default `2048` tokens / ~6.25% of 32K context, middle-truncating ~40% head + ~60% tail on clean UTF-8/line boundaries; `0` disables), and a token-ID-aware `<think>`/`<tool_call>` streaming parser that suppresses inter-tool whitespace deltas and rejects truncated/unclosed tool calls when `stop_reason != "completed"`.
  - Streams live prefill/decode throughput and exact context usage (`used_tokens`, `max_ctx`, `cached_tokens`, `prefill_tps`, `decode_tps`, `live_tps`) via `chardx.metrics` SSE events, `response.metadata`, and `/v1/engine/status`.
  - **Low-write-amplification state store:** Manages on-disk checkpoints via batched SQLite WAL transactions (`index.sqlite`, system `libsqlite3`), append-only `branches/<branch_id>.kv`, `gdn/<response_id>.gdn`, and `prefixes/<hash>.{kv,gdn}` system-prompt/tools prefix caches bounded by an incrementally tracked LRU disk quota (`--cache-max-gib`). Checkpointing is lazy while a thread stays hot in slot 0 (zero SSD writes per turn; flushes on `--checkpoint-interval`, branch switch, unload, or shutdown), cancelled turns are not committed, and ephemeral `-p` runs clean up their server-side response via `DELETE /v1/responses/{id}`.
- **`chardx` (`chardx chat` / `chardx resume` / compat binary `pi-qwen4`):**
  - **`pi-tui`-style Inline Differential ANSI TUI (`src/tui/style.rs`, `src/tui/term.rs`, `src/tui/ui.rs`):**
    - Runs strictly in the **normal terminal buffer** using bare `crossterm` (`events` + `bracketed-paste` only; zero `ratatui`, zero `AlternateScreen`, zero mouse capture) so the terminal emulator natively owns scrollback, mouse wheel, resize reflow, and text copy/paste.
    - **Commit-once scrollback & Synchronized Output (`\x1b[?2026h ... \x1b[?2026l`):** Finalized transcript entries commit once to native scrollback (zero duplicate spinners or scrollback corruption). Below them, the live bottom viewport is strictly height-clamped (`H <= term_rows.saturating_sub(1).max(1)`) and updated differentially line-by-line (skipping unchanged rows and clearing shrunken tails cleanly), with panic-safe raw-mode and bracketed-paste restoration on exit.
    - **Inline scrollback toggles (`Ctrl+T` / `Ctrl+O`):** Toggle thinking traces (`Ctrl+T`: `◦ Thinking (N lines) · Ctrl+T` vs full dimmed trace) and tool outputs (`Ctrl+O`: compact preview vs full output) live; along with `/new`, `/clear`, and `/resume`, triggers a synchronized `\x1b[3J\x1b[2J\x1b[H` inline scrollback re-render.
    - **In-tree Markdown, syntax highlighting, diffs & Unicode layout (`src/tui/render.rs`, `src/tui/style.rs`):** Live & completed Markdown (`pulldown-cmark`), allocation-light in-tree multi-language syntax highlighter (zero `syntect`) for 13 languages and `bash`/`!cmd`, `similar`-powered syntax-highlighted unified diffs, Unicode 16.0.0 display-width & grapheme-aware wrapping, minimal ANSI SGR encoding (`Color::Reset` transparent backgrounds, zero emojis), full `sanitize_for_tui` CSI/OSC/CR protection, auto-expanding wrapped UTF-8 input composer with `Up`/`Down` multiline cursor navigation & prompt history, and bare-`\r`-safe bracketed paste.
    - **Live bottom status bar & inline modals:** Compact 1-line bottom status bar (`chardx · model · think:<level> · ctx · tok/s · Ctrl+T think · Ctrl+O tools`), byte-accurate weight-loading progress bar, inline Low-RAM modals for both model load and Vision encoder (`Retry` / `Load [Vision] anyway` / `Cancel`), and inline `ApproveTool` modals with syntax-highlighted diff/sandbox previews.
    - Derived from the `pi 1.8.0` model-visible prompt and tool interface (historical upstream reference in [docs/PI_SPEC.md](docs/PI_SPEC.md)): system prompt sections (`AGENTS.md`/`CLAUDE.md` discovery, `<tools>`, `<rules>`, `<cwd>`), **4 core native Rust tools** (`read`, `bash`, `edit`, `write`), strict `selected_tools` validation, stateful `previous_response_id` delta turns with `HEAD` resumability probe, background system-prefix warmup, slash commands (`/help`, `/load`, `/unload`, `/compact`, `/thinking`, `/new`, `/clear`, `/resume`, `/session`, `/tools`, `/quit`), and `!<cmd>`/`!!<cmd>` shell execution.
  - **Parallel read-only tool batches & single batched prefill:** Contiguous read-only tool calls (`read`) execute concurrently while preserving exact `call_id` order, mutating tools (`bash`/`edit`/`write`) serialize strictly, and all tool responses from a multi-tool turn are appended in a **single batched `PREFILL`** (with streaming `>8 MiB` `read` + `32 MiB` image cap and `16 MiB` rolling `bash` capture).
  - **`bwrap` Copy-on-Write sandbox & extensible permissions (`src/tools/sandbox.rs`):** `read` is always auto-approved; `bash` commands execute speculatively inside an isolated `bwrap` CoW overlay staged on `/tmp` first (falling back to `~/.cache`, `--unshare-pid --unshare-net --die-with-parent --new-session --info-fd`) that inspects actual filesystem changes (creates, edits, deletes, `chmod`, RO-path write attempts, and network isolation blocks). Provably read-only commands pass automatically (including in headless `-p` mode, which also maintains lease heartbeats) without touching the host; commands that mutate files or require network fail closed in headless mode and show exact detected changes in the inline approval modal before running on the host.
  - **Session persistence & `chardx resume`:** Compact, deduplicated session transcripts and `latest_response_id` metadata are persisted asynchronously (with clean exit `fsync`, backward-compatible with older session files) to `$XDG_DATA_HOME/chardx/sessions/` (`~/.local/share/chardx/sessions/`). Run `chardx resume` (or `/resume` inside the TUI) to list saved conversations for the current directory (or `--all` / `--last` / `<id>`) badged with `[cached]` (instant KV+GDN disk resume) vs `[replay]` (automatic full replay + prefix cache).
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
# Run unit and integration tests (96 tests: 73 unit + 23 integration; bounded compile parallelism)
CARGO_BUILD_JOBS=2 cargo test --offline -j2

# Lint all targets cleanly
CARGO_BUILD_JOBS=2 cargo clippy --offline --all-targets -- -D warnings

# Build stripped release binary (~5.4 MiB)
CARGO_BUILD_JOBS=2 cargo build --release --offline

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
