# pi-adapter

Stateful OpenAI Responses API (`/v1/responses`) harness and `pi` (`pi-coding-agent`) adapter for [radeon-slop-engine](https://github.com/michaelpoluektov/radeon-slop-engine).

## Architecture

- **`qwen4-harness`:** Local HTTP/1.1 + SSE daemon exposing stateful `POST /v1/responses`, `GET`/`HEAD`/`DELETE /v1/responses/{id}`, `GET /v1/models`, `GET /health`, and session-leased engine residency (`GET /v1/engine/status`, `POST /v1/engine/leases`, `DELETE /v1/engine/leases/{client_id}`, `POST /v1/engine/unload`) — no `/v1/chat/completions`.
  - Starts lazily at ~40 MiB RAM and spawns `qwen4-engine --serve` only when an active `pi` session holds a lease (or a direct request arrives). Performs a `/proc/meminfo` pre-flight check before loading (returning HTTP `507 insufficient_memory` if headroom is too low) and flushes dirty KV/GDN state before stopping `qwen4-engine` after the last lease closes.
  - Encodes Qwen4-35B-A3B prompts and delta turns directly with `allow_special=false` anti-injection on data text, and streams `<think>...</think>` reasoning deltas, assistant text deltas, and `<tool_call><function=...><parameter=...>` tool calls as Responses API SSE events.
  - Manages on-disk state via `index.sqlite` (response DAG), one append-only `branches/<branch_id>.kv` file per linear branch (`KV_SAVE from_page=prev_pos//64`), and `gdn/<response_id>.gdn` snapshots persisted at user-turn boundaries, slot evictions, and periodic intervals during long tool loops, bounded by an LRU disk quota (`--cache-max-gib`).
- **`pi_extension/qwen4-stateful.ts` (`pi-qwen4`):** Extension for `pi-coding-agent` that registers the local `qwen4` provider (`api: "openai-responses"`), eagerly acquires a refcounted lease on `session_start` (with an interactive Retry / Load anyway / Cancel popup on low RAM, `/load` and `/unload` slash commands, and clean release on `session_shutdown` / `model_select`), and hooks `before_provider_request` to send `store: true`, `previous_response_id`, and only the delta input items after the last `qwen4` assistant turn on the active session branch. Probes `HEAD /v1/responses/{id}` so evicted checkpoints fall back automatically to full-input rebuild.
- **`pi_extension/confirm-writes.ts`:** Interactive `tool_call` approval gate enabled by default in `pi-qwen4` and `programs.pi-qwen4`: read-only tools (`read`, `grep`, `find`, `ls`) run freely, while `write`, `edit`, `bash`, and any non-read-only tool require confirmation via `ctx.ui.confirm` (failing closed without a UI).

## NixOS Wiring

Add both remotes to `nixos-config/flake.nix`:

```nix
inputs = {
  nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  radeon-slop-engine = {
    url = "github:michaelpoluektov/radeon-slop-engine";
    inputs.nixpkgs.follows = "nixpkgs";
  };

  pi-adapter = {
    url = "github:michaelpoluektov/pi-adapter";
    inputs.nixpkgs.follows = "nixpkgs";
    inputs.radeon-slop-engine.follows = "radeon-slop-engine";
  };
};
```

Import `inputs.pi-adapter.nixosModules.default` in your host configuration (and optionally `inputs.pi-adapter.homeManagerModules.default` in Home Manager):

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

  memoryLow = "16G";
  memoryHigh = "19G";
  memoryMax = "20G";
  limitMemlock = "20G";
};
```

Run `qwen4-download-weights` once (no `sudo` required) to fetch and SHA-256 verify the checkpoints into `~/.local/share/qwen4` (the systemd unit stays dormant via `ConditionPathExists` until the files exist):

```bash
qwen4-download-weights
sudo systemctl start qwen4-harness
```

Then run `pi-qwen4` directly (or `pi` if `programs.pi-qwen4.enable = true` is set in Home Manager).

## Local Usage & Tests

```bash
# Run unit tests
python3 -m unittest discover -s tests -p "test_*.py" -v

# Run daemon directly
qwen4-harness \
  --engine /path/to/qwen4-engine \
  --model /var/lib/qwen4/Qwen4-35B-A3B-Compact-v3.strata \
  --tokenizer /var/lib/qwen4/tokenizer.json \
  --ple-gguf /var/lib/qwen4/Qwen4-35B-A3B-PLE-Q4.gguf \
  --mtp /var/lib/qwen4/Qwen4-35B-A3B-MTP.strata \
  --vision /var/lib/qwen4/Qwen4-35B-A3B-Vision.strata
```
