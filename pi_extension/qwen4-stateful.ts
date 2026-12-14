/**
 * Stateful OpenAI Responses API adapter + session-leased engine residency for pi (`pi-coding-agent`).
 *
 * - Registers the local `qwen4` provider (`api: "openai-responses"`) backed by `qwen4-harness`.
 * - Ties `qwen4-engine` weight residency to active `pi` sessions via refcounted, TTL-heartbeated
 *   leases (`/v1/engine/leases`):
 *   - Eagerly acquires a lease on `session_start` (and when switching to `qwen4` via `model_select`).
 *   - Releases the lease on `session_shutdown` or when switching away from `qwen4`.
 *   - On HTTP 507 (`insufficient_memory`), opens an interactive Retry / Load anyway / Cancel popup.
 *   - Registers `/load` and `/unload` slash commands for manual control.
 * - Intercepts outgoing requests via `before_provider_request` to send `store: true`,
 *   `previous_response_id`, and only delta input items strictly after the last `qwen4` assistant turn.
 */

type AnyRecord = Record<string, any>;

const PROVIDER_ID = process.env.QWEN4_PROVIDER_ID || "qwen4";
const BASE_URL = (process.env.QWEN4_HARNESS_URL || "http://127.0.0.1:8787/v1").replace(/\/+$/, "");
const MODEL_ID = process.env.QWEN4_MODEL_ID || "qwen4-35b-a3b-compact";
const CONTEXT_WINDOW = Number.parseInt(process.env.QWEN4_CONTEXT_WINDOW || "32768", 10) || 32768;
const MAX_TOKENS = Number.parseInt(process.env.QWEN4_MAX_TOKENS || "8192", 10) || 8192;
const LEASE_TTL_S = Number.parseInt(process.env.QWEN4_LEASE_TTL_S || "60", 10) || 60;
const HEARTBEAT_MS = Number.parseInt(process.env.QWEN4_HEARTBEAT_MS || "20000", 10) || 20000;
const LOAD_TIMEOUT_MS = Number.parseInt(process.env.QWEN4_LOAD_TIMEOUT_MS || "180000", 10) || 180000;

function makeClientId(): string {
  const g = globalThis as AnyRecord;
  if (g.crypto && typeof g.crypto.randomUUID === "function") {
    return `pi-${g.crypto.randomUUID()}`;
  }
  return `pi-${process.pid}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function fmtGib(mib: unknown): string {
  const n = Number(mib);
  if (!Number.isFinite(n)) return "?";
  return (n / 1024).toFixed(1);
}

function isAssistantPayloadItem(item: AnyRecord): boolean {
  if (!item || typeof item !== "object") return false;
  if (item.role === "assistant") return true;
  if (item.type === "reasoning" || item.type === "function_call") return true;
  return false;
}

/**
 * Find the latest assistant responseId on the active session branch.
 * Returns null if the most recent assistant/compaction boundary was not produced
 * by this provider (e.g. after `/compact` or switching from another model).
 */
function findLatestBranchResponseId(ctx: AnyRecord): string | null {
  const sm = ctx?.sessionManager;
  if (!sm || typeof sm.getBranch !== "function") return null;
  const branch: AnyRecord[] = sm.getBranch() || [];
  for (let i = branch.length - 1; i >= 0; i--) {
    const entry = branch[i];
    if (!entry || typeof entry !== "object") continue;
    if (entry.type === "compaction" || entry.type === "branch_summary") {
      return null;
    }
    if (entry.type === "message" && entry.message?.role === "assistant") {
      const msg = entry.message;
      if (msg.provider !== PROVIDER_ID) return null;
      const rid = msg.responseId || msg.response_id;
      return typeof rid === "string" && rid.length > 0 ? rid : null;
    }
  }
  return null;
}

async function isResponseResumable(responseId: string): Promise<boolean> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 250);
  try {
    const res = await fetch(`${BASE_URL}/responses/${encodeURIComponent(responseId)}`, {
      method: "HEAD",
      signal: controller.signal,
    });
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

interface LeaseHttpResult {
  ok: boolean;
  status: number;
  body: AnyRecord | null;
  networkError?: string;
}

async function postJson(path: string, body: AnyRecord, timeoutMs: number): Promise<LeaseHttpResult> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    let parsed: AnyRecord | null = null;
    try {
      parsed = (await res.json()) as AnyRecord;
    } catch {
      parsed = null;
    }
    return { ok: res.ok, status: res.status, body: parsed };
  } catch (err: any) {
    return { ok: false, status: 0, body: null, networkError: String(err?.message || err) };
  } finally {
    clearTimeout(timer);
  }
}

async function deleteReq(path: string, timeoutMs: number): Promise<boolean> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${BASE_URL}${path}`, {
      method: "DELETE",
      signal: controller.signal,
    });
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

const GUARD = Symbol.for("qwen4.stateful.registered");

export default function qwen4StatefulExtension(pi: AnyRecord) {
  if ((globalThis as AnyRecord)[GUARD]) return;
  (globalThis as AnyRecord)[GUARD] = true;

  const clientId = makeClientId();
  let leaseHeld = false;
  let heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  let inFlightAcquire: Promise<boolean> | null = null;

  function setUiStatus(ctx: AnyRecord | undefined, text: string | undefined): void {
    try {
      ctx?.ui?.setStatus?.("qwen4", text);
    } catch {
      // Optional TUI helper; ignore if unsupported in this pi version.
    }
  }

  function notify(ctx: AnyRecord | undefined, msg: string, level: "info" | "warning" | "error" = "info"): void {
    try {
      ctx?.ui?.notify?.(msg, level);
    } catch {
      // Ignore in headless environments.
    }
  }

  function stopHeartbeat(): void {
    if (heartbeatTimer !== null) {
      clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }
  }

  function startHeartbeat(ctx?: AnyRecord): void {
    stopHeartbeat();
    heartbeatTimer = setInterval(async () => {
      if (!leaseHeld) {
        stopHeartbeat();
        return;
      }
      const res = await postJson(
        "/engine/leases",
        { client_id: clientId, ttl_s: LEASE_TTL_S, load: false },
        3000
      );
      if (res.ok && res.body && res.body.loaded === false) {
        // Engine was manually/idle unloaded elsewhere; stop heartbeating until next prompt or /load.
        leaseHeld = false;
        stopHeartbeat();
        setUiStatus(ctx, undefined);
      }
    }, HEARTBEAT_MS);
    if (typeof (heartbeatTimer as AnyRecord)?.unref === "function") {
      (heartbeatTimer as AnyRecord).unref();
    }
  }

  async function releaseLease(ctx?: AnyRecord): Promise<void> {
    const wasHeld = leaseHeld;
    leaseHeld = false;
    stopHeartbeat();
    setUiStatus(ctx, undefined);
    if (!wasHeld) return;
    await deleteReq(`/engine/leases/${encodeURIComponent(clientId)}`, 2000);
  }

  async function acquireWithPopup(ctx: AnyRecord | undefined, interactiveError: boolean): Promise<boolean> {
    if (process.env.QWEN4_LEASE_ENABLED === "0") {
      return true;
    }

    let force = false;
    while (true) {
      setUiStatus(ctx, "Loading Qwen4 weights...");
      const res = await postJson(
        "/engine/leases",
        { client_id: clientId, ttl_s: LEASE_TTL_S, load: true, force },
        LOAD_TIMEOUT_MS
      );

      if (res.ok && res.body?.loaded !== false) {
        leaseHeld = true;
        startHeartbeat(ctx);
        setUiStatus(ctx, undefined);
        return true;
      }

      setUiStatus(ctx, undefined);

      // Handle HTTP 507 insufficient_memory with interactive Retry / Force / Cancel popup.
      const errObj = res.body?.error;
      if (res.status === 507 && errObj?.code === "insufficient_memory") {
        const d = errObj.details || {};
        const avail = fmtGib(d.mem_available_mib);
        const need = fmtGib(d.threshold_mib);
        const model = fmtGib(d.required_mib);
        const headroom = fmtGib(d.headroom_mib);
        const shortfall = fmtGib(d.shortfall_mib);
        const title = `Insufficient RAM to load Qwen4 (${avail} GiB free / ${need} GiB needed — free ~${shortfall} GiB)`;
        const detailLine = `Need ${need} GiB (${model} GiB model + ${headroom} GiB headroom); ${avail} GiB available.`;

        if (ctx?.hasUI && typeof ctx?.ui?.select === "function") {
          const choice = await ctx.ui.select(title, [
            "Retry",
            "Load anyway (ignore RAM check)",
            "Cancel",
          ]);
          if (choice === "Retry") {
            force = false;
            continue;
          }
          if (typeof choice === "string" && choice.startsWith("Load anyway")) {
            force = true;
            continue;
          }
          notify(ctx, "Qwen4 not loaded. Free RAM and run /load or send a message to retry.", "warning");
          return false;
        }

        if (ctx?.hasUI && typeof ctx?.ui?.confirm === "function") {
          const retry = await ctx.ui.confirm(
            "Insufficient RAM to load Qwen4",
            `${detailLine}\n\nClose some apps to free ~${shortfall} GiB, then confirm to retry.`
          );
          if (retry) {
            force = false;
            continue;
          }
          notify(ctx, "Qwen4 not loaded. Run /load or send a message to retry.", "warning");
          return false;
        }

        if (interactiveError) {
          throw new Error(String(errObj.message || detailLine));
        }
        return false;
      }

      // Harness unreachable or other startup error.
      const msg = res.networkError
        ? `qwen4-harness unreachable at ${BASE_URL}: ${res.networkError}`
        : String(errObj?.message || `Failed to load Qwen4 (HTTP ${res.status})`);
      if (interactiveError) {
        throw new Error(msg);
      }
      notify(ctx, msg, "warning");
      return false;
    }
  }

  async function ensureEngineLoaded(ctx: AnyRecord | undefined, interactiveError = false): Promise<boolean> {
    if (leaseHeld) return true;
    if (inFlightAcquire) {
      return inFlightAcquire;
    }
    const p = acquireWithPopup(ctx, interactiveError).finally(() => {
      if (inFlightAcquire === p) {
        inFlightAcquire = null;
      }
    });
    inFlightAcquire = p;
    return p;
  }

  function isQwen4Provider(provider: unknown): boolean {
    return provider === PROVIDER_ID;
  }

  pi.registerProvider(PROVIDER_ID, {
    baseUrl: BASE_URL,
    apiKey: process.env.QWEN4_API_KEY || "local",
    api: "openai-responses",
    models: [
      {
        id: MODEL_ID,
        name: "Qwen4-35B-A3B Compact (local)",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: CONTEXT_WINDOW,
        maxTokens: MAX_TOKENS,
      },
    ],
  });

  // Eagerly acquire lease & load weights when a pi session starts on qwen4.
  pi.on("session_start", async (_event: AnyRecord, ctx: AnyRecord) => {
    if (isQwen4Provider(ctx?.model?.provider)) {
      await ensureEngineLoaded(ctx, false);
    }
  });

  // Acquire when switching to qwen4; release when switching away to another provider.
  pi.on("model_select", async (event: AnyRecord, ctx: AnyRecord) => {
    const nextProvider = event?.model?.provider ?? ctx?.model?.provider;
    if (isQwen4Provider(nextProvider)) {
      await ensureEngineLoaded(ctx, false);
    } else if (leaseHeld) {
      await releaseLease(ctx);
    }
  });

  // Release lease on session exit so weights unload after the grace period when last pi closes.
  pi.on("session_shutdown", async (event: AnyRecord, ctx: AnyRecord) => {
    await releaseLease(ctx);
    if (event?.reason === "reload") {
      (globalThis as AnyRecord)[GUARD] = false;
    }
  });

  // Optional slash commands for explicit residency control inside pi.
  if (typeof pi.registerCommand === "function") {
    pi.registerCommand("unload", {
      description: "Unload local Qwen4 weights from RAM immediately",
      handler: async (_args: string, ctx: AnyRecord) => {
        leaseHeld = false;
        stopHeartbeat();
        setUiStatus(ctx, undefined);
        const res = await postJson("/engine/unload", {}, 15000);
        if (res.ok) {
          notify(
            ctx,
            res.body?.unloaded ? "Qwen4 weights unloaded (RAM freed)." : "Qwen4 weights were already unloaded.",
            "info"
          );
        } else {
          notify(ctx, `Failed to unload Qwen4 (HTTP ${res.status || "network error"}).`, "error");
        }
      },
    });

    pi.registerCommand("load", {
      description: "Load local Qwen4 weights into RAM (with RAM pre-flight check)",
      handler: async (_args: string, ctx: AnyRecord) => {
        const ok = await ensureEngineLoaded(ctx, false);
        if (ok) {
          notify(ctx, "Qwen4 weights loaded and ready.", "info");
        }
      },
    });
  }

  pi.on("before_provider_request", async (event: AnyRecord, ctx: AnyRecord) => {
    const activeProvider = ctx?.model?.provider;
    if (!isQwen4Provider(activeProvider)) {
      return undefined;
    }

    // Ensure weights are loaded (handles retry after Cancel at startup, or after /unload).
    const ok = await ensureEngineLoaded(ctx, true);
    if (!ok) {
      throw new Error("Qwen4 model load cancelled (insufficient RAM).");
    }

    const payload = event?.payload;
    if (!payload || typeof payload !== "object") {
      return undefined;
    }

    const nextPayload: AnyRecord = { ...payload, store: true };
    const input = payload.input;
    if (!Array.isArray(input) || input.length === 0) {
      return nextPayload;
    }

    const lastRespId = findLatestBranchResponseId(ctx);
    if (!lastRespId) {
      delete nextPayload.previous_response_id;
      return nextPayload;
    }

    // Locate the end of the last assistant turn inside the rendered Responses input list.
    let lastAssistantIdx = -1;
    for (let i = input.length - 1; i >= 0; i--) {
      if (isAssistantPayloadItem(input[i])) {
        lastAssistantIdx = i;
        break;
      }
    }

    const delta = lastAssistantIdx >= 0 ? input.slice(lastAssistantIdx + 1) : [];
    if (delta.length === 0) {
      delete nextPayload.previous_response_id;
      return nextPayload;
    }

    if (await isResponseResumable(lastRespId)) {
      nextPayload.previous_response_id = lastRespId;
      nextPayload.input = delta;
      // Instructions and tools are already captured in the parent KV/GDN checkpoint,
      // though keeping tools allows the harness parser to coerce argument types.
      delete nextPayload.instructions;
      return nextPayload;
    }

    // Checkpoint evicted or daemon restarted: fall back cleanly to full-input rebuild.
    delete nextPayload.previous_response_id;
    return nextPayload;
  });
}
