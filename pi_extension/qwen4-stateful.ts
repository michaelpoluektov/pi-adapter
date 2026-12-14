/**
 * Stateful OpenAI Responses API adapter extension for pi (`pi-coding-agent`).
 *
 * - Registers the local `qwen4` provider (`api: "openai-responses"`) backed by `qwen4-harness`.
 * - Intercepts outgoing requests via `before_provider_request` to send `store: true`,
 *   `previous_response_id` (from the latest qwen4 assistant entry on the active branch),
 *   and only the delta input items strictly after that assistant turn.
 * - Probes `HEAD /v1/responses/<id>` (<1 ms on localhost) so evicted/restarted checkpoints
 *   fall back transparently to a full-input rebuild instead of failing the turn.
 */

type AnyRecord = Record<string, any>;

const PROVIDER_ID = process.env.QWEN4_PROVIDER_ID || "qwen4";
const BASE_URL = (process.env.QWEN4_HARNESS_URL || "http://127.0.0.1:8787/v1").replace(/\/+$/, "");
const MODEL_ID = process.env.QWEN4_MODEL_ID || "qwen4-35b-a3b-compact";
const CONTEXT_WINDOW = Number.parseInt(process.env.QWEN4_CONTEXT_WINDOW || "32768", 10) || 32768;
const MAX_TOKENS = Number.parseInt(process.env.QWEN4_MAX_TOKENS || "8192", 10) || 8192;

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

const GUARD = Symbol.for("qwen4.stateful.registered");

export default function qwen4StatefulExtension(pi: AnyRecord) {
  if ((globalThis as AnyRecord)[GUARD]) return;
  (globalThis as AnyRecord)[GUARD] = true;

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

  pi.on("before_provider_request", async (event: AnyRecord, ctx: AnyRecord) => {
    const activeProvider = ctx?.model?.provider;
    if (activeProvider !== PROVIDER_ID) {
      return undefined;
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
