/**
 * Interactive write-approval gate for pi (`pi-coding-agent`).
 *
 * Allows read-only tools (`read`, `grep`, `find`, `ls`) without interruption and
 * requires explicit interactive confirmation via `ctx.ui.confirm` before executing
 * `write`, `edit`, `bash`, or any non-read-only tool. Fails closed when no UI is
 * available (headless/print mode).
 */

type AnyRecord = Record<string, any>;

const READ_ONLY_TOOLS = new Set(["read", "grep", "find", "ls"]);

function truncate(s: string, maxLen: number): string {
  if (s.length <= maxLen) return s;
  return `${s.slice(0, maxLen)}… (${s.length - maxLen} more chars)`;
}

function describeToolCall(toolName: string, input: AnyRecord): { title: string; message: string } {
  const path = input?.path ?? input?.file_path ?? "";

  if (toolName === "write") {
    const content = typeof input?.content === "string" ? input.content : "";
    const lines = content ? content.split("\n").length : 0;
    const bytes = Buffer.byteLength(content, "utf8");
    return {
      title: `Approve write: ${path || "(unknown path)"}`,
      message: `Write ${lines} lines (${bytes} bytes) to ${path || "(unknown path)"}?`,
    };
  }

  if (toolName === "edit") {
    const oldTxt = typeof input?.oldText === "string" ? input.oldText : typeof input?.old_string === "string" ? input.old_string : "";
    const newTxt = typeof input?.newText === "string" ? input.newText : typeof input?.new_string === "string" ? input.new_string : "";
    const preview =
      oldTxt || newTxt
        ? `\n--- old ---\n${truncate(oldTxt, 240)}\n+++ new +++\n${truncate(newTxt, 240)}`
        : "";
    return {
      title: `Approve edit: ${path || "(unknown path)"}`,
      message: `Apply edit to ${path || "(unknown path)"}?${preview}`,
    };
  }

  if (toolName === "bash") {
    const cmd = typeof input?.command === "string" ? input.command : JSON.stringify(input ?? {});
    return {
      title: "Approve bash command",
      message: `Run shell command?\n\n$ ${truncate(cmd, 600)}`,
    };
  }

  return {
    title: `Approve tool: ${toolName}`,
    message: `Allow ${toolName} with arguments:\n${truncate(JSON.stringify(input ?? {}, null, 2), 500)}`,
  };
}

const GUARD = Symbol.for("qwen4.confirmWrites.registered");

export default function confirmWritesExtension(pi: AnyRecord) {
  if ((globalThis as AnyRecord)[GUARD]) return;
  (globalThis as AnyRecord)[GUARD] = true;

  pi.on("session_shutdown", async (event: AnyRecord) => {
    if (event?.reason === "reload") {
      (globalThis as AnyRecord)[GUARD] = false;
    }
  });

  pi.on("tool_call", async (event: AnyRecord, ctx: AnyRecord) => {
    if (process.env.QWEN4_ALLOW_UNCONFIRMED_WRITES === "1") {
      return undefined;
    }

    const toolName = String(event?.toolName ?? event?.name ?? "");
    if (READ_ONLY_TOOLS.has(toolName)) {
      return undefined;
    }

    if (!ctx?.hasUI || typeof ctx?.ui?.confirm !== "function") {
      return {
        block: true,
        reason: `Blocked ${toolName}: interactive confirmation required (no UI available).`,
      };
    }

    const { title, message } = describeToolCall(toolName, event?.input ?? {});
    const approved = await ctx.ui.confirm(title, message);
    if (!approved) {
      return {
        block: true,
        reason: `User denied ${toolName} execution.`,
      };
    }

    return undefined;
  });
}
