use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde_json::Value;

use crate::tools::bash;
use crate::tools::sandbox::{
    self, ReadOnlyPolicy, SandboxPolicy, SandboxPolicyDecision, SandboxProbe,
};
use crate::tools::{SessionToolEnv, ToolExecResult, execute_tool};

pub const READ_ONLY_TOOLS: &[&str] = &["read", "grep", "find", "ls"];

pub fn is_read_only_tool(tool_name: &str) -> bool {
    READ_ONLY_TOOLS.contains(&tool_name)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalPrompt {
    pub tool_name: String,
    pub title: String,
    pub message: String,
}

fn truncate_chars(s: &str, max_len: usize) -> String {
    let count = s.chars().count();
    if count <= max_len {
        return s.to_string();
    }
    let head: String = s.chars().take(max_len).collect();
    format!("{head}… ({} more chars)", count - max_len)
}

/// Exact mirror of `confirm-writes.ts:describeToolCall` (enhanced to also preview `edits[]`).
pub fn describe_tool_call(tool_name: &str, input: &Value) -> ApprovalPrompt {
    let path = input
        .get("path")
        .or_else(|| input.get("file_path"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("(unknown path)");

    match tool_name {
        "write" => {
            let content = input.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let lines = if content.is_empty() {
                0
            } else {
                content.split('\n').count()
            };
            let bytes = content.len();
            ApprovalPrompt {
                tool_name: tool_name.to_string(),
                title: format!("Approve write: {path}"),
                message: format!("Write {lines} lines ({bytes} bytes) to {path}?"),
            }
        }
        "edit" => {
            let mut preview = String::new();
            if let Some(edits) = input.get("edits").and_then(|v| v.as_array()) {
                for (i, ed) in edits.iter().take(3).enumerate() {
                    let old_t = ed.get("oldText").and_then(|v| v.as_str()).unwrap_or("");
                    let new_t = ed.get("newText").and_then(|v| v.as_str()).unwrap_or("");
                    if edits.len() > 1 {
                        preview.push_str(&format!("\n[edit {}/{}]", i + 1, edits.len()));
                    }
                    preview.push_str(&format!(
                        "\n--- old ---\n{}\n+++ new +++\n{}",
                        truncate_chars(old_t, 240),
                        truncate_chars(new_t, 240)
                    ));
                }
                if edits.len() > 3 {
                    preview.push_str(&format!("\n… (+{} more edit(s))", edits.len() - 3));
                }
            } else {
                let old_t = input
                    .get("oldText")
                    .or_else(|| input.get("old_string"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let new_t = input
                    .get("newText")
                    .or_else(|| input.get("new_string"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !old_t.is_empty() || !new_t.is_empty() {
                    preview = format!(
                        "\n--- old ---\n{}\n+++ new +++\n{}",
                        truncate_chars(old_t, 240),
                        truncate_chars(new_t, 240)
                    );
                }
            }
            ApprovalPrompt {
                tool_name: tool_name.to_string(),
                title: format!("Approve edit: {path}"),
                message: format!("Apply edit to {path}?{preview}"),
            }
        }
        "bash" => {
            let cmd = input
                .get("command")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| input.to_string());
            ApprovalPrompt {
                tool_name: tool_name.to_string(),
                title: "Approve bash command".to_string(),
                message: format!("Run shell command?\n\n$ {}", truncate_chars(&cmd, 600)),
            }
        }
        _ => {
            let pretty = serde_json::to_string_pretty(input).unwrap_or_else(|_| "{}".to_string());
            ApprovalPrompt {
                tool_name: tool_name.to_string(),
                title: format!("Approve tool: {tool_name}"),
                message: format!(
                    "Allow {tool_name} with arguments:\n{}",
                    truncate_chars(&pretty, 500)
                ),
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateDecision {
    Allow,
    RequireApproval(ApprovalPrompt),
    Block(String),
}

pub fn check_tool_gate(
    tool_name: &str,
    input: &Value,
    allow_unconfirmed: bool,
    has_ui: bool,
) -> GateDecision {
    if allow_unconfirmed || std::env::var("QWEN4_ALLOW_UNCONFIRMED_WRITES").as_deref() == Ok("1") {
        return GateDecision::Allow;
    }
    if is_read_only_tool(tool_name) {
        return GateDecision::Allow;
    }
    if !has_ui {
        return GateDecision::Block(format!(
            "Blocked {tool_name}: interactive confirmation required (no UI available)."
        ));
    }
    GateDecision::RequireApproval(describe_tool_call(tool_name, input))
}

pub fn describe_bash_with_sandbox(input: &Value, sandbox_note: &str) -> ApprovalPrompt {
    let cmd = input
        .get("command")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| input.to_string());
    ApprovalPrompt {
        tool_name: "bash".to_string(),
        title: "Approve bash command".to_string(),
        message: format!(
            "Run shell command?\n\n$ {}\n\n{sandbox_note}",
            truncate_chars(&cmd, 600)
        ),
    }
}

pub fn denied_reason(tool_name: &str) -> String {
    format!("User denied {tool_name} execution.")
}

/// Unified permission gate + execution entry point for both interactive TUI and headless mode.
///
/// - Read-only built-in tools (or runs with unconfirmed writes allowed) execute directly.
/// - `bash` commands (unless `CHARDX_SANDBOX=0`) are probed inside a `bwrap` CoW overlay
///   sandbox first: read-only commands pass automatically without prompting, while mutations,
///   blocked read-only writes, blocked network access, or sandbox failures fail closed
///   (requiring interactive approval in TUI or blocking in headless mode).
/// - All other mutating tools (`write`, `edit`, or unsandboxed `bash`) use `check_tool_gate`.
#[allow(clippy::too_many_arguments)]
pub async fn execute_tool_with_gate<F, Fut>(
    tool_name: &str,
    parsed_args: &Value,
    cwd: &Path,
    session_env: &SessionToolEnv,
    allow_unconfirmed: bool,
    has_ui: bool,
    abort: Option<&Arc<AtomicBool>>,
    request_approval: F,
) -> ToolExecResult
where
    F: FnOnce(ApprovalPrompt) -> Fut,
    Fut: Future<Output = bool>,
{
    if allow_unconfirmed
        || std::env::var("QWEN4_ALLOW_UNCONFIRMED_WRITES").as_deref() == Ok("1")
        || is_read_only_tool(tool_name)
    {
        return execute_tool(tool_name, parsed_args, cwd, session_env, abort).await;
    }

    if tool_name == "bash" && sandbox::sandbox_enabled() {
        return match sandbox::probe_bash(parsed_args, cwd, session_env, abort).await {
            SandboxProbe::Aborted(res) | SandboxProbe::InvalidInput(res) => res,
            SandboxProbe::Completed(obs) => match ReadOnlyPolicy.evaluate(&obs) {
                SandboxPolicyDecision::Allow => obs.result,
                SandboxPolicyDecision::Deny(reason) => ToolExecResult::err(reason),
                SandboxPolicyDecision::RequireApproval(summary) => {
                    if !has_ui {
                        return ToolExecResult::err(format!(
                            "Blocked bash: {summary} (interactive confirmation required; no UI available)."
                        ));
                    }
                    let prompt = describe_bash_with_sandbox(parsed_args, &summary);
                    if request_approval(prompt).await {
                        bash::execute(parsed_args, cwd, session_env, abort).await
                    } else {
                        ToolExecResult::err(denied_reason("bash"))
                    }
                }
            },
            SandboxProbe::Unavailable(err) => {
                if !has_ui {
                    return ToolExecResult::err(format!(
                        "Blocked bash: sandbox unavailable ({err}); interactive confirmation required (no UI available)."
                    ));
                }
                let note =
                    format!("Sandbox unavailable ({err}); approval required to run directly.");
                let prompt = describe_bash_with_sandbox(parsed_args, &note);
                if request_approval(prompt).await {
                    bash::execute(parsed_args, cwd, session_env, abort).await
                } else {
                    ToolExecResult::err(denied_reason("bash"))
                }
            }
        };
    }

    match check_tool_gate(tool_name, parsed_args, allow_unconfirmed, has_ui) {
        GateDecision::Allow => execute_tool(tool_name, parsed_args, cwd, session_env, abort).await,
        GateDecision::Block(reason) => ToolExecResult::err(reason),
        GateDecision::RequireApproval(prompt) => {
            if request_approval(prompt).await {
                execute_tool(tool_name, parsed_args, cwd, session_env, abort).await
            } else {
                ToolExecResult::err(denied_reason(tool_name))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn gate_allows_read_only_and_blocks_writes_headless() {
        for ro in ["read", "grep", "find", "ls"] {
            assert_eq!(check_tool_gate(ro, &json!({}), false, false), GateDecision::Allow);
        }
        match check_tool_gate("bash", &json!({"command": "rm -rf /"}), false, false) {
            GateDecision::Block(msg) => {
                assert_eq!(
                    msg,
                    "Blocked bash: interactive confirmation required (no UI available)."
                );
            }
            other => panic!("expected Block, got {other:?}"),
        }
        match check_tool_gate("write", &json!({"path": "a.txt", "content": "hi\n"}), false, true) {
            GateDecision::RequireApproval(p) => {
                assert_eq!(p.title, "Approve write: a.txt");
                assert!(p.message.contains("Write 2 lines (3 bytes) to a.txt?"));
            }
            other => panic!("expected RequireApproval, got {other:?}"),
        }
    }
}
