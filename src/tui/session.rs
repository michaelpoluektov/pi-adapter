use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::ClientToolCall;
use crate::qwen4_format::DEFAULT_MAX_TOOL_OUTPUT_TOKENS;
use crate::tui::session_store::{
    SESSION_FORMAT_VERSION, SavedSession, now_unix_secs, session_title,
};
use crate::util::new_uuid_v4;

pub const SUMMARIZATION_SYSTEM_PROMPT: &str = "You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.\n\nDo NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoticeLevel {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SessionEntry {
    User {
        text: String,
    },
    Assistant {
        response_id: Option<String>,
        reasoning: String,
        text: String,
        tool_calls: Vec<ClientToolCall>,
        /// "completed" | "incomplete" | "error" | "aborted"
        stop_reason: String,
    },
    ToolResult {
        call_id: String,
        tool_name: String,
        output_value: Value,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        display_text: String,
        is_error: bool,
    },
    Compaction {
        summary: String,
    },
    Notice {
        text: String,
        level: NoticeLevel,
    },
}

impl SessionEntry {
    pub fn tool_error(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        msg: impl Into<String>,
    ) -> Self {
        let text = msg.into();
        Self::ToolResult {
            call_id: call_id.into(),
            tool_name: tool_name.into(),
            output_value: Value::String(text.clone()),
            display_text: text,
            is_error: true,
        }
    }
}

/// Restore `display_text` on deserialized `ToolResult` entries where it was deduplicated on disk.
pub fn hydrate_session_entries(entries: &mut [SessionEntry]) {
    for entry in entries {
        if let SessionEntry::ToolResult {
            output_value,
            display_text,
            ..
        } = entry
            && display_text.is_empty()
        {
            *display_text = match output_value {
                Value::String(s) => s.clone(),
                Value::Array(parts) => parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n"),
                other => other.to_string(),
            };
        }
    }
}

/// Deduplicate `display_text` when it matches `output_value` so text tool results are stored once.
fn compact_entries_for_disk(entries: &[SessionEntry]) -> Vec<SessionEntry> {
    entries
        .iter()
        .map(|entry| match entry {
            SessionEntry::ToolResult {
                call_id,
                tool_name,
                output_value,
                display_text,
                is_error,
            } if output_value.as_str() == Some(display_text.as_str()) => SessionEntry::ToolResult {
                call_id: call_id.clone(),
                tool_name: tool_name.clone(),
                output_value: output_value.clone(),
                display_text: String::new(),
                is_error: *is_error,
            },
            other => other.clone(),
        })
        .collect()
}

pub struct SessionState {
    pub session_id: String,
    pub model_id: String,
    pub context_window: usize,
    pub max_tokens: usize,
    pub max_tool_output_tokens: usize,
    pub thinking_level: String,
    pub system_prompt: String,
    pub tools: Vec<Value>,
    pub entries: Vec<SessionEntry>,
}

impl SessionState {
    pub fn new(
        model_id: String,
        context_window: usize,
        max_tokens: usize,
        thinking_level: String,
        system_prompt: String,
        tools: Vec<Value>,
    ) -> Self {
        Self {
            session_id: new_uuid_v4(),
            model_id,
            context_window,
            max_tokens,
            max_tool_output_tokens: DEFAULT_MAX_TOOL_OUTPUT_TOKENS,
            thinking_level,
            system_prompt,
            tools,
            entries: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.session_id = new_uuid_v4();
        self.entries.clear();
    }

    pub fn from_saved(
        mut saved: SavedSession,
        fallback_model_id: &str,
        context_window: usize,
        max_tokens: usize,
        system_prompt: String,
        tools: Vec<Value>,
    ) -> Self {
        hydrate_session_entries(&mut saved.entries);
        let model_id = if saved.model_id.trim().is_empty() {
            fallback_model_id.to_string()
        } else {
            saved.model_id
        };
        let thinking_level = if saved.thinking_level.trim().is_empty() {
            "medium".to_string()
        } else {
            saved.thinking_level
        };
        Self {
            session_id: saved.session_id,
            model_id,
            context_window,
            max_tokens,
            max_tool_output_tokens: DEFAULT_MAX_TOOL_OUTPUT_TOKENS,
            thinking_level,
            system_prompt,
            tools,
            entries: saved.entries,
        }
    }

    pub fn to_saved(&self, cwd: &Path, tools: &[String], created_at: u64) -> SavedSession {
        let canon_cwd = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
        let now = now_unix_secs();
        SavedSession {
            version: SESSION_FORMAT_VERSION,
            session_id: self.session_id.clone(),
            cwd: canon_cwd.to_string_lossy().into_owned(),
            model_id: self.model_id.clone(),
            thinking_level: self.thinking_level.clone(),
            tools: tools.to_vec(),
            created_at: if created_at > 0 { created_at } else { now },
            updated_at: now,
            title: session_title(&self.entries),
            latest_response_id: self.latest_response_id().map(str::to_string),
            entries: compact_entries_for_disk(&self.entries),
        }
    }

    /// Build a `POST /v1/responses/warmup` payload matching the exact system prompt, tools,
    /// and reasoning effort used by `build_request_payload`.
    pub fn build_warmup_payload(&self) -> Value {
        let clamped_effort = clamp_thinking_level(&self.thinking_level);
        let mut body = serde_json::Map::new();
        body.insert("model".into(), Value::String(self.model_id.clone()));
        body.insert(
            "input".into(),
            json!([{
                "role": "developer",
                "content": self.system_prompt,
            }]),
        );
        if !self.tools.is_empty() {
            body.insert("tools".into(), Value::Array(self.tools.clone()));
        }
        if clamped_effort == "off" {
            body.insert("reasoning".into(), json!({ "effort": "none" }));
        } else {
            body.insert(
                "reasoning".into(),
                json!({ "effort": clamped_effort, "summary": "auto" }),
            );
        }
        Value::Object(body)
    }

    fn is_uncommitted_stop_reason(stop_reason: &str) -> bool {
        matches!(
            stop_reason,
            "error" | "aborted" | "cancelled" | "oom_kv_pages"
        )
    }

    /// Find the most recent valid assistant `response_id` strictly after any `Compaction` boundary
    /// (matching `qwen4-stateful.ts:findLatestBranchResponseId`).
    pub fn latest_response_id(&self) -> Option<&str> {
        for entry in self.entries.iter().rev() {
            match entry {
                SessionEntry::Compaction { .. } => return None,
                SessionEntry::Assistant {
                    response_id,
                    stop_reason,
                    ..
                } => {
                    if Self::is_uncommitted_stop_reason(stop_reason) {
                        continue;
                    }
                    return response_id.as_deref().filter(|s| !s.is_empty());
                }
                _ => {}
            }
        }
        None
    }

    fn push_entry_items(entry: &SessionEntry, input: &mut Vec<Value>) {
        match entry {
            SessionEntry::Notice { .. } => {}
            SessionEntry::Compaction { summary } => {
                input.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "input_text",
                        "text": format_compaction_replay(summary)
                    }]
                }));
            }
            SessionEntry::User { text } => {
                input.push(json!({
                    "role": "user",
                    "content": [{ "type": "input_text", "text": text }]
                }));
            }
            SessionEntry::Assistant {
                reasoning,
                text,
                tool_calls,
                stop_reason,
                ..
            } => {
                if Self::is_uncommitted_stop_reason(stop_reason) {
                    return;
                }
                if !reasoning.is_empty() {
                    input.push(json!({
                        "type": "reasoning",
                        "status": "completed",
                        "summary": [{ "type": "summary_text", "text": reasoning }]
                    }));
                }
                if !text.is_empty() {
                    input.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{ "type": "output_text", "text": text, "annotations": [] }]
                    }));
                }
                for tc in tool_calls {
                    input.push(json!({
                        "type": "function_call",
                        "id": tc.fc_id,
                        "call_id": tc.call_id,
                        "name": tc.name,
                        "status": "completed",
                        "arguments": tc.arguments,
                    }));
                }
            }
            SessionEntry::ToolResult {
                call_id,
                output_value,
                ..
            } => {
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output_value,
                }));
            }
        }
    }

    fn compaction_start_idx(&self) -> usize {
        self.entries
            .iter()
            .rposition(|e| matches!(e, SessionEntry::Compaction { .. }))
            .unwrap_or(0)
    }

    /// Build the full Responses API `input` array starting from the latest compaction boundary
    /// (exact `PI_SPEC.md` Section 4.2 + Section 6.1 format).
    pub fn build_full_input(&self) -> Vec<Value> {
        let start_idx = self.compaction_start_idx();
        let mut input = Vec::with_capacity(self.entries.len() - start_idx + 1);
        input.push(json!({
            "role": "developer",
            "content": self.system_prompt,
        }));
        for entry in &self.entries[start_idx..] {
            Self::push_entry_items(entry, &mut input);
        }
        input
    }

    /// Build only the delta `input` items strictly after the last non-error/non-aborted assistant
    /// turn without materializing the full conversation JSON DOM.
    fn build_delta_input(&self) -> Vec<Value> {
        let start_idx = self.compaction_start_idx();
        let slice = &self.entries[start_idx..];
        let last_asst_rel = slice.iter().rposition(|entry| match entry {
            SessionEntry::Assistant {
                reasoning,
                text,
                tool_calls,
                stop_reason,
                ..
            } => {
                !Self::is_uncommitted_stop_reason(stop_reason)
                    && (!reasoning.is_empty() || !text.is_empty() || !tool_calls.is_empty())
            }
            _ => false,
        });
        let Some(idx) = last_asst_rel else {
            return Vec::new();
        };
        let tail = &slice[idx + 1..];
        let mut delta = Vec::with_capacity(tail.len());
        for entry in tail {
            Self::push_entry_items(entry, &mut delta);
        }
        delta
    }

    /// Estimate input token count directly from `entries` without serializing JSON DOMs.
    fn estimate_input_tokens(&self) -> usize {
        let mut total = (self.system_prompt.len() + 40).div_ceil(4);
        let start_idx = self.compaction_start_idx();
        for entry in &self.entries[start_idx..] {
            match entry {
                SessionEntry::Notice { .. } => {}
                SessionEntry::Compaction { summary } => {
                    total += (summary.len() + 140).div_ceil(4);
                }
                SessionEntry::User { text } => {
                    total += (text.len() + 48).div_ceil(4);
                }
                SessionEntry::Assistant {
                    reasoning,
                    text,
                    tool_calls,
                    stop_reason,
                    ..
                } => {
                    if Self::is_uncommitted_stop_reason(stop_reason) {
                        continue;
                    }
                    if !reasoning.is_empty() {
                        total += (reasoning.len() + 72).div_ceil(4);
                    }
                    if !text.is_empty() {
                        total += (text.len() + 96).div_ceil(4);
                    }
                    for tc in tool_calls {
                        total += (tc.name.len() + tc.arguments.len() + 96).div_ceil(4);
                    }
                }
                SessionEntry::ToolResult {
                    output_value,
                    display_text,
                    ..
                } => {
                    let approx_bytes = match output_value {
                        Value::String(s) => s.len() + 64,
                        _ => display_text.len() + 96,
                    };
                    let est = approx_bytes.div_ceil(4);
                    if self.max_tool_output_tokens > 0 {
                        total += est.min(self.max_tool_output_tokens);
                    } else {
                        total += est;
                    }
                }
            }
        }
        total
    }

    /// Build the exact Responses API request payload, using stateful `previous_response_id` delta
    /// when `resumable_prev_id` is `Some` and delta items exist after the last assistant turn.
    pub fn build_request_payload(&self, resumable_prev_id: Option<&str>) -> Value {
        let est_input_tokens = self.estimate_input_tokens();
        let clamped_max_out =
            clamp_max_output_tokens(self.context_window, self.max_tokens, est_input_tokens);

        let (prev_id_to_send, input_to_send) = if let Some(prev_id) = resumable_prev_id {
            let delta = self.build_delta_input();
            if !delta.is_empty() {
                (Some(prev_id), delta)
            } else {
                (None, self.build_full_input())
            }
        } else {
            (None, self.build_full_input())
        };

        let clamped_effort = clamp_thinking_level(&self.thinking_level);
        let mut body = serde_json::Map::new();
        body.insert("model".into(), Value::String(self.model_id.clone()));
        body.insert("input".into(), Value::Array(input_to_send));
        if !self.tools.is_empty() {
            body.insert("tools".into(), Value::Array(self.tools.clone()));
        }
        body.insert("stream".into(), Value::Bool(true));
        body.insert("store".into(), Value::Bool(true));
        body.insert("max_output_tokens".into(), json!(clamped_max_out));
        body.insert(
            "prompt_cache_key".into(),
            Value::String(self.session_id.clone()),
        );
        if let Some(pid) = prev_id_to_send {
            body.insert(
                "previous_response_id".into(),
                Value::String(pid.to_string()),
            );
        }

        if clamped_effort == "off" {
            body.insert("reasoning".into(), json!({ "effort": "none" }));
        } else {
            body.insert(
                "reasoning".into(),
                json!({ "effort": clamped_effort, "summary": "auto" }),
            );
            body.insert("include".into(), json!(["reasoning.encrypted_content"]));
        }

        Value::Object(body)
    }

    /// Build a standalone non-stored Responses API request to summarize the conversation
    /// (exact `PI_SPEC.md` Section 6.1 compaction prompt + file operations tracking).
    pub fn build_compaction_request(&self, custom_instructions: Option<&str>) -> Option<(Value, String)> {
        let start_idx = self
            .entries
            .iter()
            .rposition(|e| matches!(e, SessionEntry::Compaction { .. }))
            .unwrap_or(0);
        let slice = &self.entries[start_idx..];
        let mut prev_summary: Option<&str> = None;
        let mut parts: Vec<String> = Vec::new();
        let mut read_files: BTreeSet<String> = BTreeSet::new();
        let mut modified_files: BTreeSet<String> = BTreeSet::new();

        for entry in slice {
            match entry {
                SessionEntry::Compaction { summary } => prev_summary = Some(summary.as_str()),
                SessionEntry::User { text } => parts.push(format!("[User]: {text}")),
                SessionEntry::Assistant {
                    text,
                    tool_calls,
                    stop_reason,
                    ..
                } => {
                    if Self::is_uncommitted_stop_reason(stop_reason) {
                        continue;
                    }
                    if !text.is_empty() {
                        parts.push(format!("[Assistant]: {text}"));
                    }
                    if !tool_calls.is_empty() {
                        let mut calls_fmt = Vec::new();
                        for tc in tool_calls {
                            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.arguments) {
                                if let Some(p) = map.get("path").and_then(|v| v.as_str()) {
                                    if tc.name == "read" {
                                        read_files.insert(p.to_string());
                                    } else if tc.name == "write" || tc.name == "edit" {
                                        modified_files.insert(p.to_string());
                                    }
                                }
                                let args_kv: Vec<String> =
                                    map.iter().map(|(k, v)| format!("{k}={v}")).collect();
                                calls_fmt.push(format!("{}({})", tc.name, args_kv.join(", ")));
                            } else {
                                calls_fmt.push(format!("{}({})", tc.name, tc.arguments));
                            }
                        }
                        parts.push(format!("[Assistant tool calls]: {}", calls_fmt.join("; ")));
                    }
                }
                SessionEntry::ToolResult { display_text, .. } => {
                    let count = display_text.chars().count();
                    let rendered = if count > 2000 {
                        let head: String = display_text.chars().take(2000).collect();
                        format!(
                            "{head}\n\n[... {} more characters truncated]",
                            count - 2000
                        )
                    } else {
                        display_text.clone()
                    };
                    parts.push(format!("[Tool result]: {rendered}"));
                }
                SessionEntry::Notice { .. } => {}
            }
        }

        if parts.is_empty() {
            return None;
        }

        let conv_text = parts.join("\n\n");
        let base_prompt = if prev_summary.is_some() {
            "The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.\n\n\
             Update the existing structured summary with new information. RULES:\n\
             - PRESERVE all existing information from the previous summary\n\
             - ADD new progress, decisions, and context from the new messages\n\
             - UPDATE the Progress section: move items from \"In Progress\" to \"Done\" when completed\n\
             - UPDATE \"Next Steps\" based on what was accomplished\n\
             - PRESERVE exact file paths, function names, and error messages\n\
             - If something is no longer relevant, you may remove it\n\n\
             Use this EXACT format:\n\n\
             ## Goal\n\
             [Preserve existing goals, add new ones if the task expanded]\n\n\
             ## Constraints & Preferences\n\
             - [Preserve existing, add new ones discovered]\n\n\
             ## Progress\n\
             ### Done\n\
             - [x] [Include previously done items AND newly completed items]\n\n\
             ### In Progress\n\
             - [ ] [Current work - update based on progress]\n\n\
             ### Blocked\n\
             - [Current blockers - remove if resolved]\n\n\
             ## Key Decisions\n\
             - **[Decision]**: [Brief rationale] (preserve all previous, add new)\n\n\
             ## Next Steps\n\
             1. [Update based on current state]\n\n\
             ## Critical Context\n\
             - [Preserve important context, add new if needed]\n\n\
             Keep each section concise. Preserve exact file paths, function names, and error messages."
        } else {
            "The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.\n\n\
             Use this EXACT format:\n\n\
             ## Goal\n\
             [What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]\n\n\
             ## Constraints & Preferences\n\
             - [Any constraints, preferences, or requirements mentioned by user]\n\
             - [Or \"(none)\" if none were mentioned]\n\n\
             ## Progress\n\
             ### Done\n\
             - [x] [Completed tasks/changes]\n\n\
             ### In Progress\n\
             - [ ] [Current work]\n\n\
             ### Blocked\n\
             - [Issues preventing progress, if any]\n\n\
             ## Key Decisions\n\
             - **[Decision]**: [Brief rationale]\n\n\
             ## Next Steps\n\
             1. [Ordered list of what should happen next]\n\n\
             ## Critical Context\n\
             - [Any data, examples, or references needed to continue]\n\
             - [Or \"(none)\" if not applicable]\n\n\
             Keep each section concise. Preserve exact file paths, function names, and error messages."
        };

        let mut user_prompt = format!("<conversation>\n{conv_text}\n</conversation>\n\n");
        if let Some(prev) = prev_summary {
            user_prompt.push_str(&format!(
                "<previous-summary>\n{prev}\n</previous-summary>\n\n"
            ));
        }
        user_prompt.push_str(base_prompt);
        if let Some(extra) = custom_instructions.map(str::trim).filter(|s| !s.is_empty()) {
            user_prompt.push_str(&format!("\n\nAdditional focus: {extra}"));
        }

        let mut file_tags = String::new();
        let read_only: Vec<String> = read_files
            .difference(&modified_files)
            .cloned()
            .collect();
        if !read_only.is_empty() {
            file_tags.push_str(&format!(
                "\n\n<read-files>\n{}\n</read-files>",
                read_only.join("\n")
            ));
        }
        if !modified_files.is_empty() {
            let mods: Vec<String> = modified_files.into_iter().collect();
            file_tags.push_str(&format!(
                "\n\n<modified-files>\n{}\n</modified-files>",
                mods.join("\n")
            ));
        }

        let req = json!({
            "model": self.model_id,
            "input": [
                { "role": "developer", "content": SUMMARIZATION_SYSTEM_PROMPT },
                { "role": "user", "content": [{ "type": "input_text", "text": user_prompt }] }
            ],
            "stream": true,
            "store": false,
            "max_output_tokens": 4096,
            "reasoning": { "effort": "low", "summary": "auto" }
        });
        Some((req, file_tags))
    }
}

pub fn format_compaction_replay(summary: &str) -> String {
    format!(
        "The conversation history before this point was compacted into the following summary:\n\n<summary>\n{summary}\n</summary>"
    )
}

pub fn clamp_thinking_level(level: &str) -> &'static str {
    match level.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "false" => "off",
        "minimal" => "minimal",
        "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => "medium",
    }
}

fn clamp_max_output_tokens(context_window: usize, model_max: usize, est_input: usize) -> usize {
    let margin = 4096usize.max(((est_input as f64) * 0.15).ceil() as usize);
    let mut room = context_window.saturating_sub(est_input.saturating_add(margin));
    if room < 32768 {
        room = 32768.min(context_window.saturating_sub(est_input.saturating_add(4096)));
    }
    model_max.min(room.max(1)).max(16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_request_slices_strictly_after_last_assistant_and_keeps_tools() {
        let mut s = SessionState::new(
            "qwen4-35b-a3b-compact".into(),
            32768,
            8192,
            "medium".into(),
            "SYS".into(),
            vec![json!({"type": "function", "name": "read"})],
        );
        s.entries.push(SessionEntry::User { text: "hi".into() });
        s.entries.push(SessionEntry::Assistant {
            response_id: Some("resp_1".into()),
            reasoning: "think".into(),
            text: "hello".into(),
            tool_calls: vec![],
            stop_reason: "completed".into(),
        });
        s.entries.push(SessionEntry::User {
            text: "follow up".into(),
        });

        assert_eq!(s.latest_response_id(), Some("resp_1"));

        // Uncommitted server-side cancelled / oom_kv_pages turns must not shadow resp_1 or replay.
        s.entries.push(SessionEntry::Assistant {
            response_id: Some("resp_cancelled".into()),
            reasoning: "partial".into(),
            text: "partial".into(),
            tool_calls: vec![],
            stop_reason: "cancelled".into(),
        });
        s.entries.push(SessionEntry::Assistant {
            response_id: Some("resp_oom".into()),
            reasoning: "".into(),
            text: "oom".into(),
            tool_calls: vec![],
            stop_reason: "oom_kv_pages".into(),
        });
        assert_eq!(s.latest_response_id(), Some("resp_1"));
        let full_with_skipped = s.build_full_input();
        assert!(!full_with_skipped.iter().any(|v| v.to_string().contains("oom")));
        s.entries.truncate(s.entries.len() - 2);

        let delta_req = s.build_request_payload(Some("resp_1"));
        assert_eq!(delta_req["previous_response_id"], "resp_1");
        assert_eq!(delta_req["input"].as_array().unwrap().len(), 1);
        assert_eq!(delta_req["input"][0]["role"], "user");
        assert_eq!(delta_req["tools"].as_array().unwrap().len(), 1);
        assert!(delta_req.get("instructions").is_none());

        // Fallback full request when previous_response_id is not resumable
        let full_req = s.build_request_payload(None);
        assert!(full_req.get("previous_response_id").is_none());
        assert_eq!(full_req["input"][0]["role"], "developer");
        assert_eq!(full_req["input"][0]["content"], "SYS");

        // Iterative compaction places <conversation> before <previous-summary> and uses UPDATE prompt
        s.entries.push(SessionEntry::Compaction {
            summary: "## Goal\nPrior goal".into(),
        });
        s.entries.push(SessionEntry::User {
            text: "new work".into(),
        });
        let (comp_req, _) = s.build_compaction_request(None).unwrap();
        let prompt_txt = comp_req["input"][1]["content"][0]["text"].as_str().unwrap();
        let c_pos = prompt_txt.find("<conversation>").unwrap();
        let p_pos = prompt_txt.find("<previous-summary>").unwrap();
        assert!(c_pos < p_pos);
        assert!(prompt_txt.contains("NEW conversation messages to incorporate"));
    }

    #[test]
    fn large_tool_outputs_do_not_over_clamp_max_output_tokens() {
        let mut s = SessionState::new(
            "qwen4-35b-a3b-compact".into(),
            32768,
            8192,
            "medium".into(),
            "SYS".into(),
            vec![],
        );
        s.entries.push(SessionEntry::User { text: "inspect".into() });
        // 4 x 40 KiB tool outputs would look like ~40K tokens uncapped, choking max_output_tokens
        // to 16 if SessionState ignored the daemon's 2048-token per-tool cap.
        let huge = "x".repeat(40_000);
        for i in 0..4 {
            s.entries.push(SessionEntry::ToolResult {
                call_id: format!("call_{i}"),
                tool_name: "read".into(),
                output_value: Value::String(huge.clone()),
                display_text: huge.clone(),
                is_error: false,
            });
        }
        let req = s.build_request_payload(None);
        assert_eq!(req["max_output_tokens"].as_u64(), Some(8192));
    }

    #[test]
    fn tool_result_dedup_roundtrip_legacy_compat_and_xhigh_thinking() {
        assert_eq!(clamp_thinking_level("xhigh"), "xhigh");
        assert_eq!(clamp_thinking_level("max"), "xhigh");
        assert_eq!(clamp_thinking_level("high"), "high");

        let tmp = crate::util::TestTempDir::new().unwrap();
        let mut s = SessionState::new(
            "qwen4-test".into(),
            32768,
            8192,
            "xhigh".into(),
            "SYS".into(),
            vec![],
        );
        let payload = "BIG_TOOL_TEXT_SENTINEL".repeat(50);
        s.entries.push(SessionEntry::User { text: "go".into() });
        s.entries.push(SessionEntry::ToolResult {
            call_id: "c1".into(),
            tool_name: "read".into(),
            output_value: Value::String(payload.clone()),
            display_text: payload.clone(),
            is_error: false,
        });

        let saved = s.to_saved(tmp.path(), &["read".into()], 1000);
        let raw_json = serde_json::to_string(&saved).unwrap();
        // Compact JSON must omit duplicated `display_text` so payload appears only once on disk.
        assert_eq!(raw_json.matches("BIG_TOOL_TEXT_SENTINEL").count(), 50);
        assert!(!raw_json.contains("\"display_text\""));

        // Re-loading restores `display_text` transparently.
        let reloaded = SessionState::from_saved(saved, "qwen4-test", 32768, 8192, "SYS".into(), vec![]);
        match &reloaded.entries[1] {
            SessionEntry::ToolResult { display_text, .. } => assert_eq!(display_text, &payload),
            other => panic!("expected ToolResult, got {other:?}"),
        }

        // Legacy JSON containing explicit `display_text` continues to deserialize intact.
        let legacy: SessionEntry = serde_json::from_value(json!({
            "kind": "tool_result",
            "call_id": "c_old",
            "tool_name": "read",
            "output_value": "raw_val",
            "display_text": "custom_display",
            "is_error": false
        }))
        .unwrap();
        let mut legacy_vec = vec![legacy];
        hydrate_session_entries(&mut legacy_vec);
        match &legacy_vec[0] {
            SessionEntry::ToolResult { display_text, .. } => assert_eq!(display_text, "custom_display"),
            other => panic!("expected ToolResult, got {other:?}"),
        }
    }
}
