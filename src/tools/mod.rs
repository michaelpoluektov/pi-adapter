pub mod bash;
pub mod edit;
pub mod gate;
pub mod path_utils;
pub mod read;
pub mod search;
pub mod truncate;
pub mod write;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde_json::{Value, json};

#[derive(Debug, Clone)]
pub enum ToolContentBlock {
    Text(String),
    Image {
        data_base64: String,
        mime_type: String,
    },
}

#[derive(Debug, Clone)]
pub struct ToolExecResult {
    pub blocks: Vec<ToolContentBlock>,
    pub is_error: bool,
}

impl ToolExecResult {
    pub fn ok_text(text: impl Into<String>) -> Self {
        Self {
            blocks: vec![ToolContentBlock::Text(text.into())],
            is_error: false,
        }
    }

    pub fn err(msg: impl Into<String>) -> Self {
        Self {
            blocks: vec![ToolContentBlock::Text(msg.into())],
            is_error: true,
        }
    }

    pub fn as_text(&self) -> String {
        let mut parts = Vec::new();
        for b in &self.blocks {
            if let ToolContentBlock::Text(t) = b {
                parts.push(t.as_str());
            }
        }
        parts.join("\n")
    }

    /// Render as OpenAI Responses API `function_call_output.output` (string if text-only,
    /// array of `input_text` + `input_image` parts if images are attached).
    pub fn to_responses_output_value(&self) -> Value {
        let has_image = self
            .blocks
            .iter()
            .any(|b| matches!(b, ToolContentBlock::Image { .. }));
        if !has_image {
            let txt = self.as_text();
            if txt.is_empty() {
                return Value::String("(no tool output)".to_string());
            }
            return Value::String(txt);
        }
        let mut parts = Vec::new();
        for b in &self.blocks {
            match b {
                ToolContentBlock::Text(t) => {
                    parts.push(json!({ "type": "input_text", "text": t }));
                }
                ToolContentBlock::Image {
                    data_base64,
                    mime_type,
                } => {
                    parts.push(json!({
                        "type": "input_image",
                        "detail": "auto",
                        "image_url": format!("data:{mime_type};base64,{data_base64}")
                    }));
                }
            }
        }
        Value::Array(parts)
    }
}

#[derive(Debug, Clone)]
pub struct SessionToolEnv {
    pub session_id: String,
    pub provider: String,
    pub model: String,
    pub reasoning_level: String,
}

pub fn is_known_tool(name: &str) -> bool {
    matches!(
        name,
        "read" | "bash" | "edit" | "write" | "grep" | "find" | "ls"
    )
}

pub fn prepare_tool_arguments(name: &str, args: &Value) -> Value {
    if name == "edit" {
        edit::prepare_edit_arguments(args)
    } else {
        args.clone()
    }
}

pub fn tool_definitions_for(selected_tools: &[String]) -> Vec<Value> {
    let mut out = Vec::new();
    for name in selected_tools {
        match name.as_str() {
            "read" => out.push(read::tool_definition()),
            "bash" => out.push(bash::tool_definition()),
            "edit" => out.push(edit::tool_definition()),
            "write" => out.push(write::tool_definition()),
            "grep" => out.push(search::grep_tool_definition()),
            "find" => out.push(search::find_tool_definition()),
            "ls" => out.push(search::ls_tool_definition()),
            _ => {}
        }
    }
    out
}

pub async fn execute_tool(
    name: &str,
    args: &Value,
    cwd: &Path,
    session_env: &SessionToolEnv,
    abort: Option<&Arc<AtomicBool>>,
) -> ToolExecResult {
    match name {
        "read" => {
            let a = args.clone();
            let c = cwd.to_path_buf();
            tokio::task::spawn_blocking(move || read::execute(&a, &c))
                .await
                .unwrap_or_else(|e| ToolExecResult::err(format!("read task failed: {e}")))
        }
        "write" => {
            let a = args.clone();
            let c = cwd.to_path_buf();
            tokio::task::spawn_blocking(move || write::execute(&a, &c))
                .await
                .unwrap_or_else(|e| ToolExecResult::err(format!("write task failed: {e}")))
        }
        "edit" => {
            let a = args.clone();
            let c = cwd.to_path_buf();
            tokio::task::spawn_blocking(move || edit::execute(&a, &c))
                .await
                .unwrap_or_else(|e| ToolExecResult::err(format!("edit task failed: {e}")))
        }
        "bash" => bash::execute(args, cwd, session_env, abort).await,
        "grep" => {
            let a = args.clone();
            let c = cwd.to_path_buf();
            tokio::task::spawn_blocking(move || search::execute_grep(&a, &c))
                .await
                .unwrap_or_else(|e| ToolExecResult::err(format!("grep task failed: {e}")))
        }
        "find" => {
            let a = args.clone();
            let c = cwd.to_path_buf();
            tokio::task::spawn_blocking(move || search::execute_find(&a, &c))
                .await
                .unwrap_or_else(|e| ToolExecResult::err(format!("find task failed: {e}")))
        }
        "ls" => {
            let a = args.clone();
            let c = cwd.to_path_buf();
            tokio::task::spawn_blocking(move || search::execute_ls(&a, &c))
                .await
                .unwrap_or_else(|e| ToolExecResult::err(format!("ls task failed: {e}")))
        }
        other => ToolExecResult::err(format!("Tool {other} not found")),
    }
}
