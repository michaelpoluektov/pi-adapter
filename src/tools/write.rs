use std::path::Path;

use serde_json::{Value, json};

use crate::tools::ToolExecResult;
use crate::tools::path_utils::resolve_to_cwd;

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "name": "write",
        "description": "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
        "parameters": {
            "type": "object",
            "required": ["path", "content"],
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to write (relative or absolute)"
                },
                "content": {
                    "type": "string",
                    "description": "Content to write to the file"
                }
            }
        }
    })
}

pub fn execute(args: &Value, cwd: &Path) -> ToolExecResult {
    let Some(orig_path) = args.get("path").and_then(|v| v.as_str()) else {
        return ToolExecResult::err("Validation failed for tool \"write\":\n  - path: must be string");
    };
    let Some(content) = args.get("content").and_then(|v| v.as_str()) else {
        return ToolExecResult::err("Validation failed for tool \"write\":\n  - content: must be string");
    };

    let resolved = resolve_to_cwd(orig_path, cwd);
    if let Some(parent) = resolved.parent()
        && !parent.as_os_str().is_empty()
            && let Err(e) = std::fs::create_dir_all(parent) {
                return ToolExecResult::err(format!(
                    "Failed to create parent directory {}: {e}",
                    parent.display()
                ));
            }

    if let Err(e) = std::fs::write(&resolved, content.as_bytes()) {
        return ToolExecResult::err(format!("Failed to write {}: {e}", resolved.display()));
    }

    ToolExecResult::ok_text(format!("Successfully wrote to {orig_path}"))
}
