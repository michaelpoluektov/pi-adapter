use std::path::Path;

use base64::Engine as _;
use serde_json::{Value, json};

use crate::tools::path_utils::resolve_to_cwd;
use crate::tools::truncate::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, TruncatedBy, format_size, truncate_head,
};
use crate::tools::{ToolContentBlock, ToolExecResult};

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "name": "read",
        "description": "Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). Images are sent as attachments. For text files, output is truncated to 2000 lines or 50KB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.",
        "parameters": {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to read (relative or absolute)"
                },
                "offset": {
                    "type": "number",
                    "description": "Line number to start reading from (1-indexed)"
                },
                "limit": {
                    "type": "number",
                    "description": "Maximum number of lines to read"
                }
            }
        }
    })
}

fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF && bytes[3] != 0xF7 {
        return Some("image/jpeg");
    }
    if bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let head = &bytes[..bytes.len().min(4100)];
        if !head.windows(4).any(|w| w == b"acTL") {
            return Some("image/png");
        }
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if bytes.len() >= 26 && &bytes[..2] == b"BM" {
        let dib = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
        if matches!(dib, 12 | 40 | 52 | 56 | 108 | 124) {
            return Some("image/bmp");
        }
    }
    None
}

pub fn execute(args: &Value, cwd: &Path) -> ToolExecResult {
    let Some(orig_path) = args.get("path").and_then(|v| v.as_str()) else {
        return ToolExecResult::err("Validation failed for tool \"read\":\n  - path: must be string");
    };
    let offset = args
        .get("offset")
        .and_then(|v| v.as_f64())
        .map(|n| n.floor() as isize);
    let limit = args
        .get("limit")
        .and_then(|v| v.as_f64())
        .map(|n| n.floor() as isize);

    let resolved = resolve_to_cwd(orig_path, cwd);
    let raw = match std::fs::read(&resolved) {
        Ok(b) => b,
        Err(e) => {
            return ToolExecResult::err(format!("{e}: {}", resolved.display()));
        }
    };

    if let Some(mime) = detect_image_mime(&raw) {
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw);
        return ToolExecResult {
            blocks: vec![
                ToolContentBlock::Text(format!("Read image file [{mime}]")),
                ToolContentBlock::Image {
                    data_base64: b64,
                    mime_type: mime.to_string(),
                },
            ],
            is_error: false,
        };
    }

    let text = String::from_utf8_lossy(&raw);
    let all_lines: Vec<&str> = text.split('\n').collect();
    let total_file_lines = all_lines.len();

    let start_line: usize = match offset {
        Some(off) if off > 0 => (off - 1) as usize,
        _ => 0,
    };
    let start_line_display = start_line + 1;

    if start_line >= total_file_lines {
        return ToolExecResult::err(format!(
            "Offset {} is beyond end of file ({total_file_lines} lines total)",
            offset.unwrap_or(1)
        ));
    }

    let (selected_slice, user_limited_lines) = match limit {
        Some(lim) if lim > 0 => {
            let end = (start_line + lim as usize).min(total_file_lines);
            let slice = &all_lines[start_line..end];
            (slice, Some(slice.len()))
        }
        Some(lim) if lim <= 0 => (&all_lines[start_line..start_line], Some(0)),
        _ => (&all_lines[start_line..], None),
    };

    let selected_content = selected_slice.join("\n");
    let trunc = truncate_head(&selected_content, DEFAULT_MAX_LINES, DEFAULT_MAX_BYTES);

    let output = if trunc.first_line_exceeds_limit {
        let first_line_bytes = selected_slice.first().map(|s| s.len()).unwrap_or(0);
        format!(
            "[Line {start_line_display} is {}, exceeds 50.0KB limit. Use bash: sed -n '{start_line_display}p' {orig_path} | head -c 51200]",
            format_size(first_line_bytes)
        )
    } else if trunc.truncated {
        let end_line_display = start_line_display + trunc.output_lines.saturating_sub(1);
        let next_offset = end_line_display + 1;
        match trunc.truncated_by {
            TruncatedBy::Bytes => format!(
                "{}\n\n[Showing lines {start_line_display}-{end_line_display} of {total_file_lines} (50.0KB limit). Use offset={next_offset} to continue.]",
                trunc.content
            ),
            _ => format!(
                "{}\n\n[Showing lines {start_line_display}-{end_line_display} of {total_file_lines}. Use offset={next_offset} to continue.]",
                trunc.content
            ),
        }
    } else if let Some(ul) = user_limited_lines {
        let shown_end = start_line + ul;
        if total_file_lines > shown_end {
            let remaining = total_file_lines - shown_end;
            let next_offset = shown_end + 1;
            format!(
                "{}\n\n[{remaining} more lines in file. Use offset={next_offset} to continue.]",
                trunc.content
            )
        } else {
            trunc.content
        }
    } else {
        trunc.content
    };

    ToolExecResult::ok_text(output)
}
