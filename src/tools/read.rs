use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use serde_json::{Value, json};

use crate::tools::path_utils::resolve_to_cwd;
use crate::tools::truncate::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, TruncatedBy, format_size, truncate_head,
};
use crate::tools::{ToolContentBlock, ToolExecResult};
use crate::util::base64_encode;

pub const MAX_DIRECT_READ_BYTES: u64 = 8 * 1024 * 1024;
pub const MAX_IMAGE_READ_BYTES: u64 = 32 * 1024 * 1024;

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

fn read_large_text_streaming(
    file: File,
    orig_path: &str,
    file_bytes: u64,
    offset: Option<isize>,
    limit: Option<isize>,
) -> ToolExecResult {
    let start_line: usize = match offset {
        Some(off) if off > 0 => (off - 1) as usize,
        _ => 0,
    };
    let start_line_display = start_line + 1;
    let user_limit = match limit {
        Some(lim) if lim > 0 => Some(lim as usize),
        Some(_) => Some(0),
        None => None,
    };
    let max_lines = user_limit.unwrap_or(DEFAULT_MAX_LINES).min(DEFAULT_MAX_LINES);
    let mut reader = BufReader::new(file);
    let mut skipped = 0usize;
    let mut eof = false;

    // Skip lines before `start_line` without retaining them in RAM.
    while skipped < start_line {
        let mut saw_nl = false;
        let mut saw_any = false;
        loop {
            let Ok(buf) = reader.fill_buf() else {
                return ToolExecResult::err(format!("Failed to read {orig_path}"));
            };
            if buf.is_empty() {
                eof = true;
                break;
            }
            saw_any = true;
            if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                reader.consume(pos + 1);
                saw_nl = true;
                break;
            }
            let len = buf.len();
            reader.consume(len);
        }
        if saw_nl || saw_any {
            skipped += 1;
        }
        if eof {
            break;
        }
    }

    if eof || (start_line > 0 && reader.fill_buf().is_ok_and(|b| b.is_empty())) {
        return ToolExecResult::err(format!(
            "Offset {} is beyond end of file ({skipped} lines total)",
            offset.unwrap_or(1)
        ));
    }

    if max_lines == 0 {
        return ToolExecResult::ok_text(format!(
            "\n\n[Large file ({}). Use offset={start_line_display} with limit>0 to continue.]",
            format_size(file_bytes as usize)
        ));
    }

    let mut out_lines: Vec<String> = Vec::new();
    let mut output_bytes = 0usize;
    let mut truncated_by = TruncatedBy::None;
    let mut first_line_exceeds_limit = false;
    let mut first_line_len = 0usize;
    let mut has_more = false;

    loop {
        if out_lines.len() >= max_lines {
            let Ok(peek) = reader.fill_buf() else {
                break;
            };
            if !peek.is_empty() {
                has_more = true;
                if user_limit.is_none() || max_lines >= DEFAULT_MAX_LINES {
                    truncated_by = TruncatedBy::Lines;
                }
            }
            break;
        }

        // Read one line bounded to DEFAULT_MAX_BYTES + 1 so giant single lines never OOM.
        let mut line_buf: Vec<u8> = Vec::new();
        let mut total_line_bytes = 0usize;
        let mut hit_eof = false;
        loop {
            let Ok(buf) = reader.fill_buf() else {
                return ToolExecResult::err(format!("Failed to read {orig_path}"));
            };
            if buf.is_empty() {
                hit_eof = true;
                break;
            }
            if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                total_line_bytes += pos;
                let keep = (DEFAULT_MAX_BYTES + 1).saturating_sub(line_buf.len());
                line_buf.extend_from_slice(&buf[..pos.min(keep)]);
                reader.consume(pos + 1);
                break;
            }
            let len = buf.len();
            total_line_bytes += len;
            let keep = (DEFAULT_MAX_BYTES + 1).saturating_sub(line_buf.len());
            line_buf.extend_from_slice(&buf[..len.min(keep)]);
            reader.consume(len);
            if total_line_bytes > DEFAULT_MAX_BYTES {
                // Stop scanning this gigantic single line immediately.
                has_more = true;
                break;
            }
        }

        if hit_eof && total_line_bytes == 0 {
            break;
        }

        if out_lines.is_empty() && total_line_bytes > DEFAULT_MAX_BYTES {
            first_line_exceeds_limit = true;
            first_line_len = total_line_bytes;
            break;
        }

        let sep = usize::from(!out_lines.is_empty());
        if output_bytes + sep + total_line_bytes > DEFAULT_MAX_BYTES {
            has_more = true;
            truncated_by = TruncatedBy::Bytes;
            break;
        }

        output_bytes += sep + line_buf.len();
        out_lines.push(String::from_utf8_lossy(&line_buf).into_owned());
        if hit_eof {
            break;
        }
    }

    if first_line_exceeds_limit {
        return ToolExecResult::ok_text(format!(
            "[Line {start_line_display} is >{}, exceeds 50.0KB limit. Use bash: sed -n '{start_line_display}p' {orig_path} | head -c 51200]",
            format_size(first_line_len)
        ));
    }

    let content = out_lines.join("\n");
    if has_more {
        let end_line_display = start_line_display + out_lines.len().saturating_sub(1);
        let next_offset = end_line_display + 1;
        let size_lbl = format_size(file_bytes as usize);
        let suffix = match truncated_by {
            TruncatedBy::Bytes => format!(
                "[Showing lines {start_line_display}-{end_line_display} of large file ({size_lbl}, 50.0KB limit). Use offset={next_offset} to continue.]"
            ),
            _ => format!(
                "[Showing lines {start_line_display}-{end_line_display} of large file ({size_lbl}). Use offset={next_offset} to continue.]"
            ),
        };
        return ToolExecResult::ok_text(format!("{content}\n\n{suffix}"));
    }

    ToolExecResult::ok_text(content)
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
    let meta = match std::fs::metadata(&resolved) {
        Ok(m) => m,
        Err(e) => {
            return ToolExecResult::err(format!("{e}: {}", resolved.display()));
        }
    };
    let file_len = meta.len();

    if file_len > MAX_DIRECT_READ_BYTES {
        let mut f = match File::open(&resolved) {
            Ok(f) => f,
            Err(e) => return ToolExecResult::err(format!("{e}: {}", resolved.display())),
        };
        let mut head = [0u8; 4100];
        let mut n = 0usize;
        while n < head.len() {
            match f.read(&mut head[n..]) {
                Ok(0) => break,
                Ok(k) => n += k,
                Err(e) => return ToolExecResult::err(format!("{e}: {}", resolved.display())),
            }
        }
        if let Some(mime) = detect_image_mime(&head[..n]) {
            if file_len > MAX_IMAGE_READ_BYTES {
                return ToolExecResult::err(format!(
                    "Image file {} ({}) exceeds 32.0MB read limit",
                    resolved.display(),
                    format_size(file_len as usize)
                ));
            }
            let raw = match std::fs::read(&resolved) {
                Ok(b) => b,
                Err(e) => return ToolExecResult::err(format!("{e}: {}", resolved.display())),
            };
            let b64 = base64_encode(&raw);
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
        let f_stream = match File::open(&resolved) {
            Ok(f) => f,
            Err(e) => return ToolExecResult::err(format!("{e}: {}", resolved.display())),
        };
        return read_large_text_streaming(f_stream, orig_path, file_len, offset, limit);
    }

    let raw = match std::fs::read(&resolved) {
        Ok(b) => b,
        Err(e) => {
            return ToolExecResult::err(format!("{e}: {}", resolved.display()));
        }
    };

    if let Some(mime) = detect_image_mime(&raw) {
        let b64 = base64_encode(&raw);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_text_streaming_handles_offset_limit_and_oversized_single_line() {
        let dir = crate::util::TestTempDir::new().unwrap();
        let multi = dir.path().join("multi.txt");
        std::fs::write(&multi, "l1\nl2\nl3\nl4\nl5\n").unwrap();
        let sz = std::fs::metadata(&multi).unwrap().len();

        let res = read_large_text_streaming(
            File::open(&multi).unwrap(),
            "multi.txt",
            sz,
            Some(2),
            Some(2),
        );
        assert!(!res.is_error);
        let txt = res.as_text();
        assert!(txt.starts_with("l2\nl3"), "got: {txt}");
        assert!(txt.contains("Use offset=4 to continue."), "got: {txt}");

        let last = read_large_text_streaming(
            File::open(&multi).unwrap(),
            "multi.txt",
            sz,
            Some(5),
            Some(2),
        );
        assert!(!last.is_error && last.as_text() == "l5");

        let exact_eof = read_large_text_streaming(
            File::open(&multi).unwrap(),
            "multi.txt",
            sz,
            Some(6),
            Some(2),
        );
        assert!(exact_eof.is_error, "exact EOF offset=6 should error, got: {}", exact_eof.as_text());
        assert!(exact_eof.as_text().contains("5 lines total"), "got: {}", exact_eof.as_text());

        let oob = read_large_text_streaming(
            File::open(&multi).unwrap(),
            "multi.txt",
            sz,
            Some(99),
            Some(2),
        );
        assert!(oob.is_error);

        // Single line exceeding DEFAULT_MAX_BYTES stops bounded without OOM.
        let giant = dir.path().join("giant.txt");
        std::fs::write(&giant, "x".repeat(DEFAULT_MAX_BYTES + 128)).unwrap();
        let gsz = std::fs::metadata(&giant).unwrap().len();
        let gres = read_large_text_streaming(File::open(&giant).unwrap(), "giant.txt", gsz, None, None);
        assert!(!gres.is_error);
        assert!(gres.as_text().contains("exceeds 50.0KB limit"), "got: {}", gres.as_text());
    }
}
