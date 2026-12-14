pub const DEFAULT_MAX_LINES: usize = 2000;
pub const DEFAULT_MAX_BYTES: usize = 51_200; // 50 * 1024
pub const GREP_MAX_LINE_LENGTH: usize = 500;

pub fn format_size(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes}B")
    } else if bytes < 1_048_576 {
        format!("{:.1}KB", (bytes as f64) / 1024.0)
    } else {
        format!("{:.1}MB", (bytes as f64) / 1_048_576.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncatedBy {
    None,
    Lines,
    Bytes,
}

#[derive(Debug, Clone)]
pub struct TruncationResult {
    pub content: String,
    pub truncated: bool,
    pub truncated_by: TruncatedBy,
    pub total_lines: usize,
    pub output_lines: usize,
    pub output_bytes: usize,
    pub first_line_exceeds_limit: bool,
    pub last_line_partial: bool,
}

/// Exact `splitLinesForCounting` from `pi 1.8.0`: empty -> 0 lines, trailing `\n` dropped.
pub fn split_lines_for_counting(content: &str) -> Vec<&str> {
    if content.is_empty() {
        return Vec::new();
    }
    content.strip_suffix('\n').unwrap_or(content).split('\n').collect()
}

/// Exact `truncateHead` from `pi 1.8.0`.
pub fn truncate_head(content: &str, max_lines: usize, max_bytes: usize) -> TruncationResult {
    let lines = split_lines_for_counting(content);
    let total_lines = lines.len();

    if total_lines <= max_lines && content.len() <= max_bytes {
        return TruncationResult {
            content: content.to_string(),
            truncated: false,
            truncated_by: TruncatedBy::None,
            total_lines,
            output_lines: total_lines,
            output_bytes: content.len(),
            first_line_exceeds_limit: false,
            last_line_partial: false,
        };
    }

    if !lines.is_empty() && lines[0].len() > max_bytes {
        return TruncationResult {
            content: String::new(),
            truncated: true,
            truncated_by: TruncatedBy::Bytes,
            total_lines,
            output_lines: 0,
            output_bytes: 0,
            first_line_exceeds_limit: true,
            last_line_partial: false,
        };
    }

    let mut out_lines: Vec<&str> = Vec::new();
    let mut output_bytes = 0usize;
    let mut truncated_by = TruncatedBy::Lines;

    for (i, line) in lines.iter().enumerate() {
        if i >= max_lines {
            truncated_by = TruncatedBy::Lines;
            break;
        }
        let add = line.len() + usize::from(i > 0);
        if output_bytes + add > max_bytes {
            truncated_by = TruncatedBy::Bytes;
            break;
        }
        out_lines.push(line);
        output_bytes += add;
    }

    let joined = out_lines.join("\n");
    let output_lines = out_lines.len();
    TruncationResult {
        output_bytes: joined.len(),
        content: joined,
        truncated: true,
        truncated_by,
        total_lines,
        output_lines,
        first_line_exceeds_limit: false,
        last_line_partial: false,
    }
}

fn slice_last_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    &s[s.ceil_char_boundary(s.len() - max_bytes)..]
}

/// Exact `truncateTail` from `pi 1.8.0`.
pub fn truncate_tail(content: &str, max_lines: usize, max_bytes: usize) -> TruncationResult {
    let lines = split_lines_for_counting(content);
    let total_lines = lines.len();

    if total_lines <= max_lines && content.len() <= max_bytes {
        return TruncationResult {
            content: content.to_string(),
            truncated: false,
            truncated_by: TruncatedBy::None,
            total_lines,
            output_lines: total_lines,
            output_bytes: content.len(),
            first_line_exceeds_limit: false,
            last_line_partial: false,
        };
    }

    let mut kept_rev: Vec<&str> = Vec::new();
    let mut output_bytes = 0usize;
    let mut truncated_by = TruncatedBy::Lines;
    let mut last_line_partial = false;

    for &line in lines.iter().rev() {
        if kept_rev.len() >= max_lines {
            truncated_by = TruncatedBy::Lines;
            break;
        }
        let sep = usize::from(!kept_rev.is_empty());
        let add = line.len() + sep;
        if output_bytes + add > max_bytes {
            truncated_by = TruncatedBy::Bytes;
            let all_blank_after = kept_rev.iter().all(|l| l.trim().is_empty());
            let rem = max_bytes.saturating_sub(output_bytes + sep);
            if kept_rev.is_empty() || (!line.trim().is_empty() && all_blank_after && rem > 0) {
                let tail_part = slice_last_utf8_bytes(line, rem);
                if !tail_part.is_empty() {
                    kept_rev.push(tail_part);
                    last_line_partial = true;
                }
            }
            break;
        }
        kept_rev.push(line);
        output_bytes += add;
    }

    kept_rev.reverse();
    let output_lines = kept_rev.len();
    let joined = kept_rev.join("\n");
    TruncationResult {
        output_bytes: joined.len(),
        content: joined,
        truncated: true,
        truncated_by,
        total_lines,
        output_lines,
        first_line_exceeds_limit: false,
        last_line_partial,
    }
}

pub fn truncate_line(line: &str, max_chars: usize) -> (String, bool) {
    if line.chars().count() <= max_chars {
        return (line.to_string(), false);
    }
    let prefix: String = line.chars().take(max_chars).collect();
    (format!("{prefix}... [truncated]"), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_size_and_head_tail_truncation_match_pi() {
        assert_eq!(format_size(512), "512B");
        assert_eq!(format_size(51200), "50.0KB");
        assert_eq!(format_size(2 * 1024 * 1024), "2.0MB");

        let mut s = String::new();
        for i in 0..2000 {
            s.push_str(&format!("l{i}\n"));
        }
        let r = truncate_head(&s, DEFAULT_MAX_LINES, DEFAULT_MAX_BYTES);
        assert!(!r.truncated);
        assert_eq!(r.total_lines, 2000);

        let emojis = "🚀".repeat(50);
        let t = truncate_tail(&emojis, 2000, 10);
        assert!(t.truncated);
        assert!(t.last_line_partial);
        assert!(t.output_bytes <= 10);
        assert!(std::str::from_utf8(t.content.as_bytes()).is_ok());
    }
}
