use std::borrow::Cow;
use std::path::Path;

use serde_json::{Map, Value, json};
use unicode_normalization::UnicodeNormalization;

use crate::tools::ToolExecResult;
use crate::tools::path_utils::resolve_to_cwd;

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "name": "edit",
        "description": "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes.",
        "parameters": {
            "type": "object",
            "required": ["path", "edits"],
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to edit (relative or absolute)"
                },
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["oldText", "newText"],
                        "properties": {
                            "oldText": {
                                "type": "string",
                                "description": "Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call."
                            },
                            "newText": {
                                "type": "string",
                                "description": "Replacement text for this targeted edit."
                            }
                        }
                    },
                    "description": "One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead."
                }
            }
        }
    })
}

/// Exact `prepareEditArguments` from `pi 1.8.0`:
/// 1. Stringified JSON `edits` -> parse into array (or wrap single object).
/// 2. Single `{oldText, newText}` object in `edits` -> wrap in array.
/// 3. Legacy top-level `oldText` + `newText` -> append to `edits`.
pub fn prepare_edit_arguments(args: &Value) -> Value {
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    let mut out: Map<String, Value> = obj.clone();

    if let Some(edits_val) = out.get("edits").cloned() {
        match edits_val {
            Value::String(s) => {
                if let Ok(parsed) = serde_json::from_str::<Value>(&s) {
                    if parsed.is_array() {
                        out.insert("edits".to_string(), parsed);
                    } else if is_edit_pair(&parsed) {
                        out.insert("edits".to_string(), Value::Array(vec![parsed]));
                    }
                }
            }
            Value::Object(_) if is_edit_pair(&edits_val) => {
                out.insert("edits".to_string(), Value::Array(vec![edits_val]));
            }
            _ => {}
        }
    }

    let legacy_old = out
        .get("oldText")
        .or_else(|| out.get("old_string"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let legacy_new = out
        .get("newText")
        .or_else(|| out.get("new_string"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    if let (Some(old_t), Some(new_t)) = (legacy_old, legacy_new) {
        let mut arr = match out.get("edits") {
            Some(Value::Array(a)) => a.clone(),
            _ => Vec::new(),
        };
        arr.push(json!({ "oldText": old_t, "newText": new_t }));
        out.insert("edits".to_string(), Value::Array(arr));
        out.remove("oldText");
        out.remove("newText");
        out.remove("old_string");
        out.remove("new_string");
    }

    Value::Object(out)
}

fn is_edit_pair(v: &Value) -> bool {
    v.get("oldText").and_then(|x| x.as_str()).is_some()
        && v.get("newText").and_then(|x| x.as_str()).is_some()
}

fn normalize_lf(s: &str) -> String {
    s.replace("\r\n", "\n").replace('\r', "\n")
}

/// Exact `normalizeForFuzzyMatch` from `pi 1.8.0` (`edit-diff.js:75-94`):
/// NFKC -> trim trailing whitespace per line -> smart quotes -> unicode dashes -> special spaces.
fn normalize_for_fuzzy(s: &str) -> String {
    let nfkc: String = s.nfkc().collect();
    nfkc.split('\n')
        .map(|line| {
            let trimmed = line.trim_end();
            let mut out = String::with_capacity(trimmed.len());
            for ch in trimmed.chars() {
                match ch {
                    '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => out.push('\''),
                    '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => out.push('"'),
                    '\u{2010}'..='\u{2015}' | '\u{2212}' => out.push('-'),
                    '\u{00A0}' | '\u{2002}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => {
                        out.push(' ')
                    }
                    c => out.push(c),
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn count_occurrences(haystack: &str, needle: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let mut count = 0;
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        count += 1;
        start += pos + needle.len();
    }
    count
}

#[derive(Debug, Clone)]
struct Replacement {
    edit_index: usize,
    match_index: usize,
    match_length: usize,
    new_text: String,
}

#[derive(Debug, Clone, Copy)]
struct LineSpan {
    start: usize,
    end: usize,
}

/// Exact `getLineSpans` (`edit-diff.js:95-105`): each line span includes its terminating `\n`
/// (matching `/[^\n]*\n|[^\n]+/g`).
fn get_line_spans(content: &str) -> Vec<LineSpan> {
    let bytes = content.as_bytes();
    let mut spans = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            spans.push(LineSpan {
                start,
                end: i + 1,
            });
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        spans.push(LineSpan {
            start,
            end: bytes.len(),
        });
    }
    spans
}

fn get_replacement_line_range(
    lines: &[LineSpan],
    rep: &Replacement,
) -> Result<(usize, usize), String> {
    let rep_start = rep.match_index;
    let rep_end = rep.match_index + rep.match_length;
    let mut start_line = None;
    for (i, line) in lines.iter().enumerate() {
        if rep_start >= line.start && rep_start < line.end {
            start_line = Some(i);
            break;
        }
    }
    let Some(start_line) = start_line else {
        return Err("Replacement range is outside the base content.".to_string());
    };
    let mut end_line = start_line;
    while end_line < lines.len() && lines[end_line].end < rep_end {
        end_line += 1;
    }
    if end_line >= lines.len() {
        return Err("Replacement range is outside the base content.".to_string());
    }
    Ok((start_line, end_line + 1))
}

fn apply_replacements(content: &str, replacements: &[Replacement], base_offset: usize) -> String {
    let mut result = content.to_string();
    for rep in replacements.iter().rev() {
        let start = rep.match_index - base_offset;
        let end = start + rep.match_length;
        result.replace_range(start..end, &rep.new_text);
    }
    result
}

/// Exact `widenReplacementsToLines` (`edit-diff.js:149-177`):
/// Groups edits that touch overlapping line spans (including two disjoint fuzzy edits on the same
/// line!) and rewrites only those touched lines from `base_content`, preserving untouched lines.
fn widen_replacements_to_lines(
    original_lf: &str,
    base_fuzzy: &str,
    sorted_replacements: &[Replacement],
) -> Result<Vec<Replacement>, String> {
    let orig_lines = get_line_spans(original_lf);
    let base_lines = get_line_spans(base_fuzzy);
    if orig_lines.len() != base_lines.len() {
        return Err(
            "Cannot preserve unchanged lines because the base content has a different line count."
                .to_string(),
        );
    }

    struct Group {
        start_line: usize,
        end_line: usize,
        reps: Vec<Replacement>,
    }

    let mut groups: Vec<Group> = Vec::new();
    for rep in sorted_replacements {
        let (sl, el) = get_replacement_line_range(&base_lines, rep)?;
        if let Some(cur) = groups.last_mut()
            && sl < cur.end_line {
                cur.end_line = cur.end_line.max(el);
                cur.reps.push(rep.clone());
                continue;
            }
        groups.push(Group {
            start_line: sl,
            end_line: el,
            reps: vec![rep.clone()],
        });
    }

    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let g_base_start = base_lines[g.start_line].start;
        let g_base_end = base_lines[g.end_line - 1].end;
        let orig_start = orig_lines[g.start_line].start;
        let orig_end = orig_lines[g.end_line - 1].end;
        let slice = &base_fuzzy[g_base_start..g_base_end];
        let new_text = apply_replacements(slice, &g.reps, g_base_start);
        out.push(Replacement {
            edit_index: g.reps[0].edit_index,
            match_index: orig_start,
            match_length: orig_end - orig_start,
            new_text,
        });
    }
    Ok(out)
}

fn get_line_ending_at(content: &str, offset: usize) -> &'static str {
    let lf_pos = content[offset..]
        .find('\n')
        .map(|rel| offset + rel)
        .or_else(|| content[..offset].rfind('\n'));
    let Some(lf) = lf_pos else {
        return if content.contains('\r') { "\r" } else { "\n" };
    };
    if lf > 0 && content.as_bytes()[lf - 1] == b'\r' {
        "\r\n"
    } else {
        "\n"
    }
}

/// Exact `applyReplacementsToOriginal` (`edit-diff.js:18-54`):
/// Maps LF-space byte offsets back to original CRLF/CR/LF bytes seamlessly.
fn apply_replacements_to_original(original: &str, replacements: &[Replacement]) -> String {
    let mut crlf_before = 0usize;
    let mut next_crlf = original.find("\r\n");
    let mut to_original = |lf_offset: usize| -> usize {
        while let Some(pos) = next_crlf {
            if pos - crlf_before < lf_offset {
                crlf_before += 1;
                next_crlf = original[pos + 2..].find("\r\n").map(|r| pos + 2 + r);
            } else {
                break;
            }
        }
        lf_offset + crlf_before
    };

    let mut out = String::with_capacity(original.len() + 64);
    let mut ends_with_cr = false;
    let mut push = |part: &str| {
        if part.is_empty() {
            return;
        }
        if ends_with_cr && part.starts_with('\n') {
            out.push('\n');
        }
        out.push_str(part);
        ends_with_cr = part.ends_with('\r');
    };

    let mut position = 0usize;
    for rep in replacements {
        let start = to_original(rep.match_index);
        push(&original[position..start]);
        let ending = get_line_ending_at(original, start);
        if ending == "\n" {
            push(&rep.new_text);
        } else {
            let converted = rep.new_text.replace('\n', ending);
            push(&converted);
        }
        position = to_original(rep.match_index + rep.match_length);
    }
    push(&original[position..]);
    out
}

pub fn execute(raw_args: &Value, cwd: &Path) -> ToolExecResult {
    let args = prepare_edit_arguments(raw_args);
    let Some(orig_path) = args.get("path").and_then(|v| v.as_str()) else {
        return ToolExecResult::err("Validation failed for tool \"edit\":\n  - path: must be string");
    };
    let Some(edits_arr) = args.get("edits").and_then(|v| v.as_array()) else {
        return ToolExecResult::err("Validation failed for tool \"edit\":\n  - edits: must be array");
    };
    if edits_arr.is_empty() {
        return ToolExecResult::err(
            "Edit tool input is invalid. edits must contain at least one replacement.",
        );
    }

    let mut normalized_edits: Vec<(String, String)> = Vec::with_capacity(edits_arr.len());
    for (i, item) in edits_arr.iter().enumerate() {
        let Some(old_t) = item.get("oldText").and_then(|v| v.as_str()) else {
            return ToolExecResult::err(format!(
                "Validation failed for tool \"edit\":\n  - edits.{i}.oldText: must be string"
            ));
        };
        let Some(new_t) = item.get("newText").and_then(|v| v.as_str()) else {
            return ToolExecResult::err(format!(
                "Validation failed for tool \"edit\":\n  - edits.{i}.newText: must be string"
            ));
        };
        normalized_edits.push((normalize_lf(old_t), normalize_lf(new_t)));
    }
    let total_edits = normalized_edits.len();

    let resolved = resolve_to_cwd(orig_path, cwd);
    let raw_content = match std::fs::read_to_string(&resolved) {
        Ok(s) => s,
        Err(e) => {
            return ToolExecResult::err(format!("Could not edit file: {orig_path}. {e}."));
        }
    };

    let (has_bom, body) = match raw_content.strip_prefix('\u{FEFF}') {
        Some(rest) => (true, rest),
        None => (false, raw_content.as_str()),
    };

    let lf_content = normalize_lf(body);

    for (i, (old_lf, _)) in normalized_edits.iter().enumerate() {
        if old_lf.is_empty() {
            let msg = if total_edits == 1 {
                format!("oldText must not be empty in {orig_path}.")
            } else {
                format!("edits[{i}].oldText must not be empty in {orig_path}.")
            };
            return ToolExecResult::err(msg);
        }
    }

    // Check if any edit requires fuzzy matching.
    let used_fuzzy = normalized_edits
        .iter()
        .any(|(old_lf, _)| !lf_content.contains(old_lf.as_str()));

    let replacement_base = if used_fuzzy {
        normalize_for_fuzzy(&lf_content)
    } else {
        lf_content.clone()
    };
    let fuzzy_base: Cow<'_, str> = if used_fuzzy {
        Cow::Borrowed(replacement_base.as_str())
    } else {
        Cow::Owned(normalize_for_fuzzy(&replacement_base))
    };

    let mut matched: Vec<Replacement> = Vec::with_capacity(total_edits);
    for (i, (old_lf, new_lf)) in normalized_edits.iter().enumerate() {
        let mut fuzzy_old_cache: Option<String> = None;
        let (found_pos, match_len) = if let Some(pos) = replacement_base.find(old_lf.as_str()) {
            (pos, old_lf.len())
        } else {
            let fuzzy_old = normalize_for_fuzzy(old_lf);
            if !fuzzy_old.is_empty()
                && let Some(pos) = replacement_base.find(fuzzy_old.as_str())
            {
                let len = fuzzy_old.len();
                fuzzy_old_cache = Some(fuzzy_old);
                (pos, len)
            } else {
                let msg = if total_edits == 1 {
                    format!(
                        "Could not find the exact text in {orig_path}. The old text must match exactly including all whitespace and newlines."
                    )
                } else {
                    format!(
                        "Could not find edits[{i}] in {orig_path}. The oldText must match exactly including all whitespace and newlines."
                    )
                };
                return ToolExecResult::err(msg);
            }
        };

        let fuzzy_old = fuzzy_old_cache.unwrap_or_else(|| normalize_for_fuzzy(old_lf));
        let occurrences = count_occurrences(&fuzzy_base, &fuzzy_old);
        if occurrences > 1 {
            let msg = if total_edits == 1 {
                format!(
                    "Found {occurrences} occurrences of the text in {orig_path}. The text must be unique. Please provide more context to make it unique."
                )
            } else {
                format!(
                    "Found {occurrences} occurrences of edits[{i}] in {orig_path}. Each oldText must be unique. Please provide more context to make it unique."
                )
            };
            return ToolExecResult::err(msg);
        }

        matched.push(Replacement {
            edit_index: i,
            match_index: found_pos,
            match_length: match_len,
            new_text: new_lf.clone(),
        });
    }

    // Sort and check overlap in matched space BEFORE widening to lines (allows disjoint same-line fuzzy edits).
    matched.sort_by_key(|m| m.match_index);
    for w in matched.windows(2) {
        let prev = &w[0];
        let curr = &w[1];
        if prev.match_index + prev.match_length > curr.match_index {
            return ToolExecResult::err(format!(
                "edits[{}] and edits[{}] overlap in {orig_path}. Merge them into one edit or target disjoint regions.",
                prev.edit_index, curr.edit_index
            ));
        }
    }

    let replacements = if used_fuzzy {
        match widen_replacements_to_lines(&lf_content, &replacement_base, &matched) {
            Ok(r) => r,
            Err(e) => return ToolExecResult::err(e),
        }
    } else {
        matched
    };

    let new_lf_content = apply_replacements(&lf_content, &replacements, 0);
    if new_lf_content == lf_content {
        let msg = if total_edits == 1 {
            format!(
                "No changes made to {orig_path}. The replacement produced identical content. This might indicate an issue with special characters or the text not existing as expected."
            )
        } else {
            format!("No changes made to {orig_path}. The replacements produced identical content.")
        };
        return ToolExecResult::err(msg);
    }

    let final_body = apply_replacements_to_original(body, &replacements);
    let mut out_bytes = Vec::with_capacity(final_body.len() + 3);
    if has_bom {
        out_bytes.extend_from_slice("\u{FEFF}".as_bytes());
    }
    out_bytes.extend_from_slice(final_body.as_bytes());

    if let Err(e) = std::fs::write(&resolved, &out_bytes) {
        return ToolExecResult::err(format!("Could not edit file: {orig_path}. {e}."));
    }

    ToolExecResult::ok_text(format!(
        "Successfully replaced {total_edits} block(s) in {orig_path}."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::TestTempDir as TempDir;

    #[test]
    fn edit_multi_block_and_legacy_and_errors() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("sample.txt");
        std::fs::write(&file, "alpha\r\nbeta\r\ngamma\r\ndelta\r\n").unwrap();

        let res = execute(
            &json!({
                "path": "sample.txt",
                "edits": [
                    { "oldText": "alpha", "newText": "ALPHA" },
                    { "oldText": "delta", "newText": "DELTA" }
                ]
            }),
            dir.path(),
        );
        assert!(!res.is_error, "{}", res.as_text());
        assert_eq!(
            res.as_text(),
            "Successfully replaced 2 block(s) in sample.txt."
        );
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "ALPHA\r\nbeta\r\ngamma\r\nDELTA\r\n"
        );

        let res2 = execute(
            &json!({
                "path": "sample.txt",
                "oldText": "beta",
                "newText": "BETA"
            }),
            dir.path(),
        );
        assert!(!res2.is_error);
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "ALPHA\r\nBETA\r\ngamma\r\nDELTA\r\n"
        );

        let res3 = execute(
            &json!({
                "path": "sample.txt",
                "edits": [{ "oldText": "nope", "newText": "x" }]
            }),
            dir.path(),
        );
        assert!(res3.is_error);
        assert_eq!(
            res3.as_text(),
            "Could not find the exact text in sample.txt. The old text must match exactly including all whitespace and newlines."
        );
    }

    #[test]
    fn edit_fuzzy_trailing_newline_same_line_multi_and_nfkc() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("fuzzy.txt");
        // Line 1 has trailing spaces + smart quotes + NFKC ligature `ﬁ`; Line 2 untouched with trailing space
        std::fs::write(&file, "\u{201C}foo\u{201D} and \u{FB01}le   \nuntouched   \n").unwrap();

        // Two disjoint edits on the same fuzzy line, second ending with `\n`!
        let res = execute(
            &json!({
                "path": "fuzzy.txt",
                "edits": [
                    { "oldText": "\"foo\"", "newText": "\"BAR\"" },
                    { "oldText": "file\n", "newText": "FILE\n" }
                ]
            }),
            dir.path(),
        );
        assert!(!res.is_error, "{}", res.as_text());
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "\"BAR\" and FILE\nuntouched   \n"
        );

        // Whitespace-only oldText not literally present must NOT match "" at byte 0
        let res_ws = execute(
            &json!({
                "path": "fuzzy.txt",
                "edits": [{ "oldText": "      ", "newText": "OOPS" }]
            }),
            dir.path(),
        );
        assert!(res_ws.is_error);
        assert!(res_ws.as_text().starts_with("Could not find the exact text"));
    }
}
