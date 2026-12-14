use std::collections::BTreeSet;
use std::path::Path;

use globset::{Glob, GlobBuilder, GlobMatcher};
use ignore::WalkBuilder;
use regex::RegexBuilder;
use serde_json::{Value, json};

use crate::tools::ToolExecResult;
use crate::tools::path_utils::resolve_to_cwd;
use crate::tools::truncate::{
    DEFAULT_MAX_BYTES, GREP_MAX_LINE_LENGTH, truncate_head, truncate_line,
};

// ---------------------------------------------------------------------------
// grep
// ---------------------------------------------------------------------------

pub fn grep_tool_definition() -> Value {
    json!({
        "type": "function",
        "name": "grep",
        "description": "Search file contents for a pattern. Returns matching lines with file paths and line numbers. Respects .gitignore. Output is truncated to 100 matches or 50KB (whichever is hit first). Long lines are truncated to 500 chars.",
        "parameters": {
            "type": "object",
            "required": ["pattern"],
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Search pattern (regex or literal string)"
                },
                "path": {
                    "type": "string",
                    "description": "Directory or file to search (default: current directory)"
                },
                "glob": {
                    "type": "string",
                    "description": "Filter files by glob pattern relative to path, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth"
                },
                "ignoreCase": {
                    "type": "boolean",
                    "description": "Case-insensitive search (default: false)"
                },
                "literal": {
                    "type": "boolean",
                    "description": "Treat pattern as literal string instead of regex (default: false)"
                },
                "context": {
                    "type": "number",
                    "description": "Number of lines to show before and after each match (default: 0)"
                },
                "limit": {
                    "type": "number",
                    "description": "Maximum number of matches to return (default: 100)"
                }
            }
        }
    })
}

struct CompiledFileGlob {
    matcher: GlobMatcher,
    has_slash: bool,
    negated: bool,
}

fn compile_file_glob(glob_str: &str) -> Result<CompiledFileGlob, String> {
    let (negated, mut rest) = match glob_str.strip_prefix('!') {
        Some(r) => (true, r),
        None => (false, glob_str),
    };
    while let Some(stripped) = rest.strip_prefix("./") {
        rest = stripped;
    }
    let has_slash = rest.contains('/');
    let glob = Glob::new(rest).map_err(|e| format!("Invalid glob '{glob_str}': {e}"))?;
    Ok(CompiledFileGlob {
        matcher: glob.compile_matcher(),
        has_slash,
        negated,
    })
}

pub fn execute_grep(args: &Value, cwd: &Path) -> ToolExecResult {
    let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
        return ToolExecResult::err(
            "Validation failed for tool \"grep\":\n  - pattern: must be string",
        );
    };
    let search_arg = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let search_path = resolve_to_cwd(search_arg, cwd);
    if !search_path.exists() {
        return ToolExecResult::err(format!("Path not found: {}", search_path.display()));
    }

    let ignore_case = args
        .get("ignoreCase")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let literal = args
        .get("literal")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let context = args
        .get("context")
        .and_then(|v| v.as_f64())
        .map(|n| n.max(0.0).floor() as usize)
        .unwrap_or(0);
    let effective_limit = args
        .get("limit")
        .and_then(|v| v.as_f64())
        .map(|n| (n.floor() as isize).max(1) as usize)
        .unwrap_or(100);

    let file_glob = match args.get("glob").and_then(|v| v.as_str()) {
        Some(g) if !g.is_empty() => match compile_file_glob(g) {
            Ok(m) => Some(m),
            Err(e) => return ToolExecResult::err(e),
        },
        _ => None,
    };

    let pat_src = if literal {
        regex::escape(pattern)
    } else {
        pattern.to_string()
    };
    let re = match RegexBuilder::new(&pat_src)
        .case_insensitive(ignore_case)
        .build()
    {
        Ok(r) => r,
        Err(e) => return ToolExecResult::err(format!("Invalid regex pattern: {e}")),
    };

    let is_single_file = search_path.is_file();
    let files: Vec<std::path::PathBuf> = if is_single_file {
        vec![search_path.clone()]
    } else {
        let mut out = Vec::new();
        let walker = WalkBuilder::new(&search_path)
            .hidden(false)
            .filter_entry(|e| e.file_name() != ".git")
            .build();
        for entry in walker.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if let Some(fg) = &file_glob {
                let rel = p.strip_prefix(&search_path).unwrap_or(p);
                let raw_match = if fg.has_slash {
                    fg.matcher.is_match(rel)
                } else {
                    p.file_name().map(|n| fg.matcher.is_match(n)).unwrap_or(false)
                };
                let keep = if fg.negated { !raw_match } else { raw_match };
                if !keep {
                    continue;
                }
            }
            out.push(p.to_path_buf());
        }
        out.sort();
        out
    };

    let mut out_lines: Vec<String> = Vec::new();
    let mut match_count = 0usize;
    let mut limit_reached = false;
    let mut any_line_truncated = false;

    'outer: for file in files {
        let Ok(bytes) = std::fs::read(&file) else {
            continue;
        };
        // Skip binary files (NUL byte in first 8KB)
        if bytes[..bytes.len().min(8192)].contains(&0) {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let mut match_indices: Vec<usize> = Vec::new();
        for (idx, line) in lines.iter().enumerate() {
            if re.is_match(line) {
                match_indices.push(idx);
            }
        }
        if match_indices.is_empty() {
            continue;
        }

        let display_path = if is_single_file {
            file.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string()
        } else {
            file.strip_prefix(&search_path)
                .unwrap_or(&file)
                .to_string_lossy()
                .replace('\\', "/")
        };

        let mut selected_matches = Vec::new();
        for idx in match_indices {
            if match_count >= effective_limit {
                limit_reached = true;
                break;
            }
            match_count += 1;
            selected_matches.push(idx);
        }

        if selected_matches.is_empty() {
            break 'outer;
        }

        let match_set: BTreeSet<usize> = selected_matches.iter().copied().collect();
        let mut emitted_indices: BTreeSet<usize> = BTreeSet::new();
        for &m in &selected_matches {
            let lo = m.saturating_sub(context);
            let hi = (m + context).min(lines.len().saturating_sub(1));
            for i in lo..=hi {
                emitted_indices.insert(i);
            }
        }

        for i in emitted_indices {
            let line = lines[i].trim_end_matches(['\r', '\n']);
            let (trunc_txt, was_trunc) = truncate_line(line, GREP_MAX_LINE_LENGTH);
            if was_trunc {
                any_line_truncated = true;
            }
            let lnum = i + 1;
            if match_set.contains(&i) {
                out_lines.push(format!("{display_path}:{lnum}: {trunc_txt}"));
            } else {
                out_lines.push(format!("{display_path}-{lnum}- {trunc_txt}"));
            }
        }

        if limit_reached {
            break 'outer;
        }
    }

    if out_lines.is_empty() {
        return ToolExecResult::ok_text("No matches found");
    }

    let raw_out = out_lines.join("\n");
    let trunc = truncate_head(&raw_out, usize::MAX, DEFAULT_MAX_BYTES);
    let mut output = trunc.content;

    let mut notices = Vec::new();
    if limit_reached {
        notices.push(format!(
            "{effective_limit} matches limit reached. Use limit={} for more, or refine pattern",
            effective_limit * 2
        ));
    }
    if trunc.truncated {
        notices.push("50.0KB limit reached".to_string());
    }
    if any_line_truncated {
        notices.push("Some lines truncated to 500 chars. Use read tool to see full lines".to_string());
    }
    if !notices.is_empty() {
        output.push_str(&format!("\n\n[{}]", notices.join(". ")));
    }

    ToolExecResult::ok_text(output)
}

// ---------------------------------------------------------------------------
// find
// ---------------------------------------------------------------------------

pub fn find_tool_definition() -> Value {
    json!({
        "type": "function",
        "name": "find",
        "description": "Search for files by glob pattern. Returns matching file paths relative to the search directory. Respects .gitignore. Output is truncated to 1000 results or 50KB (whichever is hit first).",
        "parameters": {
            "type": "object",
            "required": ["pattern"],
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern relative to the search directory, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth"
                },
                "path": {
                    "type": "string",
                    "description": "Directory to search in (default: current directory)"
                },
                "limit": {
                    "type": "number",
                    "description": "Maximum number of results (default: 1000)"
                }
            }
        }
    })
}

pub fn execute_find(args: &Value, cwd: &Path) -> ToolExecResult {
    let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
        return ToolExecResult::err(
            "Validation failed for tool \"find\":\n  - pattern: must be string",
        );
    };
    let search_arg = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let search_path = resolve_to_cwd(search_arg, cwd);
    if !search_path.exists() {
        return ToolExecResult::err(format!("Path not found: {}", search_path.display()));
    }
    let effective_limit = args
        .get("limit")
        .and_then(|v| v.as_f64())
        .map(|n| (n.floor() as isize).max(1) as usize)
        .unwrap_or(1000);

    let cleaned = pattern.strip_prefix("./").unwrap_or(pattern);
    let has_slash = cleaned.contains('/');
    let case_insensitive = !cleaned.chars().any(|c| c.is_uppercase());
    let matcher = match GlobBuilder::new(cleaned)
        .case_insensitive(case_insensitive)
        .build()
    {
        Ok(g) => g.compile_matcher(),
        Err(e) => return ToolExecResult::err(format!("Invalid glob pattern: {e}")),
    };

    let walker = WalkBuilder::new(&search_path)
        .hidden(false)
        .require_git(false)
        .filter_entry(|e| e.file_name() != ".git")
        .build();

    let mut results: Vec<String> = Vec::new();
    let mut limit_reached = false;

    for entry in walker.flatten() {
        let p = entry.path();
        if p == search_path {
            continue;
        }
        let Ok(rel) = p.strip_prefix(&search_path) else {
            continue;
        };
        let rel_posix = rel.to_string_lossy().replace('\\', "/");
        let matched = if has_slash {
            matcher.is_match(&rel_posix)
        } else {
            p.file_name().map(|n| matcher.is_match(n)).unwrap_or(false)
        };
        if matched {
            if results.len() >= effective_limit {
                limit_reached = true;
                break;
            }
            let mut display = rel_posix;
            if p.is_dir() && !display.ends_with('/') {
                display.push('/');
            }
            results.push(display);
        }
    }

    if results.is_empty() {
        return ToolExecResult::ok_text("No files found matching pattern");
    }

    results.sort();
    let raw = results.join("\n");
    let trunc = truncate_head(&raw, usize::MAX, DEFAULT_MAX_BYTES);
    let mut output = trunc.content;

    let mut notices = Vec::new();
    if limit_reached {
        notices.push(format!(
            "{effective_limit} results limit reached. Use limit={} for more, or refine pattern",
            effective_limit * 2
        ));
    }
    if trunc.truncated {
        notices.push("50.0KB limit reached".to_string());
    }
    if !notices.is_empty() {
        output.push_str(&format!("\n\n[{}]", notices.join(". ")));
    }
    ToolExecResult::ok_text(output)
}

// ---------------------------------------------------------------------------
// ls
// ---------------------------------------------------------------------------

pub fn ls_tool_definition() -> Value {
    json!({
        "type": "function",
        "name": "ls",
        "description": "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. Includes dotfiles. Output is truncated to 500 entries or 50KB (whichever is hit first).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory to list (default: current directory)"
                },
                "limit": {
                    "type": "number",
                    "description": "Maximum number of entries to return (default: 500)"
                }
            }
        }
    })
}

pub fn execute_ls(args: &Value, cwd: &Path) -> ToolExecResult {
    let dir_arg = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let dir_path = resolve_to_cwd(dir_arg, cwd);
    if !dir_path.exists() {
        return ToolExecResult::err(format!("Path not found: {}", dir_path.display()));
    }
    if !dir_path.is_dir() {
        return ToolExecResult::err(format!("Not a directory: {}", dir_path.display()));
    }
    let effective_limit = args
        .get("limit")
        .and_then(|v| v.as_f64())
        .map(|n| (n.floor() as isize).max(1) as usize)
        .unwrap_or(500);

    let read_dir = match std::fs::read_dir(&dir_path) {
        Ok(rd) => rd,
        Err(e) => return ToolExecResult::err(format!("Cannot read directory: {e}")),
    };

    let mut names: Vec<String> = Vec::new();
    for entry in read_dir.flatten() {
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    names.sort_by(|a, b| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });

    if names.is_empty() {
        return ToolExecResult::ok_text("(empty directory)");
    }

    let mut results = Vec::new();
    let mut limit_reached = false;
    for name in names {
        let full = dir_path.join(&name);
        let Ok(meta) = std::fs::metadata(&full) else {
            continue;
        };
        if results.len() >= effective_limit {
            limit_reached = true;
            break;
        }
        if meta.is_dir() {
            results.push(format!("{name}/"));
        } else {
            results.push(name);
        }
    }

    if results.is_empty() {
        return ToolExecResult::ok_text("(empty directory)");
    }

    let raw = results.join("\n");
    let trunc = truncate_head(&raw, usize::MAX, DEFAULT_MAX_BYTES);
    let mut output = trunc.content;

    let mut notices = Vec::new();
    if limit_reached {
        notices.push(format!(
            "{effective_limit} entries limit reached. Use limit={} for more",
            effective_limit * 2
        ));
    }
    if trunc.truncated {
        notices.push("50.0KB limit reached".to_string());
    }
    if !notices.is_empty() {
        output.push_str(&format!("\n\n[{}]", notices.join(". ")));
    }
    ToolExecResult::ok_text(output)
}
