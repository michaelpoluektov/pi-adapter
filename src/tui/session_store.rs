use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::tui::session::{SessionEntry, hydrate_session_entries};
use crate::util::rand_hex;

pub const SESSION_FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedSession {
    pub version: u32,
    pub session_id: String,
    pub cwd: String,
    pub model_id: String,
    pub thinking_level: String,
    #[serde(default)]
    pub tools: Vec<String>,
    pub created_at: u64,
    pub updated_at: u64,
    pub title: String,
    pub latest_response_id: Option<String>,
    pub entries: Vec<SessionEntry>,
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn has_persistable_entries(entries: &[SessionEntry]) -> bool {
    entries.iter().any(|e| {
        matches!(
            e,
            SessionEntry::User { .. }
                | SessionEntry::Assistant { .. }
                | SessionEntry::Compaction { .. }
        )
    })
}

/// Extract a concise single-line title (~72 chars) from the first user message (or compaction).
pub fn session_title(entries: &[SessionEntry]) -> String {
    let raw = entries
        .iter()
        .find_map(|e| match e {
            SessionEntry::User { text } if !text.trim().is_empty() => Some(text.as_str()),
            _ => None,
        })
        .or_else(|| {
            entries.iter().find_map(|e| match e {
                SessionEntry::Compaction { summary } if !summary.trim().is_empty() => {
                    Some(summary.as_str())
                }
                _ => None,
            })
        })
        .unwrap_or("(untitled)");

    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return "(untitled)".to_string();
    }
    const MAX_CHARS: usize = 72;
    if collapsed.chars().count() <= MAX_CHARS {
        collapsed
    } else {
        let mut out: String = collapsed.chars().take(MAX_CHARS - 3).collect();
        out.push_str("...");
        out
    }
}

/// Count conversation turns for display in resume listings.
pub fn count_turns(entries: &[SessionEntry]) -> usize {
    let users = entries
        .iter()
        .filter(|e| matches!(e, SessionEntry::User { .. }))
        .count();
    let assistants = entries
        .iter()
        .filter(|e| matches!(e, SessionEntry::Assistant { .. }))
        .count();
    users.max(assistants)
}

pub fn short_session_id(session_id: &str) -> &str {
    let end = session_id
        .char_indices()
        .nth(8)
        .map(|(i, _)| i)
        .unwrap_or(session_id.len());
    &session_id[..end]
}

fn validate_session_id(session_id: &str) -> Result<&str, String> {
    let trimmed = session_id.trim();
    if trimmed.is_empty() {
        return Err("Session ID cannot be empty".to_string());
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") || trimmed.starts_with('.') {
        return Err(format!("Invalid session ID '{session_id}'"));
    }
    Ok(trimmed)
}

/// Atomically persist a compact session JSON file (`<dir>/<session_id>.json`).
/// Skips writing if `session.entries` has no User/Assistant/Compaction entries.
pub fn save_session(dir: &Path, session: &SavedSession) -> Result<PathBuf, String> {
    save_session_opts(dir, session, false)
}

/// Atomically persist a compact session JSON file (`<dir>/<session_id>.json`),
/// optionally issuing `fsync` before atomic rename (used on explicit exit flush).
pub fn save_session_opts(
    dir: &Path,
    session: &SavedSession,
    fsync: bool,
) -> Result<PathBuf, String> {
    let safe_id = validate_session_id(&session.session_id)?;
    let target = dir.join(format!("{safe_id}.json"));
    if !has_persistable_entries(&session.entries) {
        return Ok(target);
    }

    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create sessions dir {}: {e}", dir.display()))?;

    let payload = serde_json::to_vec(session)
        .map_err(|e| format!("Failed to serialize session {safe_id}: {e}"))?;
    let tmp_path = dir.join(format!(".{safe_id}.{}.tmp", rand_hex(4)));

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let write_res = (|| -> std::io::Result<()> {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp_path)?;
            f.write_all(&payload)?;
            if fsync {
                f.sync_all()?;
            }
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to write temp session file {}: {e}",
                tmp_path.display()
            ));
        }
    }
    #[cfg(not(unix))]
    {
        let _ = fsync;
        if let Err(e) = std::fs::write(&tmp_path, &payload) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to write temp session file {}: {e}",
                tmp_path.display()
            ));
        }
    }

    if let Err(e) = std::fs::rename(&tmp_path, &target) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed to persist session {}: {e}",
            target.display()
        ));
    }
    Ok(target)
}

fn read_session_file(path: &Path) -> Option<SavedSession> {
    let raw = std::fs::read(path).ok()?;
    let mut saved = serde_json::from_slice::<SavedSession>(&raw).ok()?;
    hydrate_session_entries(&mut saved.entries);
    Some(saved)
}

fn canonicalize_or_self(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// List saved sessions sorted by `updated_at` descending.
/// Gracefully ignores malformed or unreadable files.
pub fn list_sessions(dir: &Path, cwd_filter: Option<&Path>) -> Vec<SavedSession> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let target_cwd = cwd_filter.map(canonicalize_or_self);
    let mut sessions = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.') || !fname.ends_with(".json") {
            continue;
        }
        let Some(saved) = read_session_file(&path) else {
            continue;
        };
        if let Some(ref wanted) = target_cwd {
            let saved_cwd = canonicalize_or_self(Path::new(&saved.cwd));
            if &saved_cwd != wanted {
                continue;
            }
        }
        sessions.push(saved);
    }

    sessions.sort_by(|a, b| {
        b.updated_at
            .cmp(&a.updated_at)
            .then_with(|| b.created_at.cmp(&a.created_at))
            .then_with(|| a.session_id.cmp(&b.session_id))
    });
    sessions
}

/// Load a saved session by exact session ID or unique prefix.
pub fn load_session(dir: &Path, id_or_prefix: &str) -> Result<SavedSession, String> {
    let needle = id_or_prefix.trim().strip_suffix(".json").unwrap_or(id_or_prefix.trim());
    if needle.is_empty() {
        return Err("Session ID cannot be empty".to_string());
    }
    if needle.contains('/') || needle.contains('\\') || needle.contains("..") {
        return Err(format!("Invalid session ID '{id_or_prefix}'"));
    }

    let exact_path = dir.join(format!("{needle}.json"));
    if exact_path.is_file()
        && let Some(saved) = read_session_file(&exact_path)
    {
        return Ok(saved);
    }

    let lower_needle = needle.to_ascii_lowercase();
    let mut matches: Vec<SavedSession> = list_sessions(dir, None)
        .into_iter()
        .filter(|s| s.session_id.to_ascii_lowercase().starts_with(&lower_needle))
        .collect();

    match matches.len() {
        0 => Err(format!("No saved session matching '{id_or_prefix}'")),
        1 => Ok(matches.remove(0)),
        n => Err(format!(
            "Ambiguous session prefix '{id_or_prefix}' ({n} matches); specify more characters"
        )),
    }
}

/// Format a Unix epoch timestamp as local `YYYY-MM-DD HH:MM`.
pub fn format_timestamp_short(unix_secs: u64) -> String {
    unsafe {
        let t = unix_secs as libc::time_t;
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t, &mut tm).is_null() {
            return "1970-01-01 00:00".to_string();
        }
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
        )
    }
}

/// Format a human-readable relative age (`just now`, `4m ago`, `2h ago`, `3d ago`).
pub fn format_relative_age(unix_secs: u64, now_secs: u64) -> String {
    let diff = now_secs.saturating_sub(unix_secs);
    if diff < 60 {
        "just now".to_string()
    } else if diff < 3600 {
        format!("{}m ago", diff / 60)
    } else if diff < 86_400 {
        format!("{}h ago", diff / 3600)
    } else {
        format!("{}d ago", diff / 86_400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::session::NoticeLevel;
    use crate::util::TestTempDir as TempDir;

    fn make_session(id: &str, cwd: &Path, updated_at: u64, first_msg: &str) -> SavedSession {
        let entries = vec![
            SessionEntry::User {
                text: first_msg.to_string(),
            },
            SessionEntry::Assistant {
                response_id: Some(format!("resp_{id}")),
                reasoning: "thought".into(),
                text: "answer".into(),
                tool_calls: vec![],
                stop_reason: "completed".into(),
            },
        ];
        SavedSession {
            version: SESSION_FORMAT_VERSION,
            session_id: id.to_string(),
            cwd: cwd.to_string_lossy().into_owned(),
            model_id: "qwen4-35b-a3b-compact".into(),
            thinking_level: "medium".into(),
            tools: vec!["read".into(), "bash".into()],
            created_at: updated_at.saturating_sub(10),
            updated_at,
            title: session_title(&entries),
            latest_response_id: Some(format!("resp_{id}")),
            entries,
        }
    }

    #[test]
    fn save_list_filter_sort_prefix_and_skip_empty() {
        let root = TempDir::new().unwrap();
        let sessions_dir = root.path().join("sessions");
        let cwd_a = root.path().join("proj_a");
        let cwd_b = root.path().join("proj_b");
        std::fs::create_dir_all(&cwd_a).unwrap();
        std::fs::create_dir_all(&cwd_b).unwrap();

        // Notice-only session is skipped and never written to disk
        let empty = SavedSession {
            version: SESSION_FORMAT_VERSION,
            session_id: "empty-only-notice".into(),
            cwd: cwd_a.to_string_lossy().into_owned(),
            model_id: "qwen4".into(),
            thinking_level: "medium".into(),
            tools: vec![],
            created_at: 100,
            updated_at: 100,
            title: "(untitled)".into(),
            latest_response_id: None,
            entries: vec![SessionEntry::Notice {
                text: "hello".into(),
                level: NoticeLevel::Info,
            }],
        };
        let p_empty = save_session(&sessions_dir, &empty).unwrap();
        assert!(!p_empty.exists());

        let s1 = make_session("aaaa1111-0000-4000-8000-000000000001", &cwd_a, 1000, "Older task\nin proj A");
        let s2 = make_session("aaaa2222-0000-4000-8000-000000000002", &cwd_a, 2000, "Newer task in proj A");
        let s3 = make_session("bbbb3333-0000-4000-8000-000000000003", &cwd_b, 3000, "Task in proj B");
        save_session(&sessions_dir, &s1).unwrap();
        save_session(&sessions_dir, &s2).unwrap();
        save_session(&sessions_dir, &s3).unwrap();

        // Write a malformed json file — list_sessions must ignore it gracefully
        std::fs::write(sessions_dir.join("broken.json"), b"{not valid json").unwrap();

        let all = list_sessions(&sessions_dir, None);
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].session_id, s3.session_id);
        assert_eq!(all[1].session_id, s2.session_id);
        assert_eq!(all[2].session_id, s1.session_id);
        assert_eq!(all[2].title, "Older task in proj A");

        let only_a = list_sessions(&sessions_dir, Some(&cwd_a));
        assert_eq!(only_a.len(), 2);
        assert_eq!(only_a[0].session_id, s2.session_id);
        assert_eq!(only_a[1].session_id, s1.session_id);

        // Unique prefix lookup succeeds; ambiguous prefix errors cleanly
        let loaded = load_session(&sessions_dir, "aaaa22").unwrap();
        assert_eq!(loaded.session_id, s2.session_id);
        assert!(load_session(&sessions_dir, "aaaa").is_err());
        assert!(load_session(&sessions_dir, "zzzz").is_err());
    }

    #[test]
    fn title_truncates_long_multiline_utf8() {
        let entries = vec![SessionEntry::User {
            text: format!("   Fix   {}   bug  ", "é".repeat(90)),
        }];
        let t = session_title(&entries);
        assert!(t.starts_with("Fix "));
        assert!(t.ends_with("..."));
        assert_eq!(t.chars().count(), 72);
    }
}
