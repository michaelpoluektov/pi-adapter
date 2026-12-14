use std::path::{Component, Path, PathBuf};

fn normalize_unicode_spaces(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\u{00A0}'
            | '\u{2000}'..='\u{200A}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}' => ' ',
            other => other,
        })
        .collect()
}

pub fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() && !path.is_absolute() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

/// Exact `pi 1.8.0` `resolveToCwd(filePath, cwd)`.
pub fn resolve_to_cwd(file_path: &str, cwd: &Path) -> PathBuf {
    let mut s = normalize_unicode_spaces(file_path);
    if let Some(rest) = s.strip_prefix('@') {
        s = rest.to_string();
    }
    if s == "~" {
        if let Ok(home) = std::env::var("HOME") {
            s = home;
        }
    } else if let Some(rest) = s.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME") {
            s = format!("{home}/{rest}");
        }
    if let Some(rest) = s.strip_prefix("file://") {
        s = rest.to_string();
    }

    let p = PathBuf::from(&s);
    if p.is_absolute() {
        normalize_path(&p)
    } else {
        normalize_path(&cwd.join(&p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_at_prefix_and_relative_paths() {
        let cwd = Path::new("/workspace");
        assert_eq!(
            resolve_to_cwd("@src/main.rs", cwd),
            PathBuf::from("/workspace/src/main.rs")
        );
        assert_eq!(
            resolve_to_cwd("a/../b/c.txt", cwd),
            PathBuf::from("/workspace/b/c.txt")
        );
        assert_eq!(
            resolve_to_cwd("file:///etc/hosts", cwd),
            PathBuf::from("/etc/hosts")
        );
    }
}
