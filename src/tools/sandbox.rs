use std::ffi::{CString, OsString};
use std::fs::{self, Metadata, Permissions};
use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use serde_json::Value;
use tokio::process::Command;

use crate::tools::bash::{
    configure_bash_env, find_shell, run_command_captured, validate_bash_args,
};
use crate::tools::{SessionToolEnv, ToolExecResult};

static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

const SAFE_RUN_SUBPATHS: &[&str] = &[
    "/run/current-system",
    "/run/booted-system",
    "/run/wrappers",
    "/run/opengl-driver",
    "/run/systemd/resolve",
];

const EXCLUDED_SYSTEM_OVERLAY_ROOTS: &[&str] = &[
    "proc",
    "dev",
    "sys",
    "run",
    "etc",
    "usr",
    "nix",
    "var",
    "boot",
    "bin",
    "sbin",
    "lib",
    "lib64",
    "libexec",
    "home",
    "root",
    "lost+found",
];

const MAX_CONTENT_COMPARE_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FsChangeKind {
    Created,
    Modified,
    Deleted,
    MetadataChanged,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct FsChange {
    pub path: PathBuf,
    pub kind: FsChangeKind,
}

#[derive(Debug, Clone)]
pub struct SandboxObservation {
    pub command: String,
    pub cwd: PathBuf,
    pub writes: Vec<FsChange>,
    pub ro_write_blocked: bool,
    pub network_blocked: bool,
    pub result: ToolExecResult,
}

impl SandboxObservation {
    pub fn is_read_only(&self) -> bool {
        self.writes.is_empty() && !self.ro_write_blocked && !self.network_blocked
    }

    fn display_path(&self, path: &Path) -> String {
        if let Ok(rel) = path.strip_prefix(&self.cwd) {
            if rel.as_os_str().is_empty() {
                return ".".to_string();
            }
            return rel.display().to_string();
        }
        path.display().to_string()
    }

    pub fn format_summary(&self) -> String {
        const MAX_SHOWN: usize = 12;
        let mut sections = Vec::new();

        if !self.writes.is_empty() {
            let mut lines = Vec::with_capacity(self.writes.len().min(MAX_SHOWN) + 2);
            lines.push(format!(
                "Sandbox detected {} filesystem change(s):",
                self.writes.len()
            ));
            for ch in self.writes.iter().take(MAX_SHOWN) {
                let prefix = match ch.kind {
                    FsChangeKind::Created => "+",
                    FsChangeKind::Modified => "~",
                    FsChangeKind::Deleted => "-",
                    FsChangeKind::MetadataChanged => "chmod",
                };
                lines.push(format!("  {prefix} {}", self.display_path(&ch.path)));
            }
            if self.writes.len() > MAX_SHOWN {
                lines.push(format!(
                    "  … (+{} more paths)",
                    self.writes.len() - MAX_SHOWN
                ));
            }
            sections.push(lines.join("\n"));
        }

        if self.ro_write_blocked {
            sections.push(
                "Sandbox blocked a write to a read-only path (Read-only file system).".to_string(),
            );
        }

        if self.network_blocked {
            sections.push(
                "Sandbox blocked network access (isolated network namespace).".to_string(),
            );
        }

        if sections.is_empty() {
            "No filesystem changes detected.".to_string()
        } else {
            sections.join("\n")
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxPolicyDecision {
    Allow,
    RequireApproval(String),
    Deny(String),
}

pub trait SandboxPolicy: Send + Sync {
    fn evaluate(&self, obs: &SandboxObservation) -> SandboxPolicyDecision;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ReadOnlyPolicy;

impl SandboxPolicy for ReadOnlyPolicy {
    fn evaluate(&self, obs: &SandboxObservation) -> SandboxPolicyDecision {
        if obs.is_read_only() {
            SandboxPolicyDecision::Allow
        } else {
            SandboxPolicyDecision::RequireApproval(obs.format_summary())
        }
    }
}

#[derive(Debug)]
pub enum SandboxProbe {
    Completed(SandboxObservation),
    Aborted(ToolExecResult),
    InvalidInput(ToolExecResult),
    Unavailable(String),
}

pub fn sandbox_enabled() -> bool {
    std::env::var("CHARDX_SANDBOX").as_deref() != Ok("0")
}

fn bwrap_bin() -> String {
    std::env::var("CHARDX_BWRAP_BIN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "bwrap".to_string())
}

struct ScratchDir {
    root: PathBuf,
}

impl ScratchDir {
    fn create_in(base: &Path) -> io::Result<Self> {
        let pid = std::process::id();
        for _ in 0..128 {
            let n = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!("chardx-sb-{pid}-{n}"));
            match fs::create_dir(&candidate) {
                Ok(()) => {
                    let _ = fs::set_permissions(&candidate, Permissions::from_mode(0o700));
                    return Ok(Self { root: candidate });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "failed to allocate unique sandbox scratch directory",
        ))
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        remove_dir_all_force(&self.root);
    }
}

/// Recursively remove a scratch directory without following symlinks, restoring `u+rwx`
/// on directories first so overlayfs's `0000` `work/work` dir (or `chmod 000` dirs created
/// by sandboxed commands) are always cleaned up cleanly.
fn remove_dir_all_force(path: &Path) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if !meta.file_type().is_dir() {
        let _ = fs::remove_file(path);
        return;
    }
    let _ = fs::set_permissions(path, Permissions::from_mode((meta.mode() & 0o7777) | 0o700));
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            remove_dir_all_force(&entry.path());
        }
    }
    let _ = fs::remove_dir(path);
}

fn is_writable_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    unsafe { libc::access(c_path.as_ptr(), libc::W_OK | libc::X_OK) == 0 }
}

fn is_excluded_overlay_root(path: &Path) -> bool {
    if path == Path::new("/") {
        return true;
    }
    let mut comps = path.components();
    let Some(std::path::Component::RootDir) = comps.next() else {
        return false;
    };
    let Some(std::path::Component::Normal(first)) = comps.next() else {
        return false;
    };
    if comps.next().is_some() {
        return false;
    }
    first
        .to_str()
        .is_some_and(|name| EXCLUDED_SYSTEM_OVERLAY_ROOTS.contains(&name))
}

fn paths_overlap(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

fn discover_git_overlay_targets(canon_cwd: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for ancestor in canon_cwd.ancestors() {
        let dot_git = ancestor.join(".git");
        let Ok(meta) = fs::symlink_metadata(&dot_git) else {
            continue;
        };
        if meta.is_dir() {
            if is_writable_dir(ancestor) && !is_excluded_overlay_root(ancestor) {
                out.push(ancestor.to_path_buf());
            }
            break;
        }
        if meta.is_file() {
            if is_writable_dir(ancestor) && !is_excluded_overlay_root(ancestor) {
                out.push(ancestor.to_path_buf());
            }
            if let Ok(contents) = fs::read_to_string(&dot_git)
                && let Some(raw_gitdir) = contents
                    .lines()
                    .find_map(|l| l.trim().strip_prefix("gitdir:"))
            {
                let raw_path = PathBuf::from(raw_gitdir.trim());
                let resolved = if raw_path.is_absolute() {
                    raw_path
                } else {
                    ancestor.join(raw_path)
                };
                if let Ok(canon_gitdir) = fs::canonicalize(&resolved) {
                    if is_writable_dir(&canon_gitdir) && !is_excluded_overlay_root(&canon_gitdir) {
                        out.push(canon_gitdir.clone());
                    }
                    // Also cover the shared `.git` commondir for worktrees.
                    let commondir_file = canon_gitdir.join("commondir");
                    if let Ok(common_raw) = fs::read_to_string(&commondir_file) {
                        let common_trimmed = common_raw.trim();
                        if !common_trimmed.is_empty() {
                            let cp = PathBuf::from(common_trimmed);
                            let common_resolved = if cp.is_absolute() {
                                cp
                            } else {
                                canon_gitdir.join(cp)
                            };
                            if let Ok(canon_common) = fs::canonicalize(&common_resolved)
                                && is_writable_dir(&canon_common)
                                && !is_excluded_overlay_root(&canon_common)
                            {
                                out.push(canon_common);
                            }
                        }
                    }
                }
            }
            break;
        }
    }
    out
}

fn collect_base_overlay_candidates(canon_cwd: &Path) -> Vec<PathBuf> {
    let mut raw = Vec::new();

    if is_writable_dir(canon_cwd) && !is_excluded_overlay_root(canon_cwd) {
        raw.push(canon_cwd.to_path_buf());
    }
    raw.extend(discover_git_overlay_targets(canon_cwd));

    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
        && let Ok(canon_home) = fs::canonicalize(&home)
        && is_writable_dir(&canon_home)
        && !is_excluded_overlay_root(&canon_home)
    {
        raw.push(canon_home);
    }

    if let Ok(entries) = fs::read_dir("/") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name
                .to_str()
                .is_some_and(|s| s == "tmp" || EXCLUDED_SYSTEM_OVERLAY_ROOTS.contains(&s))
            {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_dir()
                && is_writable_dir(&path)
                && let Ok(canon) = fs::canonicalize(&path)
                && !is_excluded_overlay_root(&canon)
            {
                raw.push(canon);
            }
        }
    }

    raw
}

fn scratch_base_candidates() -> Vec<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(p) = std::env::var("XDG_RUNTIME_DIR")
        && !p.is_empty()
    {
        cands.push(PathBuf::from(p));
    }
    cands.push(PathBuf::from("/dev/shm"));
    // Prefer /tmp (often tmpfs) before persistent SSD-backed cache directories.
    cands.push(PathBuf::from("/tmp"));
    if let Ok(p) = std::env::var("XDG_CACHE_HOME")
        && !p.is_empty()
    {
        cands.push(PathBuf::from(p));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        cands.push(PathBuf::from(home).join(".cache"));
    }

    let mut resolved = Vec::new();
    for c in cands {
        if let Ok(canon) = fs::canonicalize(&c)
            && is_writable_dir(&canon)
            && !resolved.contains(&canon)
        {
            resolved.push(canon);
        }
    }
    resolved
}

fn select_scratch_base(base_targets: &[PathBuf]) -> Option<(PathBuf, bool)> {
    let tmp_canon = fs::canonicalize("/tmp").unwrap_or_else(|_| PathBuf::from("/tmp"));
    let cands = scratch_base_candidates();

    // Pass 1: prefer a scratch dir completely disjoint from both /tmp and all overlay targets
    // so /tmp itself can be overlaid and writes to /tmp/... are detected.
    for cand in &cands {
        if paths_overlap(cand, &tmp_canon) {
            continue;
        }
        if base_targets.iter().all(|t| !paths_overlap(cand, t)) {
            return Some((cand.clone(), true));
        }
    }

    // Pass 2: fallback allowing overlap with /tmp (we will mount `--tmpfs /tmp` instead of
    // overlaying /tmp, and only require the scratch base not be inside or equal to a target).
    for cand in &cands {
        if base_targets
            .iter()
            .all(|t| !cand.starts_with(t) && t != cand)
        {
            return Some((cand.clone(), false));
        }
    }

    None
}

fn finalize_overlay_targets(mut candidates: Vec<PathBuf>) -> Vec<PathBuf> {
    candidates.retain(|p| p.is_dir() && !is_excluded_overlay_root(p));
    candidates.sort_by(|a, b| a.components().count().cmp(&b.components().count()).then(a.cmp(b)));
    candidates.dedup();

    let mut accepted: Vec<(PathBuf, u64)> = Vec::new();
    for path in candidates {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        let dev = meta.dev();
        let covered_by_parent = accepted
            .iter()
            .any(|(parent, parent_dev)| path.starts_with(parent) && *parent_dev == dev);
        if !covered_by_parent {
            accepted.push((path, dev));
        }
    }
    accepted.into_iter().map(|(p, _)| p).collect()
}

fn build_root_mount_args() -> Vec<OsString> {
    let mut args = Vec::new();

    if let Ok(entries) = fs::read_dir("/") {
        let mut names: Vec<OsString> = entries.flatten().map(|e| e.file_name()).collect();
        names.sort();
        for name in names {
            if matches!(name.to_str(), Some("proc" | "dev" | "tmp" | "run")) {
                continue;
            }
            let path = Path::new("/").join(&name);
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                if let Ok(target) = fs::read_link(&path) {
                    args.push(OsString::from("--symlink"));
                    args.push(target.into_os_string());
                    args.push(path.into_os_string());
                }
            } else {
                args.push(OsString::from("--ro-bind-try"));
                args.push(path.clone().into_os_string());
                args.push(path.into_os_string());
            }
        }
    }

    for sub in SAFE_RUN_SUBPATHS {
        if Path::new(sub).exists() {
            args.push(OsString::from("--ro-bind-try"));
            args.push(OsString::from(sub));
            args.push(OsString::from(sub));
        }
    }

    args.push(OsString::from("--dev"));
    args.push(OsString::from("/dev"));
    args.push(OsString::from("--tmpfs"));
    args.push(OsString::from("/dev/shm"));
    args.push(OsString::from("--proc"));
    args.push(OsString::from("/proc"));

    args
}

fn make_cloexec_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1i32; 2];
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    Ok((read_fd, write_fd))
}

fn read_fd_nonblocking(fd: OwnedFd) -> Vec<u8> {
    let raw = fd.as_raw_fd();
    unsafe {
        let flags = libc::fcntl(raw, libc::F_GETFL);
        if flags >= 0 {
            let _ = libc::fcntl(raw, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }
    let mut file = fs::File::from(fd);
    let mut out = Vec::new();
    let mut buf = [0u8; 512];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
            Err(_) => break,
        }
    }
    out
}

fn info_fd_has_child_pid(raw: &[u8]) -> bool {
    if raw.is_empty() {
        return false;
    }
    serde_json::from_slice::<Value>(raw)
        .ok()
        .and_then(|v| v.get("child-pid").and_then(|p| p.as_u64()))
        .is_some()
}

fn is_opaque_dir(path: &Path) -> bool {
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    for attr in [c"user.overlay.opaque", c"trusted.overlay.opaque"] {
        let mut buf = [0u8; 8];
        let n = unsafe {
            libc::lgetxattr(
                c_path.as_ptr(),
                attr.as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_void>(),
                buf.len(),
            )
        };
        if n > 0 && &buf[..n as usize] == b"y" {
            return true;
        }
    }
    false
}

fn file_contents_match(u_path: &Path, l_path: &Path, u_meta: &Metadata, l_meta: &Metadata) -> bool {
    if u_meta.len() != l_meta.len() {
        return false;
    }
    if u_meta.len() > MAX_CONTENT_COMPARE_BYTES {
        return u_meta.mtime() == l_meta.mtime() && u_meta.mtime_nsec() == l_meta.mtime_nsec();
    }
    let (Ok(mut uf), Ok(mut lf)) = (fs::File::open(u_path), fs::File::open(l_path)) else {
        return false;
    };
    let mut ub = [0u8; 8192];
    let mut lb = [0u8; 8192];
    loop {
        let (Ok(un), Ok(ln)) = (uf.read(&mut ub), lf.read(&mut lb)) else {
            return false;
        };
        if un != ln || ub[..un] != lb[..ln] {
            return false;
        }
        if un == 0 {
            return true;
        }
    }
}

fn read_dir_with_chmod_fallback(dir: &Path, orig_mode: u32) -> io::Result<fs::ReadDir> {
    match fs::read_dir(dir) {
        Ok(rd) => Ok(rd),
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            let _ = fs::set_permissions(dir, Permissions::from_mode((orig_mode & 0o7777) | 0o500));
            fs::read_dir(dir)
        }
        Err(e) => Err(e),
    }
}

fn inspect_upper_dir(upper_root: &Path, lower_root: &Path, writes: &mut Vec<FsChange>) {
    let Ok(entries) = fs::read_dir(upper_root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let u_path = entry.path();
        let l_path = lower_root.join(&name);

        let Ok(u_meta) = fs::symlink_metadata(&u_path) else {
            continue;
        };

        // Overlayfs whiteout: char device with major=0, minor=0.
        if u_meta.file_type().is_char_device() && u_meta.rdev() == 0 {
            writes.push(FsChange {
                path: l_path,
                kind: FsChangeKind::Deleted,
            });
            continue;
        }

        let l_meta = fs::symlink_metadata(&l_path).ok();

        if u_meta.file_type().is_dir() {
            let opaque = is_opaque_dir(&u_path);
            match l_meta {
                None => {
                    writes.push(FsChange {
                        path: l_path.clone(),
                        kind: FsChangeKind::Created,
                    });
                }
                Some(ref lm) if !lm.file_type().is_dir() => {
                    writes.push(FsChange {
                        path: l_path.clone(),
                        kind: FsChangeKind::Modified,
                    });
                }
                Some(_) if opaque => {
                    writes.push(FsChange {
                        path: l_path.clone(),
                        kind: FsChangeKind::Modified,
                    });
                }
                Some(ref lm) => {
                    // Existing lower directory, non-opaque (e.g. transiently copied up).
                    if (u_meta.mode() & 0o7777) != (lm.mode() & 0o7777) {
                        writes.push(FsChange {
                            path: l_path.clone(),
                            kind: FsChangeKind::MetadataChanged,
                        });
                    }
                }
            }
            if read_dir_with_chmod_fallback(&u_path, u_meta.mode()).is_ok() {
                inspect_upper_dir(&u_path, &l_path, writes);
            }
        } else {
            let kind = match l_meta {
                None => FsChangeKind::Created,
                Some(ref lm)
                    if u_meta.file_type().is_file()
                        && lm.file_type().is_file()
                        && (u_meta.mode() & 0o7777) != (lm.mode() & 0o7777)
                        && file_contents_match(&u_path, &l_path, &u_meta, lm) =>
                {
                    FsChangeKind::MetadataChanged
                }
                Some(_) => FsChangeKind::Modified,
            };
            writes.push(FsChange { path: l_path, kind });
        }
    }
}

fn detect_ro_write_blocked(exit_code: Option<i32>, raw_output: &str) -> bool {
    if exit_code == Some(0) {
        return false;
    }
    let lower = raw_output.to_ascii_lowercase();
    lower.contains("read-only file system") || lower.contains("erofs")
}

fn detect_network_blocked(exit_code: Option<i32>, raw_output: &str) -> bool {
    if exit_code == Some(0) {
        return false;
    }
    let lower = raw_output.to_ascii_lowercase();
    [
        "network is unreachable",
        "temporary failure in name resolution",
        "could not resolve host",
        "cannot assign requested address",
        "name or service not known",
        "failed to lookup address information",
        "no route to host",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Fast probe checking whether `bwrap` with user namespaces + overlayfs works in this environment.
pub fn bwrap_available() -> bool {
    let Some((scratch_base, _)) = select_scratch_base(&[]) else {
        return false;
    };
    let Ok(scratch) = ScratchDir::create_in(&scratch_base) else {
        return false;
    };
    let lower = scratch.path().join("l");
    let upper = scratch.path().join("u");
    let work = scratch.path().join("w");
    if fs::create_dir(&lower).is_err()
        || fs::create_dir(&upper).is_err()
        || fs::create_dir(&work).is_err()
    {
        return false;
    }

    let mut cmd = std::process::Command::new(bwrap_bin());
    cmd.args(build_root_mount_args())
        .arg("--tmpfs")
        .arg("/tmp")
        .arg("--overlay-src")
        .arg(&lower)
        .arg("--overlay")
        .arg(&upper)
        .arg(&work)
        .arg("/tmp/probe")
        .args([
            "--unshare-pid",
            "--unshare-net",
            "--die-with-parent",
            "--new-session",
            "--",
            find_shell(),
            "-c",
            "true",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());

    cmd.status().map(|s| s.success()).unwrap_or(false)
}

async fn drop_scratch_blocking(scratch: ScratchDir) {
    let _ = tokio::task::spawn_blocking(move || drop(scratch)).await;
}

/// Execute a `bash` tool invocation inside a `bwrap` CoW overlay sandbox and inspect all writes.
pub async fn probe_bash(
    args: &Value,
    cwd: &Path,
    session_env: &SessionToolEnv,
    abort: Option<&Arc<AtomicBool>>,
) -> SandboxProbe {
    let validated = match validate_bash_args(args, cwd) {
        Ok(v) => v,
        Err(err) => return SandboxProbe::InvalidInput(err),
    };

    if !sandbox_enabled() {
        return SandboxProbe::Unavailable("disabled via CHARDX_SANDBOX=0".to_string());
    }

    struct SandboxSetup {
        canon_cwd: PathBuf,
        scratch: ScratchDir,
        overlay_pairs: Vec<(PathBuf, PathBuf)>,
        bwrap_args: Vec<OsString>,
    }

    let cwd_owned = cwd.to_path_buf();
    let prep = tokio::task::spawn_blocking(move || -> Result<SandboxSetup, String> {
        let canon_cwd = fs::canonicalize(&cwd_owned)
            .map_err(|e| format!("failed to canonicalize cwd {}: {e}", cwd_owned.display()))?;

        let mut candidates = collect_base_overlay_candidates(&canon_cwd);
        let Some((scratch_base, overlay_tmp)) = select_scratch_base(&candidates) else {
            return Err("no writable scratch directory available for sandbox overlay".to_string());
        };
        if overlay_tmp && let Ok(tmp_canon) = fs::canonicalize("/tmp") {
            candidates.push(tmp_canon);
        }
        let overlay_targets = finalize_overlay_targets(candidates);

        let scratch = ScratchDir::create_in(&scratch_base).map_err(|e| {
            format!(
                "failed to create sandbox scratch directory in {}: {e}",
                scratch_base.display()
            )
        })?;

        let mut overlay_pairs: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(overlay_targets.len());
        let mut bwrap_args = build_root_mount_args();
        if !overlay_tmp {
            bwrap_args.push(OsString::from("--tmpfs"));
            bwrap_args.push(OsString::from("/tmp"));
        }

        for (idx, lower) in overlay_targets.iter().enumerate() {
            let upper = scratch.path().join(format!("u{idx}"));
            let work = scratch.path().join(format!("w{idx}"));
            if let Err(e) = fs::create_dir(&upper).and_then(|()| fs::create_dir(&work)) {
                return Err(format!(
                    "failed to prepare overlay dirs for {}: {e}",
                    lower.display()
                ));
            }
            if let Ok(l_meta) = fs::metadata(lower) {
                let _ = fs::set_permissions(
                    &upper,
                    Permissions::from_mode((l_meta.mode() & 0o1777) | 0o700),
                );
            }
            bwrap_args.push(OsString::from("--overlay-src"));
            bwrap_args.push(lower.clone().into_os_string());
            bwrap_args.push(OsString::from("--overlay"));
            bwrap_args.push(upper.clone().into_os_string());
            bwrap_args.push(work.into_os_string());
            bwrap_args.push(lower.clone().into_os_string());
            overlay_pairs.push((upper, lower.clone()));
        }

        Ok(SandboxSetup {
            canon_cwd,
            scratch,
            overlay_pairs,
            bwrap_args,
        })
    })
    .await;

    let SandboxSetup {
        canon_cwd,
        scratch,
        overlay_pairs,
        mut bwrap_args,
    } = match prep {
        Ok(Ok(v)) => v,
        Ok(Err(msg)) => return SandboxProbe::Unavailable(msg),
        Err(e) => return SandboxProbe::Unavailable(format!("sandbox setup task failed: {e}")),
    };

    let (info_read_fd, info_write_fd) = match make_cloexec_pipe() {
        Ok(pair) => pair,
        Err(e) => {
            drop_scratch_blocking(scratch).await;
            return SandboxProbe::Unavailable(format!("failed to create --info-fd pipe: {e}"));
        }
    };
    let info_write_raw = info_write_fd.as_raw_fd();

    bwrap_args.extend([
        OsString::from("--unshare-pid"),
        OsString::from("--unshare-net"),
        OsString::from("--die-with-parent"),
        OsString::from("--new-session"),
        OsString::from("--setenv"),
        OsString::from("TMPDIR"),
        OsString::from("/tmp"),
        OsString::from("--setenv"),
        OsString::from("GIT_OPTIONAL_LOCKS"),
        OsString::from("0"),
        OsString::from("--chdir"),
        canon_cwd.clone().into_os_string(),
        OsString::from("--info-fd"),
        OsString::from(info_write_raw.to_string()),
        OsString::from("--"),
        OsString::from(find_shell()),
        OsString::from("-c"),
        OsString::from(&validated.command),
    ]);

    let mut cmd = Command::new(bwrap_bin());
    cmd.args(&bwrap_args);
    configure_bash_env(&mut cmd, session_env);

    // Clear FD_CLOEXEC only in the forked child before exec so bwrap inherits info_write_raw
    // without risking FD leakage to concurrent threads' forks.
    unsafe {
        cmd.pre_exec(move || {
            let flags = libc::fcntl(info_write_raw, libc::F_GETFD);
            if flags < 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::fcntl(info_write_raw, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let captured = run_command_captured(cmd, validated.timeout_secs, abort, "bwrap").await;

    // Close parent's write end before draining the info pipe.
    drop(info_write_fd);
    let info_bytes = read_fd_nonblocking(info_read_fd);

    if let Some(err) = captured.spawn_error {
        drop_scratch_blocking(scratch).await;
        return SandboxProbe::Unavailable(format!("failed to spawn bwrap: {err}"));
    }
    if captured.aborted {
        drop_scratch_blocking(scratch).await;
        return SandboxProbe::Aborted(captured.result);
    }

    if !info_fd_has_child_pid(&info_bytes) {
        drop_scratch_blocking(scratch).await;
        if captured.timed_out {
            return SandboxProbe::Unavailable(
                "bwrap timed out before launching command".to_string(),
            );
        }
        let stderr_summary = String::from_utf8_lossy(&captured.raw_output)
            .trim()
            .to_string();
        let detail = if stderr_summary.is_empty() {
            format!(
                "bwrap failed before launching command (exit={:?})",
                captured.exit_code
            )
        } else {
            stderr_summary
        };
        return SandboxProbe::Unavailable(detail);
    }

    let writes = tokio::task::spawn_blocking(move || {
        let mut writes = Vec::new();
        for (upper, lower) in &overlay_pairs {
            inspect_upper_dir(upper, lower, &mut writes);
        }
        writes.sort();
        writes.dedup();
        drop(scratch);
        writes
    })
    .await
    .unwrap_or_default();

    let raw_text = String::from_utf8_lossy(&captured.raw_output);
    let ro_write_blocked = detect_ro_write_blocked(captured.exit_code, &raw_text);
    let network_blocked = detect_network_blocked(captured.exit_code, &raw_text);

    SandboxProbe::Completed(SandboxObservation {
        command: validated.command,
        cwd: canon_cwd,
        writes,
        ro_write_blocked,
        network_blocked,
        result: captured.result,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::TestTempDir as TempDir;

    fn dummy_obs(
        writes: Vec<FsChange>,
        ro_write_blocked: bool,
        network_blocked: bool,
    ) -> SandboxObservation {
        SandboxObservation {
            command: "test".to_string(),
            cwd: PathBuf::from("/workspace/proj"),
            writes,
            ro_write_blocked,
            network_blocked,
            result: ToolExecResult::ok_text("ok"),
        }
    }

    #[test]
    fn read_only_policy_allows_clean_observation_and_blocks_mutations() {
        let policy = ReadOnlyPolicy;

        let clean = dummy_obs(vec![], false, false);
        assert!(clean.is_read_only());
        assert_eq!(policy.evaluate(&clean), SandboxPolicyDecision::Allow);

        let with_writes = dummy_obs(
            vec![
                FsChange {
                    path: PathBuf::from("/workspace/proj/src/new.rs"),
                    kind: FsChangeKind::Created,
                },
                FsChange {
                    path: PathBuf::from("/tmp/out.log"),
                    kind: FsChangeKind::Modified,
                },
                FsChange {
                    path: PathBuf::from("/workspace/proj/old.txt"),
                    kind: FsChangeKind::Deleted,
                },
                FsChange {
                    path: PathBuf::from("/workspace/proj/run.sh"),
                    kind: FsChangeKind::MetadataChanged,
                },
            ],
            false,
            false,
        );
        assert!(!with_writes.is_read_only());
        match policy.evaluate(&with_writes) {
            SandboxPolicyDecision::RequireApproval(summary) => {
                assert!(summary.contains("4 filesystem change(s)"), "{summary}");
                assert!(summary.contains("  + src/new.rs"), "{summary}");
                assert!(summary.contains("  ~ /tmp/out.log"), "{summary}");
                assert!(summary.contains("  - old.txt"), "{summary}");
                assert!(summary.contains("  chmod run.sh"), "{summary}");
            }
            other => panic!("expected RequireApproval, got {other:?}"),
        }

        let ro_blocked = dummy_obs(vec![], true, false);
        assert!(!ro_blocked.is_read_only());
        match policy.evaluate(&ro_blocked) {
            SandboxPolicyDecision::RequireApproval(summary) => {
                assert!(summary.contains("Read-only file system"), "{summary}");
            }
            other => panic!("expected RequireApproval, got {other:?}"),
        }

        let net_blocked = dummy_obs(vec![], false, true);
        assert!(!net_blocked.is_read_only());
        match policy.evaluate(&net_blocked) {
            SandboxPolicyDecision::RequireApproval(summary) => {
                assert!(summary.contains("network access"), "{summary}");
            }
            other => panic!("expected RequireApproval, got {other:?}"),
        }
    }

    #[test]
    fn format_summary_caps_long_write_lists() {
        let writes: Vec<FsChange> = (0..17)
            .map(|i| FsChange {
                path: PathBuf::from(format!("/workspace/proj/file_{i:02}.txt")),
                kind: FsChangeKind::Created,
            })
            .collect();
        let obs = dummy_obs(writes, false, false);
        let summary = obs.format_summary();
        assert!(summary.contains("17 filesystem change(s)"), "{summary}");
        assert!(summary.contains("  + file_00.txt"), "{summary}");
        assert!(summary.contains("  + file_11.txt"), "{summary}");
        assert!(!summary.contains("file_12.txt"), "{summary}");
        assert!(summary.contains("… (+5 more paths)"), "{summary}");
    }

    #[test]
    fn detection_heuristics_ignore_exit_zero_output() {
        assert!(!detect_ro_write_blocked(Some(0), "Read-only file system"));
        assert!(detect_ro_write_blocked(
            Some(1),
            "touch: cannot touch '/etc/x': Read-only file system"
        ));
        assert!(detect_ro_write_blocked(Some(1), "error: EROFS"));

        assert!(!detect_network_blocked(Some(0), "Network is unreachable"));
        assert!(detect_network_blocked(
            Some(7),
            "curl: (7) Network is unreachable"
        ));
        assert!(detect_network_blocked(
            Some(6),
            "curl: (6) Could not resolve host: example.com"
        ));
        assert!(detect_network_blocked(
            Some(1),
            "socket.gaierror: [Errno -3] Temporary failure in name resolution"
        ));
        assert!(!detect_network_blocked(
            Some(2),
            "grep: missing.txt: No such file or directory"
        ));
    }

    #[test]
    fn upper_dir_inspector_ignores_unchanged_copied_up_dirs_and_detects_changes() {
        let tmp = TempDir::new().unwrap();
        let lower = tmp.path().join("lower");
        let upper = tmp.path().join("upper");
        fs::create_dir_all(lower.join("unchanged_dir")).unwrap();
        fs::create_dir_all(upper.join("unchanged_dir")).unwrap();
        // Match modes so copied-up empty dir is ignored.
        let l_mode = fs::symlink_metadata(lower.join("unchanged_dir"))
            .unwrap()
            .mode()
            & 0o7777;
        fs::set_permissions(upper.join("unchanged_dir"), Permissions::from_mode(l_mode)).unwrap();

        // Existing file modified in upper.
        fs::write(lower.join("mod.txt"), "before").unwrap();
        fs::write(upper.join("mod.txt"), "after").unwrap();

        // Existing file chmod-only in upper (same bytes, different mode).
        fs::write(lower.join("exec.sh"), "#!/bin/sh\n").unwrap();
        fs::set_permissions(lower.join("exec.sh"), Permissions::from_mode(0o644)).unwrap();
        fs::write(upper.join("exec.sh"), "#!/bin/sh\n").unwrap();
        fs::set_permissions(upper.join("exec.sh"), Permissions::from_mode(0o755)).unwrap();

        // Newly created file and subdir in upper.
        fs::create_dir_all(upper.join("newdir")).unwrap();
        fs::write(upper.join("newdir/created.txt"), "hi").unwrap();

        let mut writes = Vec::new();
        inspect_upper_dir(&upper, &lower, &mut writes);
        writes.sort();
        writes.dedup();

        assert_eq!(
            writes,
            vec![
                FsChange {
                    path: lower.join("exec.sh"),
                    kind: FsChangeKind::MetadataChanged,
                },
                FsChange {
                    path: lower.join("mod.txt"),
                    kind: FsChangeKind::Modified,
                },
                FsChange {
                    path: lower.join("newdir"),
                    kind: FsChangeKind::Created,
                },
                FsChange {
                    path: lower.join("newdir/created.txt"),
                    kind: FsChangeKind::Created,
                },
            ]
        );
    }

    #[test]
    fn remove_dir_all_force_cleans_zero_permission_work_dirs() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sb");
        let work = root.join("w0/work");
        fs::create_dir_all(&work).unwrap();
        fs::set_permissions(&work, Permissions::from_mode(0o000)).unwrap();

        remove_dir_all_force(&root);
        assert!(!root.exists());
    }
}
