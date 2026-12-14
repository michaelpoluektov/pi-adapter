use std::collections::{HashMap, VecDeque};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::json;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::RwLock;
use uuid::Uuid;

use chardx::config::ChatArgs;
use chardx::engine::{
    DecodeOptions, DecodeResult, EngineClient, EngineError, EngineInfo, LoadResult,
    PrefillProgress, PrefillResult, SaveResult,
};
use chardx::responses_api::{HarnessConfig, ResponsesService};
use chardx::server::build_router;
use chardx::state_store::StateStore;
use chardx::tokenizer::Qwen4Tokenizer;
use chardx::tools::SessionToolEnv;
use chardx::tools::gate::execute_tool_with_gate;
use chardx::tools::sandbox::{
    FsChange, FsChangeKind, SandboxProbe, bwrap_available, probe_bash,
};
use chardx::tui::run_headless_print;

static ENV_LOCK: RwLock<()> = RwLock::const_new(());

struct EnvVarGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var(key).ok();
        // SAFETY: callers hold ENV_LOCK.write() exclusively within this test binary.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: callers hold ENV_LOCK.write() exclusively within this test binary.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn test_env() -> SessionToolEnv {
    SessionToolEnv {
        session_id: "sb-sess-1".into(),
        provider: "qwen4".into(),
        model: "qwen4-35b-a3b-compact".into(),
        reasoning_level: "medium".into(),
    }
}

#[tokio::test]
async fn unavailable_bwrap_fails_closed_headless_and_prompts_interactive() {
    let _write_guard = ENV_LOCK.write().await;
    let _bin_guard = EnvVarGuard::set("CHARDX_BWRAP_BIN", "/nonexistent/chardx-missing-bwrap");

    let dir = TempDir::new().unwrap();
    let env = test_env();
    let marker = dir.path().join("must_not_exist.txt");
    let args = json!({ "command": format!("echo nope > {}", marker.display()) });

    match probe_bash(&args, dir.path(), &env, None).await {
        SandboxProbe::Unavailable(msg) => {
            assert!(msg.contains("bwrap"), "unexpected unavailable msg: {msg}");
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }
    assert!(!marker.exists(), "probe must not touch host");

    // Headless mode MUST fail closed and NOT execute on host.
    let blocked = execute_tool_with_gate(
        "bash",
        &args,
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| async { panic!("approval callback must not run when has_ui=false") },
    )
    .await;
    assert!(blocked.is_error);
    let txt = blocked.as_text();
    assert!(txt.contains("Blocked bash: sandbox unavailable"), "{txt}");
    assert!(!marker.exists(), "headless fail-closed must not run command");

    // Interactive mode: denied leaves host untouched.
    let seen_prompt = Arc::new(Mutex::new(None));
    let sp = Arc::clone(&seen_prompt);
    let denied = execute_tool_with_gate(
        "bash",
        &args,
        dir.path(),
        &env,
        false,
        true,
        None,
        move |prompt| async move {
            *sp.lock().unwrap() = Some(prompt);
            false
        },
    )
    .await;
    assert!(denied.is_error);
    assert_eq!(denied.as_text(), "User denied bash execution.");
    assert!(!marker.exists());
    let prompt = seen_prompt.lock().unwrap().clone().expect("modal requested");
    assert!(prompt.message.contains("Sandbox unavailable"), "{}", prompt.message);

    // Interactive mode: approved runs directly on host.
    let approved = execute_tool_with_gate(
        "bash",
        &args,
        dir.path(),
        &env,
        false,
        true,
        None,
        |_| async { true },
    )
    .await;
    assert!(!approved.is_error, "{}", approved.as_text());
    assert_eq!(fs::read_to_string(&marker).unwrap().trim(), "nope");
}

#[tokio::test]
async fn bwrap_failing_before_info_fd_fails_closed() {
    let _write_guard = ENV_LOCK.write().await;
    // A binary that spawns and exits non-zero without ever writing to --info-fd
    // simulates bwrap failing during namespace/mount setup.
    let fake_bin = if Path::new("/bin/false").exists() {
        "/bin/false"
    } else {
        "false"
    };
    let _bin_guard = EnvVarGuard::set("CHARDX_BWRAP_BIN", fake_bin);

    let dir = TempDir::new().unwrap();
    let env = test_env();
    let args = json!({ "command": "echo should_not_run" });

    match probe_bash(&args, dir.path(), &env, None).await {
        SandboxProbe::Unavailable(msg) => {
            assert!(
                msg.contains("bwrap failed before launching command"),
                "unexpected msg: {msg}"
            );
        }
        other => panic!("expected Unavailable when --info-fd gets EOF, got {other:?}"),
    }

    let blocked = execute_tool_with_gate(
        "bash",
        &args,
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| async { false },
    )
    .await;
    assert!(blocked.is_error);
    assert!(
        blocked
            .as_text()
            .contains("Blocked bash: sandbox unavailable"),
        "{}",
        blocked.as_text()
    );
}

#[tokio::test]
async fn sandbox_disabled_via_env_uses_classic_gate() {
    let _write_guard = ENV_LOCK.write().await;
    let _sb_guard = EnvVarGuard::set("CHARDX_SANDBOX", "0");

    let dir = TempDir::new().unwrap();
    let env = test_env();
    let args = json!({ "command": "echo hi" });

    let blocked = execute_tool_with_gate(
        "bash",
        &args,
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| async { false },
    )
    .await;
    assert!(blocked.is_error);
    assert_eq!(
        blocked.as_text(),
        "Blocked bash: interactive confirmation required (no UI available)."
    );
}

#[tokio::test]
async fn readonly_bash_commands_pass_sandbox_and_auto_allow_headless() {
    let _read_guard = ENV_LOCK.read().await;
    if !bwrap_available() {
        return;
    }

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("hello.txt"), "alpha\nbeta\ngamma\n").unwrap();
    let env = test_env();

    // Initialize a real git repo in TempDir to verify `git status` is read-only.
    let git_ok = Command::new("git")
        .args(["init", "-q"])
        .current_dir(dir.path())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if git_ok {
        let _ = Command::new("git")
            .args(["config", "user.email", "test@example.com"])
            .current_dir(dir.path())
            .status();
        let _ = Command::new("git")
            .args(["config", "user.name", "Test"])
            .current_dir(dir.path())
            .status();
        let _ = Command::new("git")
            .args(["add", "hello.txt"])
            .current_dir(dir.path())
            .status();
        let _ = Command::new("git")
            .args(["commit", "-q", "-m", "init"])
            .current_dir(dir.path())
            .status();
    }

    // 1. ls, cat, PI_* env propagation
    let res = execute_tool_with_gate(
        "bash",
        &json!({ "command": "ls && cat hello.txt && echo model=$PI_MODEL" }),
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| async { panic!("read-only bash must not request approval") },
    )
    .await;
    assert!(!res.is_error, "{}", res.as_text());
    let text = res.as_text();
    assert!(text.contains("hello.txt"), "{text}");
    assert!(text.contains("beta"), "{text}");
    assert!(text.contains("model=qwen4-35b-a3b-compact"), "{text}");

    // 2. Heredoc (creates and unlinks a temp file in /tmp inside sandbox)
    match probe_bash(
        &json!({ "command": "cat <<EOF\nheredoc-ok\nEOF" }),
        dir.path(),
        &env,
        None,
    )
    .await
    {
        SandboxProbe::Completed(obs) => {
            assert!(obs.is_read_only(), "unexpected writes: {:?}", obs.writes);
            assert!(!obs.result.is_error);
            assert_eq!(obs.result.as_text().trim(), "heredoc-ok");
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    // 3. git status in fresh repo AND in current workspace repo/worktree
    if git_ok {
        match probe_bash(&json!({ "command": "git status --short" }), dir.path(), &env, None).await
        {
            SandboxProbe::Completed(obs) => {
                assert!(obs.is_read_only(), "git status wrote: {:?}", obs.writes);
                assert!(!obs.result.is_error);
            }
            other => panic!("expected Completed for git status, got {other:?}"),
        }
    }
    let repo_cwd = std::env::current_dir().unwrap();
    if repo_cwd.join(".git").exists() {
        match probe_bash(&json!({ "command": "git status -sb" }), &repo_cwd, &env, None).await {
            SandboxProbe::Completed(obs) => {
                assert!(
                    obs.is_read_only(),
                    "worktree git status wrote: {:?}",
                    obs.writes
                );
                assert!(!obs.result.is_error, "{}", obs.result.as_text());
            }
            other => panic!("expected Completed for worktree git status, got {other:?}"),
        }
    }

    // 4. Read-only command with non-zero exit code (grep with no match) auto-allows and preserves exit code.
    let grep_res = execute_tool_with_gate(
        "bash",
        &json!({ "command": "grep nonexistent_needle hello.txt" }),
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| async { panic!("read-only non-zero bash must not request approval") },
    )
    .await;
    assert!(grep_res.is_error);
    assert!(
        grep_res.as_text().contains("Command exited with code 1"),
        "{}",
        grep_res.as_text()
    );
}

#[tokio::test]
async fn writing_bash_commands_detect_exact_changes_and_leave_host_untouched() {
    let _read_guard = ENV_LOCK.read().await;
    if !bwrap_available() {
        return;
    }

    let dir = TempDir::new().unwrap();
    let canon_dir = fs::canonicalize(dir.path()).unwrap();
    let env = test_env();

    let existing = canon_dir.join("existing.txt");
    let to_delete = canon_dir.join("delete_me.txt");
    let to_chmod = canon_dir.join("script.sh");
    let move_src = canon_dir.join("a.txt");
    let opaque_dir = canon_dir.join("rebuilt_dir");

    fs::write(&existing, "original\n").unwrap();
    fs::write(&to_delete, "bye\n").unwrap();
    fs::write(&to_chmod, "#!/bin/sh\necho hi\n").unwrap();
    fs::set_permissions(&to_chmod, fs::Permissions::from_mode(0o644)).unwrap();
    fs::write(&move_src, "move me\n").unwrap();
    fs::create_dir(&opaque_dir).unwrap();
    fs::write(opaque_dir.join("inside.txt"), "old\n").unwrap();

    let tmp_target = Path::new("/tmp").join(format!("chardx-sb-tmp-{}", Uuid::new_v4().simple()));

    // 1. Create new file
    match probe_bash(&json!({ "command": "echo x > new.txt" }), dir.path(), &env, None).await {
        SandboxProbe::Completed(obs) => {
            assert!(!obs.is_read_only());
            assert_eq!(
                obs.writes,
                vec![FsChange {
                    path: canon_dir.join("new.txt"),
                    kind: FsChangeKind::Created,
                }]
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert!(!canon_dir.join("new.txt").exists());

    // 2. Modify existing file
    match probe_bash(
        &json!({ "command": "echo extra >> existing.txt" }),
        dir.path(),
        &env,
        None,
    )
    .await
    {
        SandboxProbe::Completed(obs) => {
            assert_eq!(
                obs.writes,
                vec![FsChange {
                    path: existing.clone(),
                    kind: FsChangeKind::Modified,
                }]
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert_eq!(fs::read_to_string(&existing).unwrap(), "original\n");

    // 3. Delete existing file
    match probe_bash(&json!({ "command": "rm delete_me.txt" }), dir.path(), &env, None).await {
        SandboxProbe::Completed(obs) => {
            assert_eq!(
                obs.writes,
                vec![FsChange {
                    path: to_delete.clone(),
                    kind: FsChangeKind::Deleted,
                }]
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert!(to_delete.exists());

    // 4. chmod +x existing file
    match probe_bash(&json!({ "command": "chmod +x script.sh" }), dir.path(), &env, None).await {
        SandboxProbe::Completed(obs) => {
            assert_eq!(
                obs.writes,
                vec![FsChange {
                    path: to_chmod.clone(),
                    kind: FsChangeKind::MetadataChanged,
                }]
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert_eq!(fs::metadata(&to_chmod).unwrap().permissions().mode() & 0o777, 0o644);

    // 5. mkdir sub
    match probe_bash(&json!({ "command": "mkdir sub" }), dir.path(), &env, None).await {
        SandboxProbe::Completed(obs) => {
            assert_eq!(
                obs.writes,
                vec![FsChange {
                    path: canon_dir.join("sub"),
                    kind: FsChangeKind::Created,
                }]
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert!(!canon_dir.join("sub").exists());

    // 6. mv a.txt b.txt
    match probe_bash(&json!({ "command": "mv a.txt b.txt" }), dir.path(), &env, None).await {
        SandboxProbe::Completed(obs) => {
            assert_eq!(
                obs.writes,
                vec![
                    FsChange {
                        path: move_src.clone(),
                        kind: FsChangeKind::Deleted,
                    },
                    FsChange {
                        path: canon_dir.join("b.txt"),
                        kind: FsChangeKind::Created,
                    },
                ]
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert!(move_src.exists());
    assert!(!canon_dir.join("b.txt").exists());

    // 7. Replace directory (opaque dir)
    match probe_bash(
        &json!({ "command": "rm -rf rebuilt_dir && mkdir rebuilt_dir" }),
        dir.path(),
        &env,
        None,
    )
    .await
    {
        SandboxProbe::Completed(obs) => {
            assert_eq!(
                obs.writes,
                vec![FsChange {
                    path: opaque_dir.clone(),
                    kind: FsChangeKind::Modified,
                }]
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert!(opaque_dir.join("inside.txt").exists());

    // 8. Writing to /tmp/...
    let tmp_cmd = format!("echo outside > {}", tmp_target.display());
    match probe_bash(&json!({ "command": tmp_cmd }), dir.path(), &env, None).await {
        SandboxProbe::Completed(obs) => {
            assert!(!obs.is_read_only());
            assert!(
                obs.writes.contains(&FsChange {
                    path: tmp_target.clone(),
                    kind: FsChangeKind::Created,
                }),
                "writes={:?}",
                obs.writes
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert!(!tmp_target.exists());

    // 9. chmod 000 directory created in sandbox is inspected and cleaned up cleanly.
    match probe_bash(
        &json!({ "command": "mkdir locked && echo secret > locked/f.txt && chmod 000 locked" }),
        dir.path(),
        &env,
        None,
    )
    .await
    {
        SandboxProbe::Completed(obs) => {
            assert!(
                obs.writes.contains(&FsChange {
                    path: canon_dir.join("locked"),
                    kind: FsChangeKind::Created,
                }),
                "writes={:?}",
                obs.writes
            );
            assert!(
                obs.writes.contains(&FsChange {
                    path: canon_dir.join("locked/f.txt"),
                    kind: FsChangeKind::Created,
                }),
                "writes={:?}",
                obs.writes
            );
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    assert!(!canon_dir.join("locked").exists());

    // 10. Headless gate blocks writing command and leaves host untouched.
    let blocked = execute_tool_with_gate(
        "bash",
        &json!({ "command": "echo blocked > blocked.txt" }),
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| async { panic!("must not prompt headless") },
    )
    .await;
    assert!(blocked.is_error);
    let msg = blocked.as_text();
    assert!(msg.contains("Blocked bash:"), "{msg}");
    assert!(msg.contains("+ blocked.txt"), "{msg}");
    assert!(!canon_dir.join("blocked.txt").exists());
}

#[tokio::test]
async fn aborting_sandbox_probe_returns_aborted_without_prompting() {
    let _read_guard = ENV_LOCK.read().await;
    if !bwrap_available() {
        return;
    }

    let dir = TempDir::new().unwrap();
    let env = test_env();
    let abort = Arc::new(AtomicBool::new(false));
    let ab_bg = Arc::clone(&abort);
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        ab_bg.store(true, Ordering::Relaxed);
    });

    let res = execute_tool_with_gate(
        "bash",
        &json!({ "command": "sleep 10" }),
        dir.path(),
        &env,
        false,
        true,
        Some(&abort),
        |_| async { panic!("aborted probe must not trigger approval modal") },
    )
    .await;
    assert!(res.is_error);
    assert!(res.as_text().contains("Command aborted"), "{}", res.as_text());
}

#[tokio::test]
async fn sandbox_detects_ro_path_writes_and_network_isolation() {
    let _read_guard = ENV_LOCK.read().await;
    if !bwrap_available() {
        return;
    }

    let dir = TempDir::new().unwrap();
    let env = test_env();

    // 1. Read-only system path write attempt
    match probe_bash(
        &json!({ "command": "touch /etc/chardx_ro_probe_should_fail" }),
        dir.path(),
        &env,
        None,
    )
    .await
    {
        SandboxProbe::Completed(obs) => {
            assert!(obs.ro_write_blocked, "output={}", obs.result.as_text());
            assert!(!obs.is_read_only());
            assert!(obs.format_summary().contains("Read-only file system"));
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    // 2. Network access attempt under --unshare-net
    match probe_bash(
        &json!({ "command": "exec 3<>/dev/tcp/1.1.1.1/80" }),
        dir.path(),
        &env,
        None,
    )
    .await
    {
        SandboxProbe::Completed(obs) => {
            assert!(obs.network_blocked, "output={}", obs.result.as_text());
            assert!(!obs.is_read_only());
            assert!(obs.format_summary().contains("network access"));
        }
        other => panic!("expected Completed, got {other:?}"),
    }
}

#[tokio::test]
async fn interactive_approval_runs_approved_writes_and_skips_denied_or_readonly() {
    let _read_guard = ENV_LOCK.read().await;
    if !bwrap_available() {
        return;
    }

    let dir = TempDir::new().unwrap();
    let env = test_env();
    let target = dir.path().join("approved.txt");

    // 1. Read-only command in interactive mode must NOT prompt.
    let prompted = Arc::new(AtomicBool::new(false));
    let p_flag = Arc::clone(&prompted);
    let ro = execute_tool_with_gate(
        "bash",
        &json!({ "command": "echo no-modal-needed" }),
        dir.path(),
        &env,
        false,
        true,
        None,
        move |_| async move {
            p_flag.store(true, Ordering::SeqCst);
            true
        },
    )
    .await;
    assert!(!ro.is_error);
    assert_eq!(ro.as_text().trim(), "no-modal-needed");
    assert!(!prompted.load(Ordering::SeqCst));

    // 2. Denied writing command prompts with detected changes and leaves host untouched.
    let captured_prompt = Arc::new(Mutex::new(None));
    let cp = Arc::clone(&captured_prompt);
    let denied = execute_tool_with_gate(
        "bash",
        &json!({ "command": "echo hello > approved.txt" }),
        dir.path(),
        &env,
        false,
        true,
        None,
        move |prompt| async move {
            *cp.lock().unwrap() = Some(prompt);
            false
        },
    )
    .await;
    assert!(denied.is_error);
    assert_eq!(denied.as_text(), "User denied bash execution.");
    assert!(!target.exists());
    let prompt = captured_prompt.lock().unwrap().clone().expect("approval prompt");
    assert_eq!(prompt.title, "Approve bash command");
    assert!(prompt.message.contains("$ echo hello > approved.txt"), "{}", prompt.message);
    assert!(prompt.message.contains("+ approved.txt"), "{}", prompt.message);

    // 3. Approved writing command runs on host and creates the file.
    let approved = execute_tool_with_gate(
        "bash",
        &json!({ "command": "echo hello > approved.txt" }),
        dir.path(),
        &env,
        false,
        true,
        None,
        |_| async { true },
    )
    .await;
    assert!(!approved.is_error, "{}", approved.as_text());
    assert_eq!(fs::read_to_string(&target).unwrap().trim(), "hello");
}

struct RecordingScriptedEngine {
    tok: Qwen4Tokenizer,
    scripts: Mutex<VecDeque<Vec<u32>>>,
    prefilled_chunks: Arc<Mutex<Vec<String>>>,
    pos: Mutex<usize>,
}

impl RecordingScriptedEngine {
    fn new(
        tok: Qwen4Tokenizer,
        scripts: Vec<Vec<u32>>,
        prefilled_chunks: Arc<Mutex<Vec<String>>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            tok,
            scripts: Mutex::new(scripts.into_iter().collect()),
            prefilled_chunks,
            pos: Mutex::new(0),
        })
    }
}

impl EngineClient for RecordingScriptedEngine {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            max_ctx: 32768,
            kv_pages: 512,
            chunk: 1024,
            vocab: 248320,
            spec: "mtp".into(),
            images: true,
            model: "scripted".into(),
            raw_info: HashMap::new(),
        }
    }
    fn model_fingerprint(&self) -> &str {
        "sandbox_scripted_01"
    }
    fn prefill(
        &self,
        _slot: usize,
        ids: &[u32],
        _images: &[String],
        _on_progress: Option<&mut dyn FnMut(PrefillProgress)>,
        _abort: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefillResult, EngineError> {
        let decoded = self.tok.decode(ids, false);
        self.prefilled_chunks.lock().unwrap().push(decoded);
        let mut p = self.pos.lock().unwrap();
        *p += ids.len();
        Ok(PrefillResult {
            pos: *p,
            ms: 1.0,
            tps: 1000.0,
        })
    }
    fn decode(
        &self,
        _slot: usize,
        max_new: usize,
        _opts: &DecodeOptions,
        mut on_token: Option<&mut dyn FnMut(u32)>,
        _abort: Option<&Arc<AtomicBool>>,
    ) -> Result<DecodeResult, EngineError> {
        let script = self
            .scripts
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| vec![self.tok.id_think_end(), self.tok.id_im_end()]);
        let emitted: Vec<u32> = script.into_iter().take(max_new).collect();
        for &t in &emitted {
            if let Some(cb) = on_token.as_deref_mut() {
                cb(t);
            }
        }
        *self.pos.lock().unwrap() += emitted.len();
        Ok(DecodeResult {
            made: emitted.len(),
            tokens: emitted,
            finish_reason: "stop".into(),
            decode_ms: 10.0,
            tps: 40.0,
        })
    }
    fn slot_reset(&self, _slot: usize) -> Result<(), EngineError> {
        *self.pos.lock().unwrap() = 0;
        Ok(())
    }
    fn slot_truncate(&self, _slot: usize, new_pos: usize) -> Result<usize, EngineError> {
        *self.pos.lock().unwrap() = new_pos;
        Ok(0)
    }
    fn gdn_save(&self, _slot: usize, path: &Path) -> Result<SaveResult, EngineError> {
        let _ = fs::write(path, b"gdn");
        Ok(SaveResult {
            bytes_written: 3,
            ms: 1.0,
            pages_written: 0,
            total_pages: 0,
        })
    }
    fn gdn_load(&self, _slot: usize, _path: &Path) -> Result<LoadResult, EngineError> {
        Ok(LoadResult {
            pos: 0,
            ms: 1.0,
            pages_loaded: 0,
        })
    }
    fn kv_save(&self, _slot: usize, path: &Path, _from_page: usize) -> Result<SaveResult, EngineError> {
        let _ = fs::write(path, b"kv");
        Ok(SaveResult {
            bytes_written: 2,
            ms: 1.0,
            pages_written: 1,
            total_pages: 1,
        })
    }
    fn kv_load(&self, _slot: usize, _path: &Path, _pages: isize) -> Result<LoadResult, EngineError> {
        Ok(LoadResult {
            pos: 0,
            ms: 1.0,
            pages_loaded: 1,
        })
    }
    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
        Ok(HashMap::new())
    }
    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
        Ok(HashMap::new())
    }
    fn close(&self) {}
}

#[tokio::test]
async fn headless_agent_loop_auto_allows_readonly_bash_and_blocks_writing_bash() {
    let _read_guard = ENV_LOCK.read().await;
    if !bwrap_available() {
        return;
    }

    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let forbidden_file =
        Path::new("/tmp").join(format!("chardx-headless-blocked-{}", Uuid::new_v4().simple()));

    // Turn 1: one read-only bash call (must succeed) + one writing bash call (must be blocked fail-closed).
    let mut t1 = tok.encode_data("checking via bash");
    t1.push(tok.id_think_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(tok.encode_data(
        "\n<function=bash>\n<parameter=command>\necho SANDBOX_RO_OK && head -n 1 Cargo.toml\n</parameter>\n</function>\n",
    ));
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(tok.encode_data(&format!(
        "\n<function=bash>\n<parameter=command>\necho boom > {}\n</parameter>\n</function>\n",
        forbidden_file.display()
    )));
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_im_end());

    // Turn 2: final answer
    let mut t2 = tok.encode_data("done");
    t2.push(tok.id_think_end());
    t2.extend(tok.encode_data("Sandbox check complete."));
    t2.push(tok.id_im_end());

    let prefilled = Arc::new(Mutex::new(Vec::new()));
    let eng = RecordingScriptedEngine::new(tok.clone(), vec![t1, t2], Arc::clone(&prefilled));
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(eng, None, tok, store.clone(), HarnessConfig::default());

    let app = build_router(svc);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let args = ChatArgs {
        url: format!("http://{addr}/v1"),
        model: "qwen4-35b-a3b-compact".into(),
        context_window: 32768,
        max_tokens: 8192,
        thinking: "medium".into(),
        tools: "read,bash,edit,write".into(),
        allow_unconfirmed_writes: false,
        print: Some("run sandboxed bash".into()),
        append_system_prompt: None,
        lease_ttl_s: 60,
        heartbeat_ms: 20000,
    };

    run_headless_print(args, "run sandboxed bash".into())
        .await
        .expect("headless run succeeds");

    // Host filesystem must remain untouched!
    assert!(!forbidden_file.exists(), "writing bash leaked to host!");

    // Verify tool outputs fed back into Turn 2 prefill:
    let all_prefilled = prefilled.lock().unwrap().join("\n");
    assert!(
        all_prefilled.contains("SANDBOX_RO_OK"),
        "expected read-only bash output in Turn 2 prefill: {all_prefilled}"
    );
    assert!(
        all_prefilled.contains("[package]"),
        "expected Cargo.toml first line in Turn 2 prefill: {all_prefilled}"
    );
    assert!(
        all_prefilled.contains("Blocked bash: Sandbox detected 1 filesystem change(s):"),
        "expected blocked writing bash notice in Turn 2 prefill: {all_prefilled}"
    );

    srv.abort();
    store.close();
}
