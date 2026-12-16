use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::tools::truncate::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, TruncatedBy, format_size, truncate_tail,
};
use crate::tools::{SessionToolEnv, ToolExecResult};

const MAX_TIMEOUT_SECS: f64 = 2_147_483.647;
const MAX_CAPTURE_BYTES: usize = 16 * 1024 * 1024;

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "name": "bash",
        "description": "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last 2000 lines or 50KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.",
        "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute"
                },
                "timeout": {
                    "type": "number",
                    "description": "Timeout in seconds (optional, no default timeout)"
                }
            }
        }
    })
}

pub(crate) fn find_shell() -> &'static str {
    if Path::new("/bin/bash").is_file() {
        "/bin/bash"
    } else {
        "bash"
    }
}

pub(crate) struct ValidatedBashArgs {
    pub command: String,
    pub timeout_secs: Option<f64>,
}

pub(crate) fn validate_bash_args(
    args: &Value,
    cwd: &Path,
) -> Result<ValidatedBashArgs, ToolExecResult> {
    let Some(command) = args.get("command").and_then(|v| v.as_str()) else {
        return Err(ToolExecResult::err(
            "Validation failed for tool \"bash\":\n  - command: must be string",
        ));
    };

    let timeout_secs: Option<f64> = match args.get("timeout") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(t) if !t.is_finite() || t <= 0.0 => {
                return Err(ToolExecResult::err(
                    "Invalid timeout: must be a finite number of seconds",
                ));
            }
            Some(t) if t > MAX_TIMEOUT_SECS => {
                return Err(ToolExecResult::err(
                    "Invalid timeout: maximum is 2147483.647 seconds",
                ));
            }
            Some(t) => Some(t),
            None => {
                return Err(ToolExecResult::err(
                    "Invalid timeout: must be a finite number of seconds",
                ));
            }
        },
    };

    if !cwd.is_dir() {
        return Err(ToolExecResult::err(format!(
            "Working directory does not exist: {}\nCannot execute bash commands.",
            cwd.display()
        )));
    }

    Ok(ValidatedBashArgs {
        command: command.to_string(),
        timeout_secs,
    })
}

pub(crate) fn configure_bash_env(cmd: &mut Command, session_env: &SessionToolEnv) {
    // Prepend ~/.pi/agent/bin to PATH if present.
    if let Ok(home) = std::env::var("HOME") {
        let pi_bin = format!("{home}/.pi/agent/bin");
        let cur_path = std::env::var("PATH").unwrap_or_default();
        if !cur_path.split(':').any(|p| p == pi_bin) {
            let next_path = if cur_path.is_empty() {
                pi_bin
            } else {
                format!("{pi_bin}:{cur_path}")
            };
            cmd.env("PATH", next_path);
        }
    }

    // Session env vars (always strip first, then set when exposed)
    for k in [
        "PI_SESSION_ID",
        "PI_SESSION_FILE",
        "PI_PROVIDER",
        "PI_MODEL",
        "PI_REASONING_LEVEL",
    ] {
        cmd.env_remove(k);
    }
    cmd.env("PI_SESSION_ID", &session_env.session_id)
        .env("PI_PROVIDER", &session_env.provider)
        .env("PI_MODEL", &session_env.model)
        .env("PI_REASONING_LEVEL", &session_env.reasoning_level);
}

pub(crate) struct CapturedCommand {
    pub result: ToolExecResult,
    pub raw_output: Vec<u8>,
    pub exit_code: Option<i32>,
    pub aborted: bool,
    pub timed_out: bool,
    pub spawn_error: Option<String>,
}

fn save_temp_output(raw: &[u8]) -> Result<String, String> {
    let hex = crate::util::rand_hex(8);
    let path = std::env::temp_dir().join(format!("pi-bash-{hex}.log"));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .map_err(|e| e.to_string())?;
    f.write_all(raw).map_err(|e| e.to_string())?;
    Ok(path.to_string_lossy().into_owned())
}

fn kill_process_group(pid: u32) {
    #[cfg(unix)]
    unsafe {
        libc::kill(-(pid as i32), libc::SIGKILL);
        libc::kill(pid as i32, libc::SIGKILL);
    }
}

fn append_capped(dst: &mut Vec<u8>, chunk: &[u8], overflow: &AtomicBool) {
    if dst.len().saturating_add(chunk.len()) > MAX_CAPTURE_BYTES {
        overflow.store(true, Ordering::Relaxed);
        if chunk.len() >= MAX_CAPTURE_BYTES {
            dst.clear();
            dst.extend_from_slice(&chunk[chunk.len() - MAX_CAPTURE_BYTES..]);
            return;
        }
        let drop_n = dst
            .len()
            .saturating_add(chunk.len())
            .saturating_sub(MAX_CAPTURE_BYTES)
            .max(MAX_CAPTURE_BYTES / 4)
            .min(dst.len());
        dst.drain(..drop_n);
    }
    dst.extend_from_slice(chunk);
}

pub(crate) fn run_command_captured(
    mut cmd: Command,
    timeout_secs: Option<f64>,
    abort: Option<&Arc<AtomicBool>>,
    spawn_label: &str,
) -> CapturedCommand {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let mut child = {
        let mut attempt = 0u32;
        loop {
            match cmd.spawn() {
                Ok(c) => break c,
                Err(e)
                    if (e.kind() == std::io::ErrorKind::ExecutableFileBusy
                        || e.raw_os_error() == Some(libc::ETXTBSY))
                        && attempt < 8 =>
                {
                    attempt += 1;
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) => {
                    let err_str = e.to_string();
                    return CapturedCommand {
                        result: ToolExecResult::err(format!(
                            "Failed to spawn {spawn_label}: {err_str}"
                        )),
                        raw_output: Vec::new(),
                        exit_code: None,
                        aborted: false,
                        timed_out: false,
                        spawn_error: Some(err_str),
                    };
                }
            }
        }
    };

    let pid = child.id();
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();

    let combined = Arc::new(Mutex::new(Vec::<u8>::new()));
    let capture_overflowed = Arc::new(AtomicBool::new(false));
    let readers_done = Arc::new((Mutex::new(0u8), Condvar::new()));

    let c1 = Arc::clone(&combined);
    let ov1 = Arc::clone(&capture_overflowed);
    let rd1 = Arc::clone(&readers_done);
    let t_out = thread::Builder::new()
        .name("chardx-cmd-stdout".to_string())
        .spawn(move || {
            let mut buf = [0u8; 8192];
            loop {
                match stdout.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let mut guard = c1.lock().unwrap_or_else(|e| e.into_inner());
                        append_capped(&mut guard, &buf[..n], &ov1);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            let (lock, cv) = &*rd1;
            let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
            *count += 1;
            cv.notify_all();
        })
        .ok();

    let c2 = Arc::clone(&combined);
    let ov2 = Arc::clone(&capture_overflowed);
    let rd2 = Arc::clone(&readers_done);
    let t_err = thread::Builder::new()
        .name("chardx-cmd-stderr".to_string())
        .spawn(move || {
            let mut buf = [0u8; 8192];
            loop {
                match stderr.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let mut guard = c2.lock().unwrap_or_else(|e| e.into_inner());
                        append_capped(&mut guard, &buf[..n], &ov2);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            let (lock, cv) = &*rd2;
            let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
            *count += 1;
            cv.notify_all();
        })
        .ok();

    let wait_state: Arc<(Mutex<Option<std::io::Result<ExitStatus>>>, Condvar)> =
        Arc::new((Mutex::new(None), Condvar::new()));
    let ws_bg = Arc::clone(&wait_state);
    let waiter = thread::Builder::new()
        .name("chardx-cmd-wait".to_string())
        .spawn(move || {
            let res = child.wait();
            let (lock, cv) = &*ws_bg;
            let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
            *slot = Some(res);
            cv.notify_all();
        })
        .ok();

    let t0 = Instant::now();
    let deadline = timeout_secs.map(|s| t0 + Duration::from_secs_f64(s));
    let mut timed_out = false;
    let mut aborted = false;
    let mut exit_status: Option<ExitStatus> = None;

    if waiter.is_some() {
        let (lock, cv) = &*wait_state;
        let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(res) = slot.take() {
                if let Ok(st) = res {
                    exit_status = Some(st);
                }
                break;
            }
            if abort.is_some_and(|ab| ab.load(Ordering::Acquire)) {
                aborted = true;
                break;
            }
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                timed_out = true;
                break;
            }
            let wait_for = match (deadline, abort.is_some()) {
                (Some(dl), true) => dl
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(25)),
                (Some(dl), false) => dl.saturating_duration_since(Instant::now()),
                (None, true) => Duration::from_millis(25),
                (None, false) => {
                    slot = cv.wait(slot).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
            };
            if wait_for.is_zero() {
                continue;
            }
            let (next, _) = cv
                .wait_timeout(slot, wait_for)
                .unwrap_or_else(|e| e.into_inner());
            slot = next;
        }
    } else {
        kill_process_group(pid);
    }

    if timed_out || aborted {
        kill_process_group(pid);
        // Reap killed child promptly to avoid zombies
        let reap_dl = Instant::now() + Duration::from_millis(500);
        let (lock, cv) = &*wait_state;
        let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        while slot.is_none() {
            let Some(rem) = reap_dl.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, res) = cv.wait_timeout(slot, rem).unwrap_or_else(|e| e.into_inner());
            slot = next;
            if res.timed_out() {
                break;
            }
        }
        if slot.is_some()
            && let Some(h) = waiter
        {
            let _ = h.join();
        }
    } else if let Some(h) = waiter {
        let _ = h.join();
    }

    // Wait up to 500ms for stdout/stderr reader threads to drain EOF after child exit
    let expected_readers = u8::from(t_out.is_some()) + u8::from(t_err.is_some());
    let reader_dl = Instant::now() + Duration::from_millis(500);
    let both_done = {
        let (lock, cv) = &*readers_done;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *count < expected_readers {
            let Some(rem) = reader_dl.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, res) = cv.wait_timeout(count, rem).unwrap_or_else(|e| e.into_inner());
            count = next;
            if res.timed_out() {
                break;
            }
        }
        *count >= expected_readers
    };
    if both_done {
        if let Some(h) = t_out {
            let _ = h.join();
        }
        if let Some(h) = t_err {
            let _ = h.join();
        }
    }

    let raw = std::mem::take(&mut *combined.lock().unwrap_or_else(|e| e.into_inner()));
    let overflowed = capture_overflowed.load(Ordering::Relaxed);
    let raw_text = String::from_utf8_lossy(&raw);
    let trunc = truncate_tail(&raw_text, DEFAULT_MAX_LINES, DEFAULT_MAX_BYTES);

    let mut output_text = if trunc.content.is_empty() {
        "(no output)".to_string()
    } else {
        trunc.content.clone()
    };

    if trunc.truncated || overflowed {
        let last_line_bytes = if trunc.last_line_partial {
            raw_text
                .strip_suffix('\n')
                .unwrap_or(&raw_text)
                .rsplit('\n')
                .next()
                .map(|l| l.len())
                .unwrap_or(0)
        } else {
            0
        };
        drop(raw_text);
        let save_res = save_temp_output(&raw);
        let full_output = match save_res {
            Ok(p) => {
                if overflowed {
                    format!(
                        "Recent 16MB tail saved to: {p} (earlier output exceeded 16MB capture cap)"
                    )
                } else {
                    format!("Full output: {p}")
                }
            }
            Err(e) => format!("Could not save the full output: {e}"),
        };
        let start_line = trunc.total_lines.saturating_sub(trunc.output_lines) + 1;
        let end_line = trunc.total_lines;
        let notice = if trunc.last_line_partial {
            format!(
                "[Showing last {} of line {start_line} (line is {}). {full_output}]",
                format_size(trunc.output_bytes),
                format_size(last_line_bytes)
            )
        } else if trunc.truncated_by == TruncatedBy::Lines {
            format!(
                "[Showing lines {start_line}-{end_line} of {}. {full_output}]",
                trunc.total_lines
            )
        } else {
            format!(
                "[Showing lines {start_line}-{end_line} of {} (50.0KB limit). {full_output}]",
                trunc.total_lines
            )
        };
        output_text.push_str("\n\n");
        output_text.push_str(&notice);
    }

    if aborted {
        let prefix = if trunc.content.is_empty() {
            String::new()
        } else {
            format!("{output_text}\n\n")
        };
        return CapturedCommand {
            result: ToolExecResult::err(format!("{prefix}Command aborted")),
            raw_output: raw,
            exit_code: None,
            aborted: true,
            timed_out: false,
            spawn_error: None,
        };
    }

    if timed_out {
        let t = timeout_secs.unwrap_or(0.0);
        let prefix = if trunc.content.is_empty() {
            String::new()
        } else {
            format!("{output_text}\n\n")
        };
        return CapturedCommand {
            result: ToolExecResult::err(format!("{prefix}Command timed out after {t} seconds")),
            raw_output: raw,
            exit_code: None,
            aborted: false,
            timed_out: true,
            spawn_error: None,
        };
    }

    let Some(status) = exit_status else {
        return CapturedCommand {
            result: ToolExecResult::err(format!(
                "{output_text}\n\nCommand terminated without an exit code"
            )),
            raw_output: raw,
            exit_code: None,
            aborted: false,
            timed_out: false,
            spawn_error: None,
        };
    };

    let code = status
        .code()
        .or_else(|| status.signal().map(|sig| 128 + sig))
        .unwrap_or(1);

    let result = if code == 0 {
        ToolExecResult::ok_text(output_text)
    } else {
        ToolExecResult::err(format!("{output_text}\n\nCommand exited with code {code}"))
    };

    CapturedCommand {
        result,
        raw_output: raw,
        exit_code: Some(code),
        aborted: false,
        timed_out: false,
        spawn_error: None,
    }
}

pub fn execute(
    args: &Value,
    cwd: &Path,
    session_env: &SessionToolEnv,
    abort: Option<&Arc<AtomicBool>>,
) -> ToolExecResult {
    let validated = match validate_bash_args(args, cwd) {
        Ok(v) => v,
        Err(err) => return err,
    };

    let shell = find_shell();
    let mut cmd = Command::new(shell);
    cmd.arg("-c").arg(&validated.command).current_dir(cwd);
    configure_bash_env(&mut cmd, session_env);

    run_command_captured(cmd, validated.timeout_secs, abort, "bash").result
}

/// User `!cmd` / `!!cmd` helper matching PI_SPEC Section 6.2 (strips ANSI/OSC + CR + expands tabs, supports abort).
pub fn run_user_bang_command(
    command: &str,
    cwd: &Path,
    session_env: &SessionToolEnv,
    abort: Option<&Arc<AtomicBool>>,
) -> (String, Option<i32>, bool) {
    let res = execute(&json!({ "command": command }), cwd, session_env, abort);
    let raw = res.as_text();
    let cleaned = crate::util::sanitize_for_tui(&raw);
    let is_err = res.is_error;
    let code = if !is_err {
        Some(0)
    } else {
        cleaned
            .rsplit_once("Command exited with code ")
            .and_then(|(_, tail)| tail.trim().parse::<i32>().ok())
    };
    (cleaned, code, is_err)
}
