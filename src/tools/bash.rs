use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use uuid::Uuid;

use crate::tools::truncate::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, TruncatedBy, format_size, truncate_tail,
};
use crate::tools::{SessionToolEnv, ToolExecResult};

const MAX_TIMEOUT_SECS: f64 = 2_147_483.647;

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
    let hex = Uuid::new_v4().simple().to_string();
    let path = std::env::temp_dir().join(format!("pi-bash-{}.log", &hex[..16]));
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
    }
}

pub(crate) async fn run_command_captured(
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

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let err_str = e.to_string();
            return CapturedCommand {
                result: ToolExecResult::err(format!("Failed to spawn {spawn_label}: {err_str}")),
                raw_output: Vec::new(),
                exit_code: None,
                aborted: false,
                timed_out: false,
                spawn_error: Some(err_str),
            };
        }
    };

    let pid = child.id();
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();

    let combined = Arc::new(tokio::sync::Mutex::new(Vec::<u8>::new()));
    let c1 = Arc::clone(&combined);
    let t_out = tokio::spawn(async move {
        let mut buf = [0u8; 8192];
        loop {
            match stdout.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    c1.lock().await.extend_from_slice(&buf[..n]);
                }
            }
        }
    });
    let c2 = Arc::clone(&combined);
    let t_err = tokio::spawn(async move {
        let mut buf = [0u8; 8192];
        loop {
            match stderr.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    c2.lock().await.extend_from_slice(&buf[..n]);
                }
            }
        }
    });

    let t0 = Instant::now();
    let deadline = timeout_secs.map(|s| t0 + Duration::from_secs_f64(s));
    let mut timed_out = false;
    let mut aborted = false;
    let mut exit_status: Option<std::process::ExitStatus> = None;

    loop {
        if let Some(ab) = abort
            && ab.load(Ordering::Relaxed)
        {
            aborted = true;
            if let Some(p) = pid {
                kill_process_group(p);
            }
            let _ = child.kill().await;
            break;
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            timed_out = true;
            if let Some(p) = pid {
                kill_process_group(p);
            }
            let _ = child.kill().await;
            break;
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                exit_status = Some(st);
                break;
            }
            Ok(None) => tokio::time::sleep(Duration::from_millis(25)).await,
            Err(_) => break,
        }
    }

    let _ = tokio::time::timeout(Duration::from_millis(500), t_out).await;
    let _ = tokio::time::timeout(Duration::from_millis(500), t_err).await;
    let raw = combined.lock().await.clone();
    let raw_text = String::from_utf8_lossy(&raw);
    let trunc = truncate_tail(&raw_text, DEFAULT_MAX_LINES, DEFAULT_MAX_BYTES);

    let mut output_text = if trunc.content.is_empty() {
        "(no output)".to_string()
    } else {
        trunc.content.clone()
    };

    if trunc.truncated {
        let full_output = match save_temp_output(&raw) {
            Ok(p) => format!("Full output: {p}"),
            Err(e) => format!("Could not save the full output: {e}"),
        };
        let start_line = trunc.total_lines.saturating_sub(trunc.output_lines) + 1;
        let end_line = trunc.total_lines;
        let notice = if trunc.last_line_partial {
            let last_line_bytes = raw_text
                .strip_suffix('\n')
                .unwrap_or(&raw_text)
                .rsplit('\n')
                .next()
                .map(|l| l.len())
                .unwrap_or(0);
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

pub async fn execute(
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

    run_command_captured(cmd, validated.timeout_secs, abort, "bash")
        .await
        .result
}

/// User `!cmd` / `!!cmd` helper matching PI_SPEC Section 6.2 (strips ANSI + CR, supports abort).
pub async fn run_user_bang_command(
    command: &str,
    cwd: &Path,
    session_env: &SessionToolEnv,
    abort: Option<&Arc<AtomicBool>>,
) -> (String, Option<i32>, bool) {
    let res = execute(&json!({ "command": command }), cwd, session_env, abort).await;
    let raw = res.as_text();
    let cleaned = strip_ansi_and_control(&raw);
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

fn strip_ansi_and_control(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for ch in chars.by_ref() {
                    if ('@'..='~').contains(&ch) {
                        break;
                    }
                }
                continue;
            }
            continue;
        }
        if c == '\r' {
            continue;
        }
        let cp = c as u32;
        if (cp <= 0x08)
            || cp == 0x0B
            || cp == 0x0C
            || (0x0E..=0x1F).contains(&cp)
            || (0xFFF9..=0xFFFB).contains(&cp)
        {
            continue;
        }
        out.push(c);
    }
    out
}
