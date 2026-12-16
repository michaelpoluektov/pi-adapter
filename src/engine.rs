use std::collections::{HashMap, VecDeque};
use std::fmt::{self, Write as _};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::util::percent_encode_path;

pub fn pct_encode_path(p: &Path) -> String {
    percent_encode_path(&p.to_string_lossy())
}

#[derive(Debug, Clone)]
pub struct EngineError {
    pub message: String,
    pub code: String,
}

impl EngineError {
    pub fn new(message: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: code.into(),
        }
    }

    pub fn generic(message: impl Into<String>) -> Self {
        Self::new(message, "engine_error")
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub max_ctx: usize,
    pub kv_pages: usize,
    pub spec: String,
    pub images: bool,
    pub model: String,
}

impl Default for EngineInfo {
    fn default() -> Self {
        Self {
            max_ctx: 8192,
            kv_pages: 0,
            spec: "off".to_string(),
            images: false,
            model: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PrefillProgress {
    pub done: usize,
    pub total: usize,
    pub tps: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct PrefillResult {
    pub pos: usize,
    pub ms: f64,
    pub tps: f64,
}

#[derive(Debug, Clone)]
pub struct DecodeOptions {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub min_p: f64,
    pub seed: u64,
    pub spec: i32,
    pub stop_ids: Vec<u32>,
    /// Optional phase-dependent temperature outside `<think>...</think>` (`None` disables switching).
    pub post_temp: Option<f64>,
    pub think_start_id: Option<u32>,
    pub think_end_id: Option<u32>,
    pub in_think: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 20,
            min_p: 0.0,
            seed: 0,
            spec: -1,
            stop_ids: Vec::new(),
            post_temp: None,
            think_start_id: None,
            think_end_id: None,
            in_think: false,
        }
    }
}

pub fn format_decode_cmd(slot: usize, max_new: usize, opts: &DecodeOptions) -> String {
    let mut parts = vec![
        "DECODE".to_string(),
        slot.to_string(),
        max_new.max(1).to_string(),
        format!("temp={:.6}", opts.temperature),
        format!("top_p={:.6}", opts.top_p),
        format!("top_k={}", opts.top_k),
        format!("min_p={:.6}", opts.min_p),
    ];
    if let Some(post_temp) = opts.post_temp
        && post_temp >= 0.0
    {
        parts.push(format!("post_temp={post_temp:.6}"));
        if let Some(ts) = opts.think_start_id {
            parts.push(format!("think_start_id={ts}"));
        }
        if let Some(te) = opts.think_end_id {
            parts.push(format!("think_end_id={te}"));
        }
        parts.push(format!("in_think={}", usize::from(opts.in_think)));
    }
    if opts.seed != 0 {
        parts.push(format!("seed={}", opts.seed));
    }
    if opts.spec == 0 || opts.spec == 1 {
        parts.push(format!("spec={}", opts.spec));
    }
    if !opts.stop_ids.is_empty() {
        let s = opts
            .stop_ids
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        parts.push(format!("stop={s}"));
    }
    parts.join(" ")
}

#[derive(Debug, Clone)]
pub struct DecodeResult {
    pub tokens: Vec<u32>,
    pub finish_reason: String, // "stop" | "length" | "cancel" | "oom" | "nonfinite"
    pub decode_ms: f64,
    pub tps: f64,
}

/// Progress update emitted during engine weight loading (`LOAD_PROGRESS <stage> <done> <total>`).
#[derive(Debug, Clone)]
pub struct LoadProgressUpdate {
    pub stage: String,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub exact: bool,
}

pub trait EngineClient: Send + Sync {
    fn info(&self) -> EngineInfo;
    fn model_fingerprint(&self) -> &str;

    fn prefill(
        &self,
        slot: usize,
        ids: &[u32],
        images: &[String],
        on_progress: Option<&mut dyn FnMut(PrefillProgress)>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefillResult, EngineError>;

    fn decode(
        &self,
        slot: usize,
        max_new: usize,
        opts: &DecodeOptions,
        on_token: Option<&mut dyn FnMut(u32)>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<DecodeResult, EngineError>;

    fn slot_reset(&self, slot: usize) -> Result<(), EngineError>;
    fn gdn_save(&self, slot: usize, path: &Path) -> Result<(), EngineError>;
    fn gdn_load(&self, slot: usize, path: &Path) -> Result<(), EngineError>;
    /// Saves KV pages starting at `from_page`, returning the total saved page count.
    fn kv_save(&self, slot: usize, path: &Path, from_page: usize) -> Result<usize, EngineError>;
    fn kv_load(&self, slot: usize, path: &Path, pages: isize) -> Result<(), EngineError>;
    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError>;
    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError>;
    fn is_alive(&self) -> bool {
        true
    }
    fn close(&self);
}

/// Engine built-in defaults mirrored only for pre-spawn RAM estimation,
/// cache fingerprinting, and lazy status metadata prior to `READY`.
/// None of these values are passed on the CLI unless explicitly overridden.
pub const ENGINE_DEFAULT_POOL_MIB: usize = 18432;
pub const ENGINE_DEFAULT_MAX_CTX: usize = 32768;
pub const ENGINE_DEFAULT_KV_FORMAT: &str = "int8";

#[derive(Debug, Clone)]
pub struct EngineLaunchConfig {
    pub engine_bin: String,
    pub model_path: PathBuf,
    pub ple_path: Option<PathBuf>,
    pub ple_io: Option<String>,
    pub embed_io: Option<String>,
    pub mtp_path: Option<PathBuf>,
    pub vision_path: Option<PathBuf>,
    pub pool_mib: Option<usize>,
    pub kv_format: Option<String>,
    pub max_ctx: Option<usize>,
    pub chunk: Option<usize>,
    pub lookup: Option<usize>,
    pub mtp_tree: Option<bool>,
    pub mtp_max_n: Option<usize>,
    pub mtp_expert_model: Option<String>,
    pub mtp_screen: Option<bool>,
    pub extra_args: Vec<String>,
    pub env: HashMap<String, String>,
}

impl EngineLaunchConfig {
    pub fn new(engine_bin: impl Into<String>, model_path: impl Into<PathBuf>) -> Self {
        Self {
            engine_bin: engine_bin.into(),
            model_path: model_path.into(),
            ple_path: None,
            ple_io: None,
            embed_io: None,
            mtp_path: None,
            vision_path: None,
            pool_mib: None,
            kv_format: None,
            max_ctx: None,
            chunk: None,
            lookup: None,
            mtp_tree: None,
            mtp_max_n: None,
            mtp_expert_model: None,
            mtp_screen: None,
            extra_args: Vec::new(),
            env: HashMap::new(),
        }
    }

    pub fn build_argv(&self) -> Vec<String> {
        let mut cmd = vec![
            self.engine_bin.clone(),
            "--model".to_string(),
            self.model_path.to_string_lossy().into_owned(),
            "--serve".to_string(),
        ];
        if let Some(pool_mib) = self.pool_mib {
            cmd.extend(["--pool-mib".to_string(), pool_mib.to_string()]);
        }
        if let Some(kv) = &self.kv_format {
            cmd.extend(["--kv".to_string(), kv.clone()]);
        }
        if let Some(max_ctx) = self.max_ctx {
            cmd.extend(["--max-ctx".to_string(), max_ctx.to_string()]);
        }
        if let Some(chunk) = self.chunk {
            cmd.extend(["--chunk".to_string(), chunk.to_string()]);
        }
        if let Some(embed_io) = &self.embed_io {
            cmd.extend(["--embed-io".to_string(), embed_io.clone()]);
        }
        if let Some(ple) = &self.ple_path {
            cmd.extend([
                "--ple-gguf".to_string(),
                ple.to_string_lossy().into_owned(),
            ]);
            if let Some(ple_io) = &self.ple_io {
                cmd.extend(["--ple-io".to_string(), ple_io.clone()]);
            }
        }
        if let Some(mtp) = &self.mtp_path {
            cmd.extend(["--mtp".to_string(), mtp.to_string_lossy().into_owned()]);
            if let Some(tree) = self.mtp_tree {
                cmd.push(if tree { "--mtp-tree" } else { "--no-mtp-tree" }.to_string());
            }
            if let Some(max_n) = self.mtp_max_n {
                cmd.extend(["--mtp-max-n".to_string(), max_n.to_string()]);
            }
            if let Some(em) = &self.mtp_expert_model {
                cmd.extend(["--mtp-expert-model".to_string(), em.clone()]);
            }
            if let Some(screen) = self.mtp_screen {
                cmd.push(if screen { "--mtp-screen" } else { "--no-mtp-screen" }.to_string());
            }
        }
        if let Some(lookup) = self.lookup {
            cmd.extend(["--lookup".to_string(), lookup.to_string()]);
        }
        if let Some(vision) = &self.vision_path {
            cmd.extend([
                "--vision".to_string(),
                vision.to_string_lossy().into_owned(),
            ]);
        }
        cmd.extend(self.extra_args.iter().cloned());
        cmd
    }

    pub fn expected_weight_bytes(&self) -> u64 {
        let mut total = 0u64;
        if let Ok(meta) = std::fs::metadata(&self.model_path) {
            let mut mbytes = meta.len();
            let embed_on_disk =
                matches!(self.embed_io.as_deref(), None | Some("auto") | Some("disk"))
                    && self.pool_mib != Some(0);
            if embed_on_disk {
                mbytes = mbytes.saturating_sub(656 * 1024 * 1024);
            }
            total = total.saturating_add(mbytes);
        }
        if let Some(mtp) = &self.mtp_path
            && let Ok(meta) = std::fs::metadata(mtp)
        {
            total = total.saturating_add(meta.len());
        }
        total
    }

    /// Effective `--parallel` batch slot count parsed from `extra_args` (defaults to `1`).
    pub fn parallel_slots(&self) -> usize {
        let mut slots = 1usize;
        let mut i = 0;
        while i < self.extra_args.len() {
            let arg = &self.extra_args[i];
            if arg == "--parallel" {
                if let Some(val) = self
                    .extra_args
                    .get(i + 1)
                    .and_then(|s| s.parse::<isize>().ok())
                {
                    slots = val.max(1) as usize;
                    i += 2;
                    continue;
                }
            } else if let Some(val) = arg
                .strip_prefix("--parallel=")
                .and_then(|s| s.parse::<isize>().ok())
            {
                slots = val.max(1) as usize;
            }
            i += 1;
        }
        slots
    }

    /// Stable 16-hex-char fingerprint invalidating disk KV/GDN cache if model or KV format changes.
    pub fn fingerprint(&self) -> String {
        let mut h = Sha256::new();
        h.update(
            self.kv_format
                .as_deref()
                .unwrap_or(ENGINE_DEFAULT_KV_FORMAT)
                .as_bytes(),
        );
        if let Some(name) = self.model_path.file_name().and_then(|s| s.to_str()) {
            h.update(name.as_bytes());
        }
        match std::fs::metadata(&self.model_path) {
            Ok(meta) => {
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                h.update(format!("{}:{mtime}", meta.len()).as_bytes());
                if let Ok(mut f) = std::fs::File::open(&self.model_path) {
                    let mut buf = vec![0u8; 65536];
                    if let Ok(n) = f.read(&mut buf) {
                        h.update(&buf[..n]);
                    }
                }
            }
            Err(_) => h.update(self.model_path.to_string_lossy().as_bytes()),
        }
        h.finalize()
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

pub fn parse_kv_pairs(parts: &[&str]) -> HashMap<String, String> {
    parts
        .iter()
        .filter_map(|w| w.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// Parse `LOAD_PROGRESS <stage> <done_bytes> <total_bytes>`.
pub fn parse_load_progress_line(line: &str) -> Option<LoadProgressUpdate> {
    let rest = line.strip_prefix("LOAD_PROGRESS ")?;
    let mut it = rest.split_whitespace();
    let stage = it.next()?.to_string();
    let done_bytes = it.next()?.parse::<u64>().ok()?;
    let total_bytes = it.next()?.parse::<u64>().ok()?;
    Some(LoadProgressUpdate {
        stage,
        done_bytes,
        total_bytes,
        exact: true,
    })
}

fn infer_stderr_stage(line: &str) -> Option<&'static str> {
    if line.starts_with("model ") {
        Some("trunk")
    } else if line.contains("mixers state arena") {
        Some("experts")
    } else if line.starts_with("experts:") {
        Some("pack")
    } else if line.contains(", packed S8 ") {
        Some("mtp")
    } else {
        None
    }
}

struct AbortWatcherGuard {
    done: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<thread::JoinHandle<()>>,
}

impl AbortWatcherGuard {
    fn start(
        stdin: &Arc<Mutex<Option<BufWriter<ChildStdin>>>>,
        slot: usize,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Option<Self> {
        let abort = Arc::clone(abort?);
        let stdin = Arc::clone(stdin);
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done_bg = Arc::clone(&done);
        let handle = thread::spawn(move || {
            let (lock, cv) = &*done_bg;
            let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*finished {
                if abort.load(Ordering::Relaxed) {
                    drop(finished);
                    let mut guard = stdin.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(writer) = guard.as_mut() {
                        let _ = writeln!(writer, "STOP {slot}");
                        let _ = writer.flush();
                    }
                    return;
                }
                let (guard, _) = cv
                    .wait_timeout(finished, Duration::from_millis(20))
                    .unwrap_or_else(|e| e.into_inner());
                finished = guard;
            }
        });
        Some(Self {
            done,
            handle: Some(handle),
        })
    }
}

impl Drop for AbortWatcherGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.done;
        {
            let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
            *finished = true;
            cv.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct SubprocessIo {
    stdout_rx: mpsc::Receiver<Result<String, String>>,
}

pub struct SubprocessEngine {
    info: EngineInfo,
    model_fingerprint: String,
    io: Mutex<SubprocessIo>,
    child: Mutex<Option<Child>>,
    stdin: Arc<Mutex<Option<BufWriter<ChildStdin>>>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

impl SubprocessEngine {
    pub fn spawn(
        cfg: &EngineLaunchConfig,
        ready_timeout: Duration,
        on_progress: Option<Arc<dyn Fn(LoadProgressUpdate) + Send + Sync>>,
    ) -> Result<Self, EngineError> {
        let argv = cfg.build_argv();
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        // Do NOT set Linux `PR_SET_PDEATHSIG` here: on Linux, `PDEATHSIG` fires when the
        // spawning OS thread (`task_struct`) exits — not when the parent process exits.
        // Because `EngineManager::ensure_loaded` runs on a per-request worker thread that exits
        // once the HTTP request finishes, `PDEATHSIG` would spuriously SIGTERM a live
        // `qwen4-engine` between turns. Orphan cleanup is already handled by stdin-EOF exit
        // in `qwen4-engine --serve`, `SubprocessEngine::drop()`, and systemd cgroups.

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
                        return Err(EngineError::generic(format!(
                            "Failed to spawn {}: {e}",
                            argv.join(" ")
                        )));
                    }
                }
            }
        };

        let child_stdin = child
            .stdin
            .take()
            .ok_or_else(|| EngineError::generic("Engine child missing stdin"))?;
        let child_stdout = child
            .stdout
            .take()
            .ok_or_else(|| EngineError::generic("Engine child missing stdout"))?;
        let child_stderr = child
            .stderr
            .take()
            .ok_or_else(|| EngineError::generic("Engine child missing stderr"))?;

        let stdin = Arc::new(Mutex::new(Some(BufWriter::new(child_stdin))));
        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(120)));
        let saw_exact_progress = Arc::new(AtomicBool::new(false));
        let expected_total = cfg.expected_weight_bytes();

        // Drain stderr concurrently so the engine never blocks on stderr pipe.
        {
            let tail = Arc::clone(&stderr_tail);
            let prog_cb = on_progress.clone();
            let exact_flag = Arc::clone(&saw_exact_progress);
            thread::Builder::new()
                .name("qwen4-stderr".to_string())
                .spawn(move || {
                    for line in BufReader::new(child_stderr).lines().map_while(Result::ok) {
                        if let Some(cb) = &prog_cb
                            && !exact_flag.load(Ordering::Relaxed)
                            && let Some(stage) = infer_stderr_stage(&line)
                        {
                            cb(LoadProgressUpdate {
                                stage: stage.to_string(),
                                done_bytes: 0,
                                total_bytes: expected_total,
                                exact: false,
                            });
                        }
                        if let Ok(mut q) = tail.lock() {
                            if q.len() >= 120 {
                                q.pop_front();
                            }
                            q.push_back(line);
                        }
                    }
                })
                .ok();
        }

        // Dedicated stdout line reader thread so we support clean startup timeouts.
        let (tx, rx) = mpsc::channel::<Result<String, String>>();
        thread::Builder::new()
            .name("qwen4-stdout".to_string())
            .spawn(move || {
                let mut reader = BufReader::new(child_stdout);
                let mut buf = String::new();
                loop {
                    buf.clear();
                    match reader.read_line(&mut buf) {
                        Ok(0) => break,
                        Ok(_) => {
                            let line = buf.trim_end_matches(['\r', '\n']).to_string();
                            if tx.send(Ok(line)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e.to_string()));
                            break;
                        }
                    }
                }
            })
            .map_err(|e| EngineError::generic(format!("Failed to spawn stdout reader: {e}")))?;

        let mut engine = Self {
            info: EngineInfo {
                max_ctx: cfg.max_ctx.unwrap_or(ENGINE_DEFAULT_MAX_CTX),
                ..EngineInfo::default()
            },
            model_fingerprint: cfg.fingerprint(),
            io: Mutex::new(SubprocessIo { stdout_rx: rx }),
            child: Mutex::new(Some(child)),
            stdin,
            stderr_tail,
        };

        if let Some(cb) = &on_progress {
            cb(LoadProgressUpdate {
                stage: "init".to_string(),
                done_bytes: 0,
                total_bytes: expected_total,
                exact: false,
            });
        }

        let deadline = Instant::now() + ready_timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                engine.close();
                return Err(EngineError::generic(format!(
                    "Engine timed out waiting for READY ({})",
                    argv.join(" ")
                )));
            }
            let line = match engine.readline_timeout(deadline - now) {
                Ok(l) => l,
                Err(e) => {
                    engine.close();
                    return Err(e);
                }
            };

            if let Some(upd) = parse_load_progress_line(&line) {
                saw_exact_progress.store(true, Ordering::Relaxed);
                if let Some(cb) = &on_progress {
                    cb(upd);
                }
            } else if let Some(rest) = line.strip_prefix("INFO ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                let kv = parse_kv_pairs(&parts);
                if let Some(v) = kv.get("model") {
                    engine.info.model = v.clone();
                }
                if let Some(v) = kv.get("spec") {
                    engine.info.spec = v.clone();
                }
                if let Some(v) = kv.get("images") {
                    engine.info.images = v == "1";
                }
                if let Some(v) = kv.get("kv_pages").and_then(|s| s.parse().ok()) {
                    engine.info.kv_pages = v;
                }
            } else if let Some(rest) = line.strip_prefix("READY ") {
                if let Some(tok) = rest.split_whitespace().next()
                    && let Ok(mc) = tok.parse::<usize>()
                {
                    engine.info.max_ctx = mc;
                }
                if let Some(cb) = &on_progress
                    && !saw_exact_progress.load(Ordering::Relaxed)
                {
                    cb(LoadProgressUpdate {
                        stage: "ready".to_string(),
                        done_bytes: expected_total,
                        total_bytes: expected_total,
                        exact: false,
                    });
                }
                return Ok(engine);
            } else if line.starts_with("ERR ") {
                engine.close();
                return Err(EngineError::generic(format!(
                    "Engine failed during startup: {line}"
                )));
            }
        }
    }

    fn stderr_summary(&self) -> String {
        let Ok(q) = self.stderr_tail.lock() else {
            return "(stderr lock error)".to_string();
        };
        if q.is_empty() {
            return "(no stderr)".to_string();
        }
        let skip = q.len().saturating_sub(15);
        q.iter().skip(skip).cloned().collect::<Vec<_>>().join("\n")
    }

    fn send_line(&self, line: &str) -> Result<(), EngineError> {
        let mut guard = self
            .stdin
            .lock()
            .map_err(|_| EngineError::generic("Engine stdin mutex poisoned"))?;
        let Some(writer) = guard.as_mut() else {
            return Err(EngineError::generic(format!(
                "Engine process not running:\n{}",
                self.stderr_summary()
            )));
        };
        let io_err = |op: &str, e: std::io::Error| {
            EngineError::generic(format!(
                "Engine stdin {op} failed ({e}):\n{}",
                self.stderr_summary()
            ))
        };
        writer
            .write_all(line.as_bytes())
            .map_err(|e| io_err("write", e))?;
        writer.write_all(b"\n").map_err(|e| io_err("newline", e))?;
        writer.flush().map_err(|e| io_err("flush", e))
    }

    fn eof_error(&self) -> EngineError {
        let rc = self.child.lock().ok().and_then(|mut guard| {
            guard
                .as_mut()
                .and_then(|c| c.try_wait().ok().flatten())
                .and_then(|s| s.code())
        });
        EngineError::generic(format!("Engine EOF (rc={rc:?}):\n{}", self.stderr_summary()))
    }

    fn readline_locked(&self, io: &mut SubprocessIo) -> Result<String, EngineError> {
        match io.stdout_rx.recv() {
            Ok(Ok(line)) => Ok(line),
            Ok(Err(e)) => Err(EngineError::generic(format!(
                "Engine stdout read error ({e}):\n{}",
                self.stderr_summary()
            ))),
            Err(_) => Err(self.eof_error()),
        }
    }

    fn readline_timeout(&self, timeout: Duration) -> Result<String, EngineError> {
        let io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        match io.stdout_rx.recv_timeout(timeout) {
            Ok(Ok(line)) => Ok(line),
            Ok(Err(e)) => Err(EngineError::generic(format!(
                "Engine stdout read error ({e}):\n{}",
                self.stderr_summary()
            ))),
            Err(mpsc::RecvTimeoutError::Timeout) => Err(EngineError::generic(format!(
                "Engine timed out waiting for output:\n{}",
                self.stderr_summary()
            ))),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(self.eof_error()),
        }
    }

    fn err_from_line(line: &str) -> EngineError {
        let code = if line.contains("OOM_KV_PAGES") {
            "oom_kv_pages"
        } else {
            "engine_error"
        };
        EngineError::new(line.to_string(), code)
    }

    fn command_expect(&self, cmd: &str, ok_prefix: &str) -> Result<String, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        self.send_line(cmd)?;
        let line = self.readline_locked(&mut io)?;
        if !line.starts_with(ok_prefix) {
            return Err(Self::err_from_line(&line));
        }
        Ok(line)
    }

    fn kv_command(&self, cmd: &str, ok_prefix: &str) -> Result<HashMap<String, String>, EngineError> {
        let line = self.command_expect(cmd, ok_prefix)?;
        let rest = line.strip_prefix(ok_prefix).unwrap_or("");
        let parts: Vec<&str> = rest.split_whitespace().collect();
        Ok(parse_kv_pairs(&parts))
    }
}

impl EngineClient for SubprocessEngine {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn model_fingerprint(&self) -> &str {
        &self.model_fingerprint
    }

    fn prefill(
        &self,
        slot: usize,
        ids: &[u32],
        images: &[String],
        mut on_progress: Option<&mut dyn FnMut(PrefillProgress)>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefillResult, EngineError> {
        if ids.is_empty() {
            return Err(EngineError::generic("PREFILL requires at least 1 token id"));
        }
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;

        let mut cmd = String::with_capacity(32 + images.len() * 64 + ids.len() * 7);
        let _ = write!(&mut cmd, "PREFILL {slot}");
        for img in images {
            let _ = write!(&mut cmd, " image={}", pct_encode_path(Path::new(img)));
        }
        cmd.push(' ');
        for (idx, &tid) in ids.iter().enumerate() {
            if idx > 0 {
                cmd.push(',');
            }
            let _ = write!(&mut cmd, "{tid}");
        }
        self.send_line(&cmd)?;

        let _watcher = AbortWatcherGuard::start(&self.stdin, slot, abort);

        loop {
            let line = self.readline_locked(&mut io)?;
            if let Some(rest) = line.strip_prefix("PP ") {
                // PP <done> <total> <ms> <tps>
                let mut it = rest.split_whitespace();
                if let (Some(s0), Some(s1), Some(s2), Some(s3)) =
                    (it.next(), it.next(), it.next(), it.next())
                    && let (Ok(done), Ok(total), Ok(_ms), Ok(tps)) = (
                        s0.parse::<usize>(),
                        s1.parse::<usize>(),
                        s2.parse::<f64>(),
                        s3.parse::<f64>(),
                    )
                    && let Some(cb) = on_progress.as_deref_mut()
                {
                    cb(PrefillProgress { done, total, tps });
                }
            } else if let Some(rest) = line.strip_prefix("PREFILLED ") {
                // PREFILLED <slot> <pos> <ms> <tps>
                let mut it = rest.split_whitespace();
                if let (Some(_s0), Some(s1), Some(s2), Some(s3)) =
                    (it.next(), it.next(), it.next(), it.next())
                {
                    return Ok(PrefillResult {
                        pos: s1.parse().unwrap_or(0),
                        ms: s2.parse().unwrap_or(0.0),
                        tps: s3.parse().unwrap_or(0.0),
                    });
                }
                return Err(EngineError::generic(format!(
                    "Malformed PREFILLED line: {line}"
                )));
            } else if line.starts_with("DONE ") {
                return Err(EngineError::new("Prefill cancelled", "cancelled"));
            } else if line.starts_with("ERR ") {
                return Err(Self::err_from_line(&line));
            }
        }
    }

    fn decode(
        &self,
        slot: usize,
        max_new: usize,
        opts: &DecodeOptions,
        mut on_token: Option<&mut dyn FnMut(u32)>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<DecodeResult, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;

        let line = format_decode_cmd(slot, max_new, opts);
        self.send_line(&line)?;

        let _watcher = AbortWatcherGuard::start(&self.stdin, slot, abort);

        let mut tokens = Vec::new();
        loop {
            let line = self.readline_locked(&mut io)?;
            if let Some(rest) = line.strip_prefix("T ") {
                if let Some(tid) = rest
                    .split_whitespace()
                    .nth(1)
                    .and_then(|s| s.parse::<u32>().ok())
                {
                    tokens.push(tid);
                    if let Some(cb) = on_token.as_deref_mut() {
                        cb(tid);
                    }
                }
            } else if let Some(rest) = line.strip_prefix("DONE ") {
                // DONE <slot> <made> <decode_ms> <finish>
                let mut it = rest.split_whitespace();
                if let (Some(_s0), Some(s1), Some(s2), Some(s3)) =
                    (it.next(), it.next(), it.next(), it.next())
                {
                    let made = s1.parse::<usize>().unwrap_or(tokens.len());
                    let dec_ms = s2.parse::<f64>().unwrap_or(0.0);
                    let tps = (made as f64) / (dec_ms / 1000.0).max(1e-9);
                    return Ok(DecodeResult {
                        tokens,
                        finish_reason: s3.to_string(),
                        decode_ms: dec_ms,
                        tps,
                    });
                }
                return Err(EngineError::generic(format!("Malformed DONE line: {line}")));
            } else if line.starts_with("ERR ") {
                if line.contains("OOM_KV_PAGES") {
                    // Engine emits DONE ... oom right after ERR OOM_KV_PAGES
                    continue;
                }
                return Err(Self::err_from_line(&line));
            }
        }
    }

    fn slot_reset(&self, slot: usize) -> Result<(), EngineError> {
        self.command_expect(&format!("SLOT_RESET {slot}"), "OK SLOT_RESET")
            .map(|_| ())
    }

    fn gdn_save(&self, slot: usize, path: &Path) -> Result<(), EngineError> {
        self.command_expect(
            &format!("GDN_SAVE {slot} {}", pct_encode_path(path)),
            "OK GDN_SAVE",
        )
        .map(|_| ())
    }

    fn gdn_load(&self, slot: usize, path: &Path) -> Result<(), EngineError> {
        self.command_expect(
            &format!("GDN_LOAD {slot} {}", pct_encode_path(path)),
            "OK GDN_LOAD",
        )
        .map(|_| ())
    }

    fn kv_save(&self, slot: usize, path: &Path, from_page: usize) -> Result<usize, EngineError> {
        let mut cmd = format!("KV_SAVE {slot} {}", pct_encode_path(path));
        if from_page > 0 {
            cmd.push_str(&format!(" from_page={from_page}"));
        }
        // OK KV_SAVE <slot> <written> <total> <bytes> <ms>
        let line = self.command_expect(&cmd, "OK KV_SAVE")?;
        Ok(line
            .split_whitespace()
            .nth(4)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0))
    }

    fn kv_load(&self, slot: usize, path: &Path, pages: isize) -> Result<(), EngineError> {
        let mut cmd = format!("KV_LOAD {slot} {}", pct_encode_path(path));
        if pages > 0 {
            cmd.push_str(&format!(" pages={pages}"));
        }
        self.command_expect(&cmd, "OK KV_LOAD").map(|_| ())
    }

    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
        self.kv_command("MEM_STATS", "MEM ")
    }

    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
        self.kv_command("VISION_STATUS", "VISION ")
    }

    fn is_alive(&self) -> bool {
        let Ok(mut guard) = self.child.lock() else {
            return false;
        };
        let Some(child) = guard.as_mut() else {
            return false;
        };
        matches!(child.try_wait(), Ok(None))
    }

    fn close(&self) {
        if let Ok(mut guard) = self.stdin.lock()
            && let Some(mut writer) = guard.take()
        {
            let _ = writer.write_all(b"QUIT\n");
            let _ = writer.flush();
        }
        let child = self.child.lock().ok().and_then(|mut guard| guard.take());
        if let Some(mut child) = child {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) if Instant::now() < deadline => {
                        thread::sleep(Duration::from_millis(25));
                    }
                    _ => break,
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for SubprocessEngine {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_argv_defaults_delegate_tuning_to_engine() {
        let mut cfg = EngineLaunchConfig::new("qwen4-engine", "/m.strata");
        cfg.ple_path = Some(PathBuf::from("/ple.gguf"));
        cfg.mtp_path = Some(PathBuf::from("/mtp.strata"));
        cfg.vision_path = Some(PathBuf::from("/vision.strata"));
        let argv = cfg.build_argv();
        assert_eq!(
            argv,
            vec![
                "qwen4-engine",
                "--model",
                "/m.strata",
                "--serve",
                "--ple-gguf",
                "/ple.gguf",
                "--mtp",
                "/mtp.strata",
                "--vision",
                "/vision.strata",
            ]
        );
    }

    #[test]
    fn build_argv_forwards_explicit_overrides() {
        let mut cfg = EngineLaunchConfig::new("qwen4-engine", "/m.strata");
        cfg.ple_path = Some(PathBuf::from("/ple.gguf"));
        cfg.ple_io = Some("ram".to_string());
        cfg.embed_io = Some("host".to_string());
        cfg.mtp_path = Some(PathBuf::from("/mtp.strata"));
        cfg.pool_mib = Some(24576);
        cfg.kv_format = Some("fp16".to_string());
        cfg.max_ctx = Some(16384);
        cfg.chunk = Some(512);
        cfg.lookup = Some(0);
        cfg.mtp_tree = Some(true);
        cfg.mtp_max_n = Some(12);
        cfg.mtp_expert_model = Some("tierb".to_string());
        cfg.mtp_screen = Some(false);
        let argv = cfg.build_argv();
        assert!(argv.windows(2).any(|w| w == ["--pool-mib", "24576"]));
        assert!(argv.windows(2).any(|w| w == ["--kv", "fp16"]));
        assert!(argv.windows(2).any(|w| w == ["--max-ctx", "16384"]));
        assert!(argv.windows(2).any(|w| w == ["--chunk", "512"]));
        assert!(argv.windows(2).any(|w| w == ["--embed-io", "host"]));
        assert!(argv.windows(2).any(|w| w == ["--ple-io", "ram"]));
        assert!(argv.windows(2).any(|w| w == ["--lookup", "0"]));
        assert!(argv.iter().any(|a| a == "--mtp-tree"));
        assert!(argv.windows(2).any(|w| w == ["--mtp-max-n", "12"]));
        assert!(argv.windows(2).any(|w| w == ["--mtp-expert-model", "tierb"]));
        assert!(argv.iter().any(|a| a == "--no-mtp-screen"));
    }

    #[test]
    fn format_decode_cmd_emits_phase_temp_only_when_enabled() {
        let base = DecodeOptions {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            ..DecodeOptions::default()
        };
        let cmd_off = format_decode_cmd(0, 128, &base);
        assert!(cmd_off.starts_with("DECODE 0 128 temp=0.700000 top_p=0.800000 top_k=20"));
        assert!(!cmd_off.contains("post_temp="));
        assert!(!cmd_off.contains("think_start_id="));
        assert!(!cmd_off.contains("in_think="));

        let phase = DecodeOptions {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            post_temp: Some(0.3),
            think_start_id: Some(248068),
            think_end_id: Some(248069),
            in_think: true,
            ..DecodeOptions::default()
        };
        let cmd_on = format_decode_cmd(0, 256, &phase);
        assert!(cmd_on.contains("temp=1.000000"));
        assert!(cmd_on.contains("top_p=0.950000"));
        assert!(cmd_on.contains("top_k=20"));
        assert!(cmd_on.contains("post_temp=0.300000"));
        assert!(cmd_on.contains("think_start_id=248068"));
        assert!(cmd_on.contains("think_end_id=248069"));
        assert!(cmd_on.contains("in_think=1"));
    }

    #[test]
    fn expected_weight_bytes_uses_656mib_embed_and_parses_parallel_slots() {
        let tmp = crate::util::TestTempDir::new().unwrap();
        let model = tmp.path().join("Compact-v3.strata");
        let mtp = tmp.path().join("MTP.strata");
        std::fs::File::create(&model)
            .unwrap()
            .set_len(15_262_613_504)
            .unwrap();
        std::fs::File::create(&mtp)
            .unwrap()
            .set_len(375_226_368)
            .unwrap();

        let mut cfg = EngineLaunchConfig::new("qwen4-engine", &model);
        assert_eq!(
            cfg.expected_weight_bytes(),
            15_262_613_504 - 656 * 1024 * 1024
        );
        cfg.mtp_path = Some(mtp);
        assert_eq!(
            cfg.expected_weight_bytes(),
            (15_262_613_504 - 656 * 1024 * 1024) + 375_226_368
        );
        cfg.embed_io = Some("gpu".to_string());
        assert_eq!(cfg.expected_weight_bytes(), 15_262_613_504 + 375_226_368);

        assert_eq!(cfg.parallel_slots(), 1);
        cfg.extra_args = vec!["--parallel".to_string(), "2".to_string()];
        assert_eq!(cfg.parallel_slots(), 2);
        cfg.extra_args = vec!["--parallel=3".to_string()];
        assert_eq!(cfg.parallel_slots(), 3);
        cfg.extra_args = vec!["--parallel".to_string(), "0".to_string()];
        assert_eq!(cfg.parallel_slots(), 1);
    }

    #[test]
    #[cfg(unix)]
    fn subprocess_survives_spawning_thread_exit_and_reports_is_alive() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = crate::util::TestTempDir::new().unwrap();
        let script_path = tmp.path().join("fake-engine.sh");
        let script = r#"#!/bin/sh
echo "READY 4096 stop"
while IFS= read -r line; do
  case "$line" in
    MEM_STATS) echo "MEM used_mib=1000 total_mib=18432" ;;
    SLOT_RESET*) exit 1 ;;
    QUIT) exit 0 ;;
    *) echo "ERR unknown" ;;
  esac
done
"#;
        std::fs::write(&script_path, script).unwrap();
        let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).unwrap();

        let cfg = EngineLaunchConfig::new(
            script_path.to_string_lossy().into_owned(),
            tmp.path().join("dummy.strata"),
        );

        // Spawn on a short-lived OS thread and join it so the spawning task_struct exits;
        // regression guard against Linux PR_SET_PDEATHSIG killing children on thread reap.
        let eng = thread::spawn(move || SubprocessEngine::spawn(&cfg, Duration::from_secs(5), None))
            .join()
            .unwrap()
            .expect("spawn fake subprocess engine");

        thread::sleep(Duration::from_millis(30));
        assert!(eng.is_alive(), "engine child must survive spawning thread exit");
        let ms = eng.mem_stats().expect("engine must remain responsive");
        assert_eq!(ms.get("used_mib").map(String::as_str), Some("1000"));

        // Trigger unexpected child exit and verify is_alive() transitions to false.
        assert!(eng.slot_reset(0).is_err());
        let deadline = Instant::now() + Duration::from_secs(2);
        while eng.is_alive() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!eng.is_alive(), "exited engine child must report is_alive() == false");
        eng.close();
    }
}
