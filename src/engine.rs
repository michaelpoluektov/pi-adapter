use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, UNIX_EPOCH};

use percent_encoding::{AsciiSet, CONTROLS, utf8_percent_encode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

// Match Python urllib.parse.quote(s, safe="/:@.-_~")
const PATH_ENCODE_SET: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'!')
    .add(b'"')
    .add(b'#')
    .add(b'$')
    .add(b'%')
    .add(b'&')
    .add(b'\'')
    .add(b'(')
    .add(b')')
    .add(b'*')
    .add(b'+')
    .add(b',')
    .add(b';')
    .add(b'<')
    .add(b'=')
    .add(b'>')
    .add(b'?')
    .add(b'[')
    .add(b'\\')
    .add(b']')
    .add(b'^')
    .add(b'`')
    .add(b'{')
    .add(b'|')
    .add(b'}');

pub fn pct_encode_path(p: &Path) -> String {
    let s = p.to_string_lossy();
    utf8_percent_encode(&s, PATH_ENCODE_SET).to_string()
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineInfo {
    pub max_ctx: usize,
    pub kv_pages: usize,
    pub chunk: usize,
    pub vocab: usize,
    pub spec: String,
    pub images: bool,
    pub model: String,
    pub raw_info: HashMap<String, String>,
}

impl Default for EngineInfo {
    fn default() -> Self {
        Self {
            max_ctx: 8192,
            kv_pages: 0,
            chunk: 1024,
            vocab: 248320,
            spec: "off".to_string(),
            images: false,
            model: String::new(),
            raw_info: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PrefillProgress {
    pub done: usize,
    pub total: usize,
    pub ms: f64,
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
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecodeResult {
    pub tokens: Vec<u32>,
    pub made: usize,
    pub finish_reason: String, // "stop" | "length" | "cancel" | "oom" | "nonfinite"
    pub decode_ms: f64,
    pub tps: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct SaveResult {
    pub bytes_written: u64,
    pub ms: f64,
    pub pages_written: usize,
    pub total_pages: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadResult {
    pub pos: usize,
    pub ms: f64,
    pub pages_loaded: usize,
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
    fn slot_truncate(&self, slot: usize, new_pos: usize) -> Result<usize, EngineError>;
    fn gdn_save(&self, slot: usize, path: &Path) -> Result<SaveResult, EngineError>;
    fn gdn_load(&self, slot: usize, path: &Path) -> Result<LoadResult, EngineError>;
    fn kv_save(&self, slot: usize, path: &Path, from_page: usize) -> Result<SaveResult, EngineError>;
    fn kv_load(&self, slot: usize, path: &Path, pages: isize) -> Result<LoadResult, EngineError>;
    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError>;
    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError>;
    fn close(&self);
}

#[derive(Debug, Clone)]
pub struct EngineLaunchConfig {
    pub engine_bin: String,
    pub model_path: PathBuf,
    pub ple_path: Option<PathBuf>,
    pub ple_io: String,
    pub embed_io: String,
    pub mtp_path: Option<PathBuf>,
    pub vision_path: Option<PathBuf>,
    pub pool_mib: usize,
    pub kv_format: String,
    pub max_ctx: usize,
    pub chunk: usize,
    pub spec: usize,
    pub mtp_conf: f64,
    pub lookup: usize,
    pub lookup_max_t: usize,
    pub extra_args: Vec<String>,
    pub env: HashMap<String, String>,
}

impl EngineLaunchConfig {
    pub fn build_argv(&self) -> Vec<String> {
        let mut cmd = vec![
            self.engine_bin.clone(),
            "--model".to_string(),
            self.model_path.to_string_lossy().into_owned(),
            "--serve".to_string(),
            "--pool-mib".to_string(),
            self.pool_mib.to_string(),
            "--kv".to_string(),
            self.kv_format.clone(),
            "--max-ctx".to_string(),
            self.max_ctx.to_string(),
            "--chunk".to_string(),
            self.chunk.to_string(),
            "--embed-io".to_string(),
            self.embed_io.clone(),
        ];
        if let Some(ple) = &self.ple_path {
            cmd.push("--ple-gguf".to_string());
            cmd.push(ple.to_string_lossy().into_owned());
            cmd.push("--ple-io".to_string());
            cmd.push(self.ple_io.clone());
        }
        if let Some(mtp) = &self.mtp_path {
            cmd.push("--mtp".to_string());
            cmd.push(mtp.to_string_lossy().into_owned());
            if self.spec > 0 {
                cmd.push("--spec".to_string());
                cmd.push(self.spec.to_string());
                cmd.push("--mtp-conf".to_string());
                cmd.push(format!("{:.2}", self.mtp_conf.clamp(0.0, 1.0)));
            }
        }
        if self.lookup > 0 {
            cmd.push("--lookup".to_string());
            cmd.push(self.lookup.to_string());
            if self.lookup_max_t > 0 {
                cmd.push("--lookup-max-t".to_string());
                cmd.push(self.lookup_max_t.to_string());
            }
        }
        if let Some(vision) = &self.vision_path {
            cmd.push("--vision".to_string());
            cmd.push(vision.to_string_lossy().into_owned());
        }
        cmd.extend(self.extra_args.iter().cloned());
        cmd
    }

    pub fn expected_weight_bytes(&self) -> u64 {
        let mut total = 0u64;
        if let Ok(meta) = std::fs::metadata(&self.model_path) {
            let mut mbytes = meta.len();
            if self.embed_io == "disk" {
                mbytes = mbytes.saturating_sub(920 * 1024 * 1024);
            }
            total = total.saturating_add(mbytes);
        }
        if let Some(mtp) = &self.mtp_path
            && let Ok(meta) = std::fs::metadata(mtp) {
                total = total.saturating_add(meta.len());
            }
        total
    }

    /// Stable 16-hex-char fingerprint invalidating disk KV/GDN cache if model or KV format changes.
    pub fn fingerprint(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.kv_format.as_bytes());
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
            Err(_) => {
                h.update(self.model_path.to_string_lossy().as_bytes());
            }
        }
        let digest = h.finalize();
        let hex: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
        hex
    }
}

pub fn parse_kv_pairs(parts: &[&str]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for w in parts {
        if let Some((k, v)) = w.split_once('=') {
            out.insert(k.to_string(), v.to_string());
        }
    }
    out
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

struct SubprocessIo {
    child: Option<Child>,
    stdout_rx: mpsc::Receiver<Result<String, String>>,
}

pub struct SubprocessEngine {
    info: EngineInfo,
    model_fingerprint: String,
    io: Mutex<SubprocessIo>,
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

        let mut child = cmd.spawn().map_err(|e| {
            EngineError::generic(format!("Failed to spawn {}: {e}", argv.join(" ")))
        })?;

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
                    let reader = BufReader::new(child_stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        if let Some(cb) = &prog_cb
                            && !exact_flag.load(Ordering::Relaxed)
                                && let Some(stage) = infer_stderr_stage(&line) {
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
                max_ctx: cfg.max_ctx,
                chunk: cfg.chunk,
                ..EngineInfo::default()
            },
            model_fingerprint: cfg.fingerprint(),
            io: Mutex::new(SubprocessIo {
                child: Some(child),
                stdout_rx: rx,
            }),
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
            let remaining = deadline - now;
            let line = match engine.readline_timeout(remaining) {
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
                if let Some(v) = kv.get("chunk").and_then(|s| s.parse().ok()) {
                    engine.info.chunk = v;
                }
                if let Some(v) = kv.get("vocab").and_then(|s| s.parse().ok()) {
                    engine.info.vocab = v;
                }
                engine.info.raw_info = kv;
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
        writer.write_all(line.as_bytes()).map_err(|e| {
            EngineError::generic(format!(
                "Engine stdin write failed ({e}):\n{}",
                self.stderr_summary()
            ))
        })?;
        writer.write_all(b"\n").map_err(|e| {
            EngineError::generic(format!(
                "Engine stdin newline failed ({e}):\n{}",
                self.stderr_summary()
            ))
        })?;
        writer.flush().map_err(|e| {
            EngineError::generic(format!(
                "Engine stdin flush failed ({e}):\n{}",
                self.stderr_summary()
            ))
        })?;
        Ok(())
    }

    fn readline_locked(&self, io: &mut SubprocessIo) -> Result<String, EngineError> {
        match io.stdout_rx.recv() {
            Ok(Ok(line)) => Ok(line),
            Ok(Err(e)) => Err(EngineError::generic(format!(
                "Engine stdout read error ({e}):\n{}",
                self.stderr_summary()
            ))),
            Err(_) => {
                let rc = io
                    .child
                    .as_mut()
                    .and_then(|c| c.try_wait().ok().flatten())
                    .and_then(|s| s.code());
                Err(EngineError::generic(format!(
                    "Engine EOF (rc={rc:?}):\n{}",
                    self.stderr_summary()
                )))
            }
        }
    }

    fn readline_timeout(&self, timeout: Duration) -> Result<String, EngineError> {
        let mut io = self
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
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let rc = io
                    .child
                    .as_mut()
                    .and_then(|c| c.try_wait().ok().flatten())
                    .and_then(|s| s.code());
                Err(EngineError::generic(format!(
                    "Engine EOF (rc={rc:?}):\n{}",
                    self.stderr_summary()
                )))
            }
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

    fn spawn_abort_watcher(
        stdin: Arc<Mutex<Option<BufWriter<ChildStdin>>>>,
        slot: usize,
        abort: Arc<AtomicBool>,
        done: Arc<AtomicBool>,
    ) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                if abort.load(Ordering::Relaxed) {
                    if let Ok(mut guard) = stdin.lock()
                        && let Some(writer) = guard.as_mut() {
                            let _ = writeln!(writer, "STOP {slot}");
                            let _ = writer.flush();
                        }
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
        })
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

        let mut parts = Vec::with_capacity(images.len() + 3);
        parts.push("PREFILL".to_string());
        parts.push(slot.to_string());
        for img in images {
            parts.push(format!("image={}", pct_encode_path(Path::new(img))));
        }
        let ids_csv = ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        parts.push(ids_csv);
        self.send_line(&parts.join(" "))?;

        let watcher_done = Arc::new(AtomicBool::new(false));
        let watcher = abort.map(|ab| {
            Self::spawn_abort_watcher(
                Arc::clone(&self.stdin),
                slot,
                Arc::clone(ab),
                Arc::clone(&watcher_done),
            )
        });

        let result = loop {
            let line = match self.readline_locked(&mut io) {
                Ok(l) => l,
                Err(e) => break Err(e),
            };
            if let Some(rest) = line.strip_prefix("PP ") {
                // PP <done> <total> <ms> <tps>
                let toks: Vec<&str> = rest.split_whitespace().collect();
                if toks.len() >= 4
                    && let (Ok(done), Ok(total), Ok(ms), Ok(tps)) = (
                        toks[0].parse::<usize>(),
                        toks[1].parse::<usize>(),
                        toks[2].parse::<f64>(),
                        toks[3].parse::<f64>(),
                    )
                        && let Some(cb) = on_progress.as_deref_mut() {
                            cb(PrefillProgress {
                                done,
                                total,
                                ms,
                                tps,
                            });
                        }
                continue;
            }
            if let Some(rest) = line.strip_prefix("PREFILLED ") {
                // PREFILLED <slot> <pos> <ms> <tps>
                let toks: Vec<&str> = rest.split_whitespace().collect();
                if toks.len() >= 4 {
                    let pos = toks[1].parse::<usize>().unwrap_or(0);
                    let ms = toks[2].parse::<f64>().unwrap_or(0.0);
                    let tps = toks[3].parse::<f64>().unwrap_or(0.0);
                    break Ok(PrefillResult { pos, ms, tps });
                }
                break Err(EngineError::generic(format!(
                    "Malformed PREFILLED line: {line}"
                )));
            }
            if line.starts_with("DONE ") {
                break Err(EngineError::new("Prefill cancelled", "cancelled"));
            }
            if line.starts_with("ERR ") {
                break Err(Self::err_from_line(&line));
            }
        };

        watcher_done.store(true, Ordering::Relaxed);
        if let Some(h) = watcher {
            let _ = h.join();
        }
        result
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

        let mut parts = vec![
            "DECODE".to_string(),
            slot.to_string(),
            max_new.max(1).to_string(),
            format!("temp={:.6}", opts.temperature),
            format!("top_p={:.6}", opts.top_p),
            format!("top_k={}", opts.top_k),
            format!("min_p={:.6}", opts.min_p),
        ];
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
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!("stop={s}"));
        }
        self.send_line(&parts.join(" "))?;

        let watcher_done = Arc::new(AtomicBool::new(false));
        let watcher = abort.map(|ab| {
            Self::spawn_abort_watcher(
                Arc::clone(&self.stdin),
                slot,
                Arc::clone(ab),
                Arc::clone(&watcher_done),
            )
        });

        let mut tokens = Vec::new();
        let result = loop {
            let line = match self.readline_locked(&mut io) {
                Ok(l) => l,
                Err(e) => break Err(e),
            };
            if let Some(rest) = line.strip_prefix("T ") {
                let toks: Vec<&str> = rest.split_whitespace().collect();
                if toks.len() >= 2
                    && let Ok(tid) = toks[1].parse::<u32>() {
                        tokens.push(tid);
                        if let Some(cb) = on_token.as_deref_mut() {
                            cb(tid);
                        }
                    }
            } else if let Some(rest) = line.strip_prefix("DONE ") {
                // DONE <slot> <made> <decode_ms> <finish>
                let toks: Vec<&str> = rest.split_whitespace().collect();
                if toks.len() >= 4 {
                    let made = toks[1].parse::<usize>().unwrap_or(tokens.len());
                    let dec_ms = toks[2].parse::<f64>().unwrap_or(0.0);
                    let reason = toks[3].to_string();
                    let tps = (made as f64) / (dec_ms / 1000.0).max(1e-9);
                    break Ok(DecodeResult {
                        tokens,
                        made,
                        finish_reason: reason,
                        decode_ms: dec_ms,
                        tps,
                    });
                }
                break Err(EngineError::generic(format!("Malformed DONE line: {line}")));
            } else if line.starts_with("ERR ") {
                if line.contains("OOM_KV_PAGES") {
                    // Engine emits DONE ... oom right after ERR OOM_KV_PAGES
                    continue;
                }
                break Err(Self::err_from_line(&line));
            }
        };

        watcher_done.store(true, Ordering::Relaxed);
        if let Some(h) = watcher {
            let _ = h.join();
        }
        result
    }

    fn slot_reset(&self, slot: usize) -> Result<(), EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        self.send_line(&format!("SLOT_RESET {slot}"))?;
        let line = self.readline_locked(&mut io)?;
        if !line.starts_with("OK SLOT_RESET") {
            return Err(Self::err_from_line(&line));
        }
        Ok(())
    }

    fn slot_truncate(&self, slot: usize, new_pos: usize) -> Result<usize, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        self.send_line(&format!("SLOT_TRUNCATE {slot} {new_pos}"))?;
        let line = self.readline_locked(&mut io)?;
        if !line.starts_with("OK SLOT_TRUNCATE") {
            return Err(Self::err_from_line(&line));
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        Ok(toks
            .get(4)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0))
    }

    fn gdn_save(&self, slot: usize, path: &Path) -> Result<SaveResult, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        self.send_line(&format!("GDN_SAVE {slot} {}", pct_encode_path(path)))?;
        let line = self.readline_locked(&mut io)?;
        if !line.starts_with("OK GDN_SAVE") {
            return Err(Self::err_from_line(&line));
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        Ok(SaveResult {
            bytes_written: toks.get(3).and_then(|s| s.parse().ok()).unwrap_or(0),
            ms: toks.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0),
            pages_written: 0,
            total_pages: 0,
        })
    }

    fn gdn_load(&self, slot: usize, path: &Path) -> Result<LoadResult, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        self.send_line(&format!("GDN_LOAD {slot} {}", pct_encode_path(path)))?;
        let line = self.readline_locked(&mut io)?;
        if !line.starts_with("OK GDN_LOAD") {
            return Err(Self::err_from_line(&line));
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        Ok(LoadResult {
            pos: toks.get(3).and_then(|s| s.parse().ok()).unwrap_or(0),
            ms: toks.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0),
            pages_loaded: 0,
        })
    }

    fn kv_save(&self, slot: usize, path: &Path, from_page: usize) -> Result<SaveResult, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        let mut cmd = format!("KV_SAVE {slot} {}", pct_encode_path(path));
        if from_page > 0 {
            cmd.push_str(&format!(" from_page={from_page}"));
        }
        self.send_line(&cmd)?;
        let line = self.readline_locked(&mut io)?;
        if !line.starts_with("OK KV_SAVE") {
            return Err(Self::err_from_line(&line));
        }
        // OK KV_SAVE <slot> <written> <total> <bytes> <ms>
        let toks: Vec<&str> = line.split_whitespace().collect();
        Ok(SaveResult {
            pages_written: toks.get(3).and_then(|s| s.parse().ok()).unwrap_or(0),
            total_pages: toks.get(4).and_then(|s| s.parse().ok()).unwrap_or(0),
            bytes_written: toks.get(5).and_then(|s| s.parse().ok()).unwrap_or(0),
            ms: toks.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.0),
        })
    }

    fn kv_load(&self, slot: usize, path: &Path, pages: isize) -> Result<LoadResult, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        let mut cmd = format!("KV_LOAD {slot} {}", pct_encode_path(path));
        if pages > 0 {
            cmd.push_str(&format!(" pages={pages}"));
        }
        self.send_line(&cmd)?;
        let line = self.readline_locked(&mut io)?;
        if !line.starts_with("OK KV_LOAD") {
            return Err(Self::err_from_line(&line));
        }
        // OK KV_LOAD <slot> <loaded> <pos> <ms>
        let toks: Vec<&str> = line.split_whitespace().collect();
        Ok(LoadResult {
            pages_loaded: toks.get(3).and_then(|s| s.parse().ok()).unwrap_or(0),
            pos: toks.get(4).and_then(|s| s.parse().ok()).unwrap_or(0),
            ms: toks.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0),
        })
    }

    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        self.send_line("MEM_STATS")?;
        let line = self.readline_locked(&mut io)?;
        let Some(rest) = line.strip_prefix("MEM ") else {
            return Err(Self::err_from_line(&line));
        };
        let parts: Vec<&str> = rest.split_whitespace().collect();
        Ok(parse_kv_pairs(&parts))
    }

    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
        let mut io = self
            .io
            .lock()
            .map_err(|_| EngineError::generic("Engine IO mutex poisoned"))?;
        self.send_line("VISION_STATUS")?;
        let line = self.readline_locked(&mut io)?;
        let Some(rest) = line.strip_prefix("VISION ") else {
            return Err(Self::err_from_line(&line));
        };
        let parts: Vec<&str> = rest.split_whitespace().collect();
        Ok(parse_kv_pairs(&parts))
    }

    fn close(&self) {
        if let Ok(mut guard) = self.stdin.lock()
            && let Some(mut writer) = guard.take() {
                let _ = writer.write_all(b"QUIT\n");
                let _ = writer.flush();
            }
        if let Ok(mut io) = self.io.lock()
            && let Some(mut child) = io.child.take() {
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
    fn parse_load_progress_line_ok() {
        let u = parse_load_progress_line("LOAD_PROGRESS experts 8589934592 15262613504")
            .expect("valid LOAD_PROGRESS");
        assert_eq!(u.stage, "experts");
        assert_eq!(u.done_bytes, 8589934592);
        assert_eq!(u.total_bytes, 15262613504);
        assert!(u.exact);
        assert!(parse_load_progress_line("INFO model=foo").is_none());
    }

    #[test]
    fn build_argv_includes_mtp_conf_and_lookup_max_t() {
        let cfg = EngineLaunchConfig {
            engine_bin: "qwen4-engine".to_string(),
            model_path: PathBuf::from("/m.strata"),
            ple_path: None,
            ple_io: "direct".to_string(),
            embed_io: "disk".to_string(),
            mtp_path: Some(PathBuf::from("/mtp.strata")),
            vision_path: None,
            pool_mib: 18432,
            kv_format: "int8".to_string(),
            max_ctx: 32768,
            chunk: 1024,
            spec: 3,
            mtp_conf: 0.50,
            lookup: 4,
            lookup_max_t: 8,
            extra_args: vec![],
            env: HashMap::new(),
        };
        let argv = cfg.build_argv();
        assert!(argv.windows(2).any(|w| w == ["--spec", "3"]));
        assert!(argv.windows(2).any(|w| w == ["--mtp-conf", "0.50"]));
        assert!(argv.windows(2).any(|w| w == ["--lookup", "4"]));
        assert!(argv.windows(2).any(|w| w == ["--lookup-max-t", "8"]));
    }
}
