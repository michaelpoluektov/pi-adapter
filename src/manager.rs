use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use log::{info, warn};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::engine::{
    DecodeOptions, DecodeResult, EngineClient, EngineError, EngineInfo, EngineLaunchConfig,
    LoadProgressUpdate, LoadResult, PrefillProgress, PrefillResult, SaveResult, SubprocessEngine,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryCheck {
    pub mem_total_mib: u64,
    pub mem_available_mib: u64,
    pub swap_free_mib: u64,
    pub required_mib: u64,
    pub headroom_mib: u64,
    pub threshold_mib: u64,
    pub shortfall_mib: u64,
    pub ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadProgressSnapshot {
    pub state: String, // "idle" | "loading" | "ready" | "error"
    pub stage: String,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub percent: f64,
    pub exact: bool,
    pub elapsed_s: f64,
    pub bytes_per_sec: f64,
    pub error: Option<String>,
}

impl Default for LoadProgressSnapshot {
    fn default() -> Self {
        Self {
            state: "idle".to_string(),
            stage: "idle".to_string(),
            done_bytes: 0,
            total_bytes: 0,
            percent: 0.0,
            exact: false,
            elapsed_s: 0.0,
            bytes_per_sec: 0.0,
            error: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveMetricsSnapshot {
    pub generating: bool,
    pub phase: String, // "idle" | "prefill" | "decode"
    pub used_tokens: usize,
    pub max_ctx: usize,
    pub cached_tokens: usize,
    pub prefill_done: usize,
    pub prefill_total: usize,
    pub output_tokens: usize,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub live_tps: f64,
}

impl LiveMetricsSnapshot {
    pub fn idle(max_ctx: usize) -> Self {
        Self {
            generating: false,
            phase: "idle".to_string(),
            used_tokens: 0,
            max_ctx,
            cached_tokens: 0,
            prefill_done: 0,
            prefill_total: 0,
            output_tokens: 0,
            prefill_tps: 0.0,
            decode_tps: 0.0,
            live_tps: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatusPayload {
    pub loaded: bool,
    pub loading: bool,
    pub active_leases: usize,
    pub leases: Vec<String>,
    pub lease_grace_s: f64,
    pub grace_remaining_s: f64,
    pub idle_timeout_s: f64,
    pub loaded_at: Option<f64>,
    pub load_count: u64,
    pub unload_count: u64,
    pub last_unload_reason: Option<String>,
    pub memory: Option<MemoryCheck>,
    pub load_progress: LoadProgressSnapshot,
    pub metrics: LiveMetricsSnapshot,
}

#[derive(Debug, Clone)]
pub enum ManagerError {
    InsufficientMemory(MemoryCheck),
    InvalidArg(String),
    Engine(EngineError),
}

impl ManagerError {
    pub fn message(&self) -> String {
        match self {
            ManagerError::InsufficientMemory(c) => format!(
                "Insufficient available RAM to load model: need {} MiB ({} MiB model + {} MiB headroom), {} MiB available (short by {} MiB).",
                c.threshold_mib, c.required_mib, c.headroom_mib, c.mem_available_mib, c.shortfall_mib
            ),
            ManagerError::InvalidArg(s) => s.clone(),
            ManagerError::Engine(e) => e.message.clone(),
        }
    }

    pub fn code(&self) -> &str {
        match self {
            ManagerError::InsufficientMemory(_) => "insufficient_memory",
            ManagerError::InvalidArg(_) => "invalid_request_error",
            ManagerError::Engine(e) => &e.code,
        }
    }
}

pub fn read_proc_meminfo(path: &Path) -> HashMap<String, u64> {
    let mut out = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return out;
    };
    for line in text.lines() {
        let Some((k, rest)) = line.split_once(':') else {
            continue;
        };
        if matches!(
            k,
            "MemTotal" | "MemAvailable" | "MemFree" | "SwapTotal" | "SwapFree"
        )
            && let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                out.insert(k.to_string(), kb / 1024);
            }
    }
    out
}

pub fn estimate_required_mib(cfg: &EngineLaunchConfig, override_mib: u64) -> u64 {
    if override_mib > 0 {
        return override_mib;
    }
    let mut mib: u64 = 0;
    match std::fs::metadata(&cfg.model_path) {
        Ok(meta) => {
            let mut model_mib = meta.len() / (1024 * 1024);
            if cfg.embed_io == "disk" {
                model_mib = model_mib.saturating_sub(920);
            }
            mib = mib.saturating_add(model_mib);
        }
        Err(_) => {
            mib = mib.saturating_add((cfg.pool_mib as u64).saturating_sub(1536));
        }
    }
    if let Some(mtp) = &cfg.mtp_path {
        match std::fs::metadata(mtp) {
            Ok(meta) => mib = mib.saturating_add(meta.len() / (1024 * 1024)),
            Err(_) => mib = mib.saturating_add(360),
        }
    }
    let kv_scale = if cfg.kv_format == "fp16" { 2.0 } else { 1.0 };
    let ctx_scale = ((cfg.max_ctx as f64) / 32768.0).max(1.0);
    let overhead_mib = (2700.0 + 600.0 * kv_scale * ctx_scale) as u64;
    mib = mib.saturating_add(overhead_mib);
    mib.clamp(256, (cfg.pool_mib as u64).saturating_add(512))
}

pub type EngineFactory = Arc<
    dyn Fn(
            &EngineLaunchConfig,
            Option<Arc<dyn Fn(LoadProgressUpdate) + Send + Sync>>,
        ) -> Result<Arc<dyn EngineClient>, EngineError>
        + Send
        + Sync,
>;

pub type MeminfoReader = Arc<dyn Fn() -> HashMap<String, u64> + Send + Sync>;

pub struct EngineManagerOptions {
    pub ram_headroom_mib: u64,
    pub required_ram_mib: u64,
    pub lease_grace_s: f64,
    pub idle_timeout_s: f64,
    pub default_lease_ttl_s: f64,
    pub eager_load: bool,
    pub watchdog_interval: Duration,
    pub ready_timeout: Duration,
    pub engine_factory: Option<EngineFactory>,
    pub meminfo_reader: Option<MeminfoReader>,
}

impl Default for EngineManagerOptions {
    fn default() -> Self {
        Self {
            ram_headroom_mib: 1536,
            required_ram_mib: 0,
            lease_grace_s: 15.0,
            idle_timeout_s: 0.0,
            default_lease_ttl_s: 60.0,
            eager_load: false,
            watchdog_interval: Duration::from_secs(2),
            ready_timeout: Duration::from_secs(180),
            engine_factory: None,
            meminfo_reader: None,
        }
    }
}

struct ManagerState {
    engine: Option<Arc<dyn EngineClient>>,
    loading: bool,
    load_started: Option<Instant>,
    leases: HashMap<String, Instant>,
    last_activity: Instant,
    last_zero_leases: Option<Instant>,
    loaded_at: Option<f64>,
    load_count: u64,
    unload_count: u64,
    last_unload_reason: Option<String>,
    before_unload_hooks: Vec<Arc<dyn Fn() + Send + Sync>>,
}

struct WatchdogStop {
    stopped: Mutex<bool>,
    cv: Condvar,
}

pub struct EngineManager {
    cfg: EngineLaunchConfig,
    exec_lock: Arc<Mutex<()>>,
    engine_factory: EngineFactory,
    meminfo_reader: MeminfoReader,
    pub ram_headroom_mib: u64,
    pub required_ram_mib: u64,
    pub lease_grace_s: f64,
    pub idle_timeout_s: f64,
    default_lease_ttl_s: f64,
    model_fingerprint: String,
    static_info: EngineInfo,
    state: Mutex<ManagerState>,
    progress_tx: watch::Sender<LoadProgressSnapshot>,
    metrics: Mutex<LiveMetricsSnapshot>,
    watchdog_stop: Arc<WatchdogStop>,
    watchdog_closed: AtomicBool,
    watchdog_handle: Mutex<Option<thread::JoinHandle<()>>>,
}

impl EngineManager {
    pub fn new(
        launch_cfg: EngineLaunchConfig,
        opts: EngineManagerOptions,
    ) -> Result<Arc<Self>, ManagerError> {
        let ready_timeout = opts.ready_timeout;
        let engine_factory: EngineFactory = opts.engine_factory.unwrap_or_else(|| {
            Arc::new(move |cfg, cb| {
                let eng = SubprocessEngine::spawn(cfg, ready_timeout, cb)?;
                Ok(Arc::new(eng) as Arc<dyn EngineClient>)
            })
        });
        let meminfo_reader: MeminfoReader = opts
            .meminfo_reader
            .unwrap_or_else(|| Arc::new(|| read_proc_meminfo(Path::new("/proc/meminfo"))));

        let required_ram_mib = estimate_required_mib(&launch_cfg, opts.required_ram_mib);
        let model_fingerprint = launch_cfg.fingerprint();
        let static_info = EngineInfo {
            max_ctx: launch_cfg.max_ctx,
            kv_pages: 0,
            chunk: launch_cfg.chunk,
            vocab: 248320,
            spec: if launch_cfg.mtp_path.is_some() && launch_cfg.spec > 0 {
                "mtp".to_string()
            } else {
                "off".to_string()
            },
            images: launch_cfg.vision_path.is_some(),
            model: launch_cfg
                .model_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string(),
            raw_info: HashMap::new(),
        };

        let (progress_tx, _) = watch::channel(LoadProgressSnapshot::default());
        let metrics = LiveMetricsSnapshot::idle(launch_cfg.max_ctx);
        let watchdog_stop = Arc::new(WatchdogStop {
            stopped: Mutex::new(false),
            cv: Condvar::new(),
        });

        let mgr = Arc::new(Self {
            cfg: launch_cfg,
            exec_lock: Arc::new(Mutex::new(())),
            engine_factory,
            meminfo_reader,
            ram_headroom_mib: opts.ram_headroom_mib,
            required_ram_mib,
            lease_grace_s: opts.lease_grace_s.max(0.0),
            idle_timeout_s: opts.idle_timeout_s.max(0.0),
            default_lease_ttl_s: opts.default_lease_ttl_s.max(5.0),
            model_fingerprint,
            static_info,
            state: Mutex::new(ManagerState {
                engine: None,
                loading: false,
                load_started: None,
                leases: HashMap::new(),
                last_activity: Instant::now(),
                last_zero_leases: None,
                loaded_at: None,
                load_count: 0,
                unload_count: 0,
                last_unload_reason: None,
                before_unload_hooks: Vec::new(),
            }),
            progress_tx,
            metrics: Mutex::new(metrics),
            watchdog_stop,
            watchdog_closed: AtomicBool::new(false),
            watchdog_handle: Mutex::new(None),
        });

        let watchdog_interval = opts.watchdog_interval.max(Duration::from_millis(20));
        let weak = Arc::downgrade(&mgr);
        let stop_ref = Arc::clone(&mgr.watchdog_stop);
        let handle = thread::Builder::new()
            .name("chardx-engine-watchdog".to_string())
            .spawn(move || {
                loop {
                    let guard = stop_ref.stopped.lock().unwrap();
                    if *guard {
                        break;
                    }
                    let (guard, _) = stop_ref.cv.wait_timeout(guard, watchdog_interval).unwrap();
                    if *guard {
                        break;
                    }
                    drop(guard);

                    let Some(m) = weak.upgrade() else {
                        break;
                    };
                    m.watchdog_tick();
                }
            })
            .ok();
        *mgr.watchdog_handle.lock().unwrap() = handle;

        if opts.eager_load {
            mgr.ensure_loaded(false, "startup")?;
        }

        Ok(mgr)
    }

    pub fn exec_lock(&self) -> Arc<Mutex<()>> {
        Arc::clone(&self.exec_lock)
    }

    pub fn subscribe_progress(&self) -> watch::Receiver<LoadProgressSnapshot> {
        self.progress_tx.subscribe()
    }

    pub fn current_progress(&self) -> LoadProgressSnapshot {
        let mut snap = self.progress_tx.borrow().clone();
        if snap.state == "loading"
            && let Ok(st) = self.state.lock()
                && let Some(t0) = st.load_started {
                    let elapsed = t0.elapsed().as_secs_f64();
                    snap.elapsed_s = (elapsed * 100.0).round() / 100.0;
                    if snap.done_bytes > 0 && elapsed > 0.01 {
                        snap.bytes_per_sec = (snap.done_bytes as f64) / elapsed;
                    }
                }
        snap
    }

    pub fn update_metrics(&self, f: impl FnOnce(&mut LiveMetricsSnapshot)) {
        if let Ok(mut m) = self.metrics.lock() {
            f(&mut m);
        }
    }

    pub fn current_metrics(&self) -> LiveMetricsSnapshot {
        self.metrics
            .lock()
            .map(|m| m.clone())
            .unwrap_or_else(|_| LiveMetricsSnapshot::idle(self.static_info.max_ctx))
    }

    pub fn add_before_unload_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        if let Ok(mut st) = self.state.lock() {
            st.before_unload_hooks.push(hook);
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.state.lock().map(|s| s.engine.is_some()).unwrap_or(false)
    }

    pub fn check_memory(&self) -> MemoryCheck {
        let mi = (self.meminfo_reader)();
        let total = *mi.get("MemTotal").unwrap_or(&0);
        let avail = *mi
            .get("MemAvailable")
            .or_else(|| mi.get("MemFree"))
            .unwrap_or(&0);
        let swap_free = *mi.get("SwapFree").unwrap_or(&0);
        let req = self.required_ram_mib;
        let headroom = self.ram_headroom_mib;
        let threshold = req.saturating_add(headroom);
        let (ok, shortfall) = if total == 0 && avail == 0 {
            (true, 0)
        } else {
            (avail >= threshold, threshold.saturating_sub(avail))
        };
        MemoryCheck {
            mem_total_mib: total,
            mem_available_mib: avail,
            swap_free_mib: swap_free,
            required_mib: req,
            headroom_mib: headroom,
            threshold_mib: threshold,
            shortfall_mib: shortfall,
            ok,
        }
    }

    fn prune_expired_leases_locked(st: &mut ManagerState, now: Instant) {
        let expired: Vec<String> = st
            .leases
            .iter()
            .filter_map(|(cid, &exp)| if now >= exp { Some(cid.clone()) } else { None })
            .collect();
        for cid in expired {
            st.leases.remove(&cid);
            info!(
                "Engine lease expired: client_id={} (active={})",
                cid,
                st.leases.len()
            );
        }
        if st.leases.is_empty() && st.engine.is_some() && st.last_zero_leases.is_none() {
            st.last_zero_leases = Some(now);
        }
    }

    pub fn status_payload(&self) -> EngineStatusPayload {
        let now = Instant::now();
        let (
            loaded,
            loading,
            lease_ids,
            loaded_at,
            load_count,
            unload_count,
            last_reason,
            grace_remaining,
        ) = {
            let mut st = self.state.lock().unwrap();
            Self::prune_expired_leases_locked(&mut st, now);
            let loaded = st.engine.is_some();
            let loading = st.loading;
            let mut lease_ids: Vec<String> = st.leases.keys().cloned().collect();
            lease_ids.sort();
            let mut grace_rem = 0.0;
            if loaded && lease_ids.is_empty()
                && let Some(t0) = st.last_zero_leases {
                    grace_rem = (self.lease_grace_s - now.duration_since(t0).as_secs_f64()).max(0.0);
                }
            (
                loaded,
                loading,
                lease_ids,
                st.loaded_at,
                st.load_count,
                st.unload_count,
                st.last_unload_reason.clone(),
                grace_rem,
            )
        };

        let mc = self.check_memory();
        EngineStatusPayload {
            loaded,
            loading,
            active_leases: lease_ids.len(),
            leases: lease_ids,
            lease_grace_s: self.lease_grace_s,
            grace_remaining_s: (grace_remaining * 100.0).round() / 100.0,
            idle_timeout_s: self.idle_timeout_s,
            loaded_at,
            load_count,
            unload_count,
            last_unload_reason: last_reason,
            memory: Some(mc),
            load_progress: self.current_progress(),
            metrics: self.current_metrics(),
        }
    }

    pub fn acquire_lease(
        &self,
        client_id: &str,
        ttl_s: Option<f64>,
        load: bool,
        force: bool,
    ) -> Result<EngineStatusPayload, ManagerError> {
        let cid = client_id.trim();
        if cid.is_empty() {
            return Err(ManagerError::InvalidArg(
                "client_id must be non-empty".to_string(),
            ));
        }
        let ttl = ttl_s
            .unwrap_or(self.default_lease_ttl_s)
            .clamp(5.0, 3600.0);
        let now = Instant::now();

        // Fast path: engine already loaded, or heartbeat-only renewal (`load == false`).
        {
            let mut st = self.state.lock().unwrap();
            Self::prune_expired_leases_locked(&mut st, now);
            if st.engine.is_some() {
                st.leases
                    .insert(cid.to_string(), now + Duration::from_secs_f64(ttl));
                st.last_zero_leases = None;
                drop(st);
                return Ok(self.status_payload());
            }
            if !load {
                drop(st);
                return Ok(self.status_payload());
            }
        }

        // Slow path: need to load engine under exec_lock.
        let _exec = self.exec_lock.lock().unwrap();
        self.ensure_loaded_exec_locked(force, &format!("lease:{cid}"))?;
        {
            let mut st = self.state.lock().unwrap();
            let t_done = Instant::now();
            st.leases
                .insert(cid.to_string(), t_done + Duration::from_secs_f64(ttl));
            st.last_zero_leases = None;
            st.last_activity = t_done;
        }
        Ok(self.status_payload())
    }

    pub fn release_lease(&self, client_id: &str, immediate: bool) -> EngineStatusPayload {
        let cid = client_id.trim();
        let now = Instant::now();
        let should_immediate_unload = {
            let mut st = self.state.lock().unwrap();
            Self::prune_expired_leases_locked(&mut st, now);
            let existed = st.leases.remove(cid).is_some();
            if existed {
                info!(
                    "Engine lease released: client_id={} (active={})",
                    cid,
                    st.leases.len()
                );
            }
            if st.leases.is_empty() && st.engine.is_some() {
                st.last_zero_leases = Some(now);
                immediate || self.lease_grace_s <= 0.0
            } else {
                false
            }
        };

        if should_immediate_unload {
            self.unload("leases_released", false, false);
        }
        self.status_payload()
    }

    pub fn ensure_loaded(&self, force: bool, reason: &str) -> Result<(), ManagerError> {
        {
            let mut st = self.state.lock().unwrap();
            if st.engine.is_some() {
                st.last_activity = Instant::now();
                return Ok(());
            }
        }
        let _exec = self.exec_lock.lock().unwrap();
        self.ensure_loaded_exec_locked(force, reason)
    }

    /// Caller MUST already hold `self.exec_lock`.
    pub fn ensure_loaded_exec_locked(&self, force: bool, reason: &str) -> Result<(), ManagerError> {
        {
            let mut st = self.state.lock().unwrap();
            if st.engine.is_some() {
                st.last_activity = Instant::now();
                return Ok(());
            }
        }

        if !force {
            let mc = self.check_memory();
            if !mc.ok {
                warn!(
                    "Refusing engine load ({}): MemAvailable={} MiB < threshold={} MiB ({} + {} headroom)",
                    reason, mc.mem_available_mib, mc.threshold_mib, mc.required_mib, mc.headroom_mib
                );
                return Err(ManagerError::InsufficientMemory(mc));
            }
        }

        let t0 = Instant::now();
        let expected_bytes = self.cfg.expected_weight_bytes();
        {
            let mut st = self.state.lock().unwrap();
            st.loading = true;
            st.load_started = Some(t0);
        }
        let _ = self.progress_tx.send_replace(LoadProgressSnapshot {
            state: "loading".to_string(),
            stage: "init".to_string(),
            done_bytes: 0,
            total_bytes: expected_bytes,
            percent: 0.0,
            exact: false,
            elapsed_s: 0.0,
            bytes_per_sec: 0.0,
            error: None,
        });

        info!("Loading qwen4-engine (reason={}, force={})...", reason, force);
        let tx = self.progress_tx.clone();
        let cb: Arc<dyn Fn(LoadProgressUpdate) + Send + Sync> = Arc::new(move |upd| {
            let elapsed = t0.elapsed().as_secs_f64();
            let pct = if upd.total_bytes > 0 {
                ((upd.done_bytes as f64) / (upd.total_bytes as f64) * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };
            let bps = if upd.done_bytes > 0 && elapsed > 0.01 {
                (upd.done_bytes as f64) / elapsed
            } else {
                0.0
            };
            let _ = tx.send_replace(LoadProgressSnapshot {
                state: "loading".to_string(),
                stage: upd.stage,
                done_bytes: upd.done_bytes,
                total_bytes: upd.total_bytes,
                percent: (pct * 10.0).round() / 10.0,
                exact: upd.exact,
                elapsed_s: (elapsed * 100.0).round() / 100.0,
                bytes_per_sec: bps,
                error: None,
            });
        });

        let eng = match (self.engine_factory)(&self.cfg, Some(cb)) {
            Ok(e) => e,
            Err(err) => {
                let elapsed = t0.elapsed().as_secs_f64();
                {
                    let mut st = self.state.lock().unwrap();
                    st.loading = false;
                    st.load_started = None;
                }
                let _ = self.progress_tx.send_replace(LoadProgressSnapshot {
                    state: "error".to_string(),
                    stage: "error".to_string(),
                    done_bytes: 0,
                    total_bytes: expected_bytes,
                    percent: 0.0,
                    exact: false,
                    elapsed_s: (elapsed * 100.0).round() / 100.0,
                    bytes_per_sec: 0.0,
                    error: Some(err.message.clone()),
                });
                return Err(ManagerError::Engine(err));
            }
        };

        let dt = t0.elapsed().as_secs_f64();
        let eng_info = eng.info();
        let now_mono = Instant::now();
        let now_wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);

        {
            let mut st = self.state.lock().unwrap();
            st.engine = Some(eng);
            st.loading = false;
            st.load_started = None;
            st.loaded_at = Some(now_wall);
            st.load_count += 1;
            st.last_activity = now_mono;
            if st.leases.is_empty() {
                st.last_zero_leases = Some(now_mono);
            }
        }
        self.update_metrics(|m| {
            m.max_ctx = eng_info.max_ctx;
        });
        let (final_total, was_exact) = {
            let cur = self.progress_tx.borrow();
            (cur.total_bytes.max(expected_bytes), cur.exact)
        };
        let _ = self.progress_tx.send_replace(LoadProgressSnapshot {
            state: "ready".to_string(),
            stage: "ready".to_string(),
            done_bytes: final_total,
            total_bytes: final_total,
            percent: 100.0,
            exact: was_exact,
            elapsed_s: (dt * 100.0).round() / 100.0,
            bytes_per_sec: if dt > 0.01 {
                (final_total as f64) / dt
            } else {
                0.0
            },
            error: None,
        });

        info!(
            "Engine loaded in {:.2}s (max_ctx={}, kv_pages={}, spec={}, images={})",
            dt, eng_info.max_ctx, eng_info.kv_pages, eng_info.spec, eng_info.images
        );
        Ok(())
    }

    pub fn mark_activity_done(&self) {
        let now = Instant::now();
        let mut st = self.state.lock().unwrap();
        st.last_activity = now;
        Self::prune_expired_leases_locked(&mut st, now);
        if st.leases.is_empty() && st.engine.is_some() {
            st.last_zero_leases = Some(now);
        }
    }

    pub fn unload(&self, reason: &str, clear_leases: bool, blocking: bool) -> bool {
        let _exec = if blocking {
            self.exec_lock.lock().unwrap()
        } else {
            match self.exec_lock.try_lock() {
                Ok(g) => g,
                Err(_) => return false,
            }
        };

        let (eng, hooks) = {
            let mut st = self.state.lock().unwrap();
            let Some(eng) = st.engine.clone() else {
                if clear_leases {
                    st.leases.clear();
                }
                return false;
            };
            if !clear_leases {
                let now = Instant::now();
                Self::prune_expired_leases_locked(&mut st, now);
                if reason == "leases_released" && !st.leases.is_empty() {
                    return false;
                }
            }
            (eng, st.before_unload_hooks.clone())
        };

        for hook in hooks {
            hook();
        }
        eng.close();

        let unload_count = {
            let mut st = self.state.lock().unwrap();
            st.engine = None;
            st.loaded_at = None;
            st.last_zero_leases = None;
            st.unload_count += 1;
            st.last_unload_reason = Some(reason.to_string());
            if clear_leases {
                st.leases.clear();
            }
            st.unload_count
        };
        let _ = self.progress_tx.send_replace(LoadProgressSnapshot::default());
        self.update_metrics(|m| {
            m.generating = false;
            m.phase = "idle".to_string();
            m.live_tps = 0.0;
        });

        info!(
            "Engine unloaded (reason={}, total_unloads={})",
            reason, unload_count
        );
        true
    }

    fn watchdog_tick(&self) {
        let now = Instant::now();
        let decision = {
            let mut st = self.state.lock().unwrap();
            Self::prune_expired_leases_locked(&mut st, now);
            if st.engine.is_none() {
                None
            } else if st.leases.is_empty() {
                if let Some(t0) = st.last_zero_leases {
                    if now.duration_since(t0).as_secs_f64() >= self.lease_grace_s {
                        Some(("leases_released", false))
                    } else {
                        None
                    }
                } else {
                    st.last_zero_leases = Some(now);
                    None
                }
            } else if self.idle_timeout_s > 0.0
                && now.duration_since(st.last_activity).as_secs_f64() >= self.idle_timeout_s
            {
                Some(("idle_timeout", true))
            } else {
                None
            }
        };

        if let Some((reason, clear_leases)) = decision {
            self.unload(reason, clear_leases, false);
        }
    }

    fn require_live_engine(&self) -> Result<Arc<dyn EngineClient>, EngineError> {
        let st = self.state.lock().unwrap();
        st.engine
            .clone()
            .ok_or_else(|| EngineError::new("Engine is not loaded", "engine_unloaded"))
    }

    pub fn shutdown(&self) {
        if self.watchdog_closed.swap(true, Ordering::SeqCst) {
            return;
        }
        {
            let mut stopped = self.watchdog_stop.stopped.lock().unwrap();
            *stopped = true;
            self.watchdog_stop.cv.notify_all();
        }
        if let Some(h) = self.watchdog_handle.lock().unwrap().take() {
            let _ = h.join();
        }
        self.unload("shutdown", true, true);
    }
}

impl EngineClient for EngineManager {
    fn info(&self) -> EngineInfo {
        let st = self.state.lock().unwrap();
        if let Some(eng) = &st.engine {
            eng.info()
        } else {
            self.static_info.clone()
        }
    }

    fn model_fingerprint(&self) -> &str {
        &self.model_fingerprint
    }

    fn prefill(
        &self,
        slot: usize,
        ids: &[u32],
        images: &[String],
        on_progress: Option<&mut dyn FnMut(PrefillProgress)>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefillResult, EngineError> {
        self.require_live_engine()?
            .prefill(slot, ids, images, on_progress, abort)
    }

    fn decode(
        &self,
        slot: usize,
        max_new: usize,
        opts: &DecodeOptions,
        on_token: Option<&mut dyn FnMut(u32)>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<DecodeResult, EngineError> {
        self.require_live_engine()?
            .decode(slot, max_new, opts, on_token, abort)
    }

    fn slot_reset(&self, slot: usize) -> Result<(), EngineError> {
        self.require_live_engine()?.slot_reset(slot)
    }

    fn slot_truncate(&self, slot: usize, new_pos: usize) -> Result<usize, EngineError> {
        self.require_live_engine()?.slot_truncate(slot, new_pos)
    }

    fn gdn_save(&self, slot: usize, path: &Path) -> Result<SaveResult, EngineError> {
        self.require_live_engine()?.gdn_save(slot, path)
    }

    fn gdn_load(&self, slot: usize, path: &Path) -> Result<LoadResult, EngineError> {
        self.require_live_engine()?.gdn_load(slot, path)
    }

    fn kv_save(&self, slot: usize, path: &Path, from_page: usize) -> Result<SaveResult, EngineError> {
        self.require_live_engine()?.kv_save(slot, path, from_page)
    }

    fn kv_load(&self, slot: usize, path: &Path, pages: isize) -> Result<LoadResult, EngineError> {
        self.require_live_engine()?.kv_load(slot, path, pages)
    }

    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
        let eng = self.state.lock().unwrap().engine.clone();
        match eng {
            Some(e) => e.mem_stats(),
            None => Ok(HashMap::new()),
        }
    }

    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
        let eng = self.state.lock().unwrap().engine.clone();
        match eng {
            Some(e) => e.vision_status(),
            None => Ok(HashMap::new()),
        }
    }

    fn close(&self) {
        self.shutdown();
    }
}
