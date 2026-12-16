use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use log::{info, warn};
use serde::{Deserialize, Serialize};

use crate::engine::{
    DecodeOptions, DecodeResult, ENGINE_DEFAULT_MAX_CTX, ENGINE_DEFAULT_POOL_MIB, EngineClient,
    EngineError, EngineInfo, EngineLaunchConfig, LoadProgressUpdate, PrefillProgress,
    PrefillResult, SubprocessEngine,
};
use crate::util::{round1, round2};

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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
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
            phase: "idle".to_string(),
            max_ctx,
            ..Self::default()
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
        ) && let Some(kb) = rest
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
    let pool_mib = cfg.pool_mib.unwrap_or(ENGINE_DEFAULT_POOL_MIB) as u64;
    let mut weights_mib = cfg.expected_weight_bytes() / (1024 * 1024);
    if std::fs::metadata(&cfg.model_path).is_err() {
        let fallback = if pool_mib > 0 {
            13_900u64.min(pool_mib)
        } else {
            13_900
        };
        weights_mib = weights_mib.saturating_add(fallback);
    }
    if let Some(mtp) = &cfg.mtp_path
        && std::fs::metadata(mtp).is_err()
    {
        weights_mib = weights_mib.saturating_add(360);
    }
    let slots = cfg.parallel_slots().max(1) as u64;
    let base_overhead_mib =
        420 + if cfg.mtp_path.is_some() { 30 } else { 0 } + slots.saturating_sub(1) * 130;
    let kv_mib_per_1k = match cfg.kv_format.as_deref() {
        Some("fp16") => 28,
        Some("k8v4") => 11,
        Some("q4_0") => 8,
        _ => 14,
    };
    let max_ctx = cfg.max_ctx.unwrap_or(ENGINE_DEFAULT_MAX_CTX) as u64;
    let kv_mib = max_ctx
        .saturating_mul(slots)
        .div_ceil(1024)
        .saturating_mul(kv_mib_per_1k);
    let cap = if pool_mib > 0 {
        pool_mib.saturating_add(256)
    } else {
        u64::MAX
    };
    weights_mib
        .saturating_add(base_overhead_mib)
        .saturating_add(kv_mib)
        .clamp(256, cap)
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
            ram_headroom_mib: 512,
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

struct ProgressState {
    version: u64,
    snapshot: LoadProgressSnapshot,
    closed: bool,
}

struct ProgressChannel {
    state: Mutex<ProgressState>,
    cv: Condvar,
}

impl ProgressChannel {
    fn new(initial: LoadProgressSnapshot) -> Self {
        Self {
            state: Mutex::new(ProgressState {
                version: 0,
                snapshot: initial,
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn publish(&self, snapshot: LoadProgressSnapshot) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.version = st.version.wrapping_add(1);
        st.snapshot = snapshot;
        self.cv.notify_all();
    }

    fn current(&self) -> LoadProgressSnapshot {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot
            .clone()
    }

    fn subscribe(self: &Arc<Self>) -> (LoadProgressSnapshot, ProgressSubscription) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let snap = st.snapshot.clone();
        let ver = st.version;
        drop(st);
        (
            snap,
            ProgressSubscription {
                inner: Arc::clone(self),
                seen_version: ver,
            },
        )
    }

    fn wake_all(&self) {
        let _st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    fn close(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        self.cv.notify_all();
    }
}

#[derive(Debug, Clone)]
pub enum ProgressWait {
    Changed(LoadProgressSnapshot),
    Timeout,
    Closed,
}

pub struct ProgressSubscription {
    inner: Arc<ProgressChannel>,
    seen_version: u64,
}

impl ProgressSubscription {
    pub fn wait_change(&mut self, timeout: Option<Duration>, cancel: &AtomicBool) -> ProgressWait {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if cancel.load(Ordering::Acquire) || st.closed {
            return ProgressWait::Closed;
        }
        if st.version != self.seen_version {
            self.seen_version = st.version;
            return ProgressWait::Changed(st.snapshot.clone());
        }

        match timeout {
            None => {
                while st.version == self.seen_version
                    && !st.closed
                    && !cancel.load(Ordering::Acquire)
                {
                    st = self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }
            Some(dur) => {
                let deadline = Instant::now() + dur;
                while st.version == self.seen_version
                    && !st.closed
                    && !cancel.load(Ordering::Acquire)
                {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        return ProgressWait::Timeout;
                    };
                    let (next, res) = self
                        .inner
                        .cv
                        .wait_timeout(st, rem)
                        .unwrap_or_else(|e| e.into_inner());
                    st = next;
                    if res.timed_out()
                        && st.version == self.seen_version
                        && !st.closed
                        && !cancel.load(Ordering::Acquire)
                    {
                        return ProgressWait::Timeout;
                    }
                }
            }
        }

        if cancel.load(Ordering::Acquire) || st.closed {
            ProgressWait::Closed
        } else {
            self.seen_version = st.version;
            ProgressWait::Changed(st.snapshot.clone())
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
    required_ram_override_mib: u64,
    observed_required_mib: AtomicU64,
    pub lease_grace_s: f64,
    pub idle_timeout_s: f64,
    default_lease_ttl_s: f64,
    model_fingerprint: String,
    static_info: EngineInfo,
    state: Mutex<ManagerState>,
    progress: Arc<ProgressChannel>,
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

        let required_ram_override_mib = opts.required_ram_mib;
        let required_ram_mib = estimate_required_mib(&launch_cfg, required_ram_override_mib);
        let model_fingerprint = launch_cfg.fingerprint();
        let default_max_ctx = launch_cfg.max_ctx.unwrap_or(ENGINE_DEFAULT_MAX_CTX);
        let static_info = EngineInfo {
            max_ctx: default_max_ctx,
            kv_pages: 0,
            spec: if launch_cfg.mtp_path.is_some() {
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
        };

        let progress = Arc::new(ProgressChannel::new(LoadProgressSnapshot::default()));
        let metrics = LiveMetricsSnapshot::idle(default_max_ctx);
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
            required_ram_override_mib,
            observed_required_mib: AtomicU64::new(0),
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
            progress,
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
                    let guard = stop_ref.stopped.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                    let (guard, _) = stop_ref
                        .cv
                        .wait_timeout(guard, watchdog_interval)
                        .unwrap_or_else(|e| e.into_inner());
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
        *mgr.watchdog_handle.lock().unwrap_or_else(|e| e.into_inner()) = handle;

        if opts.eager_load {
            mgr.ensure_loaded(false, "startup")?;
        }

        Ok(mgr)
    }

    pub fn exec_lock(&self) -> Arc<Mutex<()>> {
        Arc::clone(&self.exec_lock)
    }

    pub fn subscribe_progress(&self) -> (LoadProgressSnapshot, ProgressSubscription) {
        let (mut snap, sub) = self.progress.subscribe();
        self.enrich_loading_elapsed(&mut snap);
        (snap, sub)
    }

    pub fn notify_progress_waiters(&self) {
        self.progress.wake_all();
    }

    fn enrich_loading_elapsed(&self, snap: &mut LoadProgressSnapshot) {
        if snap.state == "loading"
            && let Ok(st) = self.state.lock()
            && let Some(t0) = st.load_started
        {
            let elapsed = t0.elapsed().as_secs_f64();
            snap.elapsed_s = round2(elapsed);
            if snap.done_bytes > 0 && elapsed > 0.01 {
                snap.bytes_per_sec = (snap.done_bytes as f64) / elapsed;
            }
        }
    }

    pub fn current_progress(&self) -> LoadProgressSnapshot {
        let mut snap = self.progress.current();
        self.enrich_loading_elapsed(&mut snap);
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
        self.state
            .lock()
            .ok()
            .and_then(|s| s.engine.clone())
            .is_some_and(|e| e.is_alive())
    }

    pub fn check_memory(&self) -> MemoryCheck {
        let mi = (self.meminfo_reader)();
        let total = *mi.get("MemTotal").unwrap_or(&0);
        let avail = *mi
            .get("MemAvailable")
            .or_else(|| mi.get("MemFree"))
            .unwrap_or(&0);
        let swap_free = *mi.get("SwapFree").unwrap_or(&0);
        let observed = self.observed_required_mib.load(Ordering::Relaxed);
        let req = if observed > 0 {
            observed
        } else {
            self.required_ram_mib
        };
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

    /// Estimate transient RAM required to load the on-demand Vision encoder shard plus host
    /// chunk buffer (`41 MiB`, fallback `900 MiB` if `vision_path` is unset/unreadable) on top
    /// of `self.ram_headroom_mib`.
    pub fn check_vision_memory(&self) -> MemoryCheck {
        let mi = (self.meminfo_reader)();
        let total = *mi.get("MemTotal").unwrap_or(&0);
        let avail = *mi
            .get("MemAvailable")
            .or_else(|| mi.get("MemFree"))
            .unwrap_or(&0);
        let swap_free = *mi.get("SwapFree").unwrap_or(&0);
        let vision_mib = self
            .cfg
            .vision_path
            .as_deref()
            .and_then(|p| std::fs::metadata(p).ok())
            .filter(|m| m.len() > 0)
            .map(|m| (m.len() / (1024 * 1024)).saturating_add(41))
            .unwrap_or(900);
        let headroom = self.ram_headroom_mib;
        let threshold = vision_mib.saturating_add(headroom);
        let (ok, shortfall) = if total == 0 && avail == 0 {
            (true, 0)
        } else {
            (avail >= threshold, threshold.saturating_sub(avail))
        };
        MemoryCheck {
            mem_total_mib: total,
            mem_available_mib: avail,
            swap_free_mib: swap_free,
            required_mib: vision_mib,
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
            .filter(|&(_, &exp)| now >= exp)
            .map(|(cid, _)| cid.clone())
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
            engine_opt,
            loading,
            lease_ids,
            loaded_at,
            load_count,
            unload_count,
            last_reason,
            last_zero_leases,
        ) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            Self::prune_expired_leases_locked(&mut st, now);
            let loading = st.loading;
            let mut lease_ids: Vec<String> = st.leases.keys().cloned().collect();
            lease_ids.sort();
            (
                st.engine.clone(),
                loading,
                lease_ids,
                st.loaded_at,
                st.load_count,
                st.unload_count,
                st.last_unload_reason.clone(),
                st.last_zero_leases,
            )
        };
        let loaded = engine_opt.as_ref().is_some_and(|e| e.is_alive());
        let grace_remaining = if loaded
            && lease_ids.is_empty()
            && let Some(t0) = last_zero_leases
        {
            (self.lease_grace_s - now.duration_since(t0).as_secs_f64()).max(0.0)
        } else {
            0.0
        };

        EngineStatusPayload {
            loaded,
            loading,
            active_leases: lease_ids.len(),
            leases: lease_ids,
            lease_grace_s: self.lease_grace_s,
            grace_remaining_s: round2(grace_remaining),
            idle_timeout_s: self.idle_timeout_s,
            loaded_at,
            load_count,
            unload_count,
            last_unload_reason: last_reason,
            memory: Some(self.check_memory()),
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

        // Fast path: live engine already loaded, or heartbeat-only renewal (`load == false`).
        let existing = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            Self::prune_expired_leases_locked(&mut st, now);
            st.engine.clone()
        };
        if let Some(eng) = existing
            && eng.is_alive()
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.engine.is_some() {
                st.leases
                    .insert(cid.to_string(), now + Duration::from_secs_f64(ttl));
                st.last_zero_leases = None;
                drop(st);
                return Ok(self.status_payload());
            }
        }
        if !load {
            return Ok(self.status_payload());
        }

        // Slow path: need to load engine under exec_lock.
        let _exec = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_loaded_exec_locked(force, &format!("lease:{cid}"))?;
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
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
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            Self::prune_expired_leases_locked(&mut st, now);
            if st.leases.remove(cid).is_some() {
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
        let existing = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .engine
            .clone();
        if let Some(eng) = existing
            && eng.is_alive()
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.engine.is_some() {
                st.last_activity = Instant::now();
                return Ok(());
            }
        }
        let _exec = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_loaded_exec_locked(force, reason)
    }

    /// Caller MUST already hold `self.exec_lock`.
    pub fn ensure_loaded_exec_locked(&self, force: bool, reason: &str) -> Result<(), ManagerError> {
        let existing = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .engine
            .clone();
        if let Some(eng) = existing {
            if eng.is_alive() {
                self.state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .last_activity = Instant::now();
                return Ok(());
            }
            warn!(
                "Detected dead engine process before '{}' — invalidating hot state and respawning",
                reason
            );
            let hooks = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.engine = None;
                st.loaded_at = None;
                st.last_zero_leases = None;
                st.unload_count += 1;
                st.last_unload_reason = Some("engine_died".to_string());
                st.before_unload_hooks.clone()
            };
            for hook in hooks {
                hook();
            }
            eng.close();
            self.progress.publish(LoadProgressSnapshot::default());
            self.update_metrics(|m| {
                m.generating = false;
                m.phase = "idle".to_string();
                m.live_tps = 0.0;
            });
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
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.loading = true;
            st.load_started = Some(t0);
        }
        self.progress.publish(LoadProgressSnapshot {
            state: "loading".to_string(),
            stage: "init".to_string(),
            total_bytes: expected_bytes,
            ..LoadProgressSnapshot::default()
        });

        info!("Loading qwen4-engine (reason={}, force={})...", reason, force);
        let progress = Arc::clone(&self.progress);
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
            progress.publish(LoadProgressSnapshot {
                state: "loading".to_string(),
                stage: upd.stage,
                done_bytes: upd.done_bytes,
                total_bytes: upd.total_bytes,
                percent: round1(pct),
                exact: upd.exact,
                elapsed_s: round2(elapsed),
                bytes_per_sec: bps,
                error: None,
            });
        });

        let eng = match (self.engine_factory)(&self.cfg, Some(cb)) {
            Ok(e) => e,
            Err(err) => {
                let elapsed = t0.elapsed().as_secs_f64();
                {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.loading = false;
                    st.load_started = None;
                }
                self.progress.publish(LoadProgressSnapshot {
                    state: "error".to_string(),
                    stage: "error".to_string(),
                    total_bytes: expected_bytes,
                    elapsed_s: round2(elapsed),
                    error: Some(err.message.clone()),
                    ..LoadProgressSnapshot::default()
                });
                return Err(ManagerError::Engine(err));
            }
        };

        let dt = t0.elapsed().as_secs_f64();
        let eng_info = eng.info();
        if self.required_ram_override_mib == 0
            && let Ok(ms) = eng.mem_stats()
            && let Some(used_mib) = ms.get("used_mib").and_then(|s| s.parse::<u64>().ok())
            && used_mib >= 2048
        {
            let calibrated = used_mib.saturating_add(190);
            self.observed_required_mib
                .store(calibrated, Ordering::Relaxed);
            info!(
                "Calibrated required_ram_mib={} MiB from MEM_STATS (used_mib={} + 190 MiB OS/KFD)",
                calibrated, used_mib
            );
        }
        let now_mono = Instant::now();
        let now_wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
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
        self.update_metrics(|m| m.max_ctx = eng_info.max_ctx);
        let (final_total, was_exact) = {
            let cur = self.progress.current();
            (cur.total_bytes.max(expected_bytes), cur.exact)
        };
        self.progress.publish(LoadProgressSnapshot {
            state: "ready".to_string(),
            stage: "ready".to_string(),
            done_bytes: final_total,
            total_bytes: final_total,
            percent: 100.0,
            exact: was_exact,
            elapsed_s: round2(dt),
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
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.last_activity = now;
        Self::prune_expired_leases_locked(&mut st, now);
        if st.leases.is_empty() && st.engine.is_some() {
            st.last_zero_leases = Some(now);
        }
    }

    pub fn unload(&self, reason: &str, clear_leases: bool, blocking: bool) -> bool {
        let _exec = if blocking {
            self.exec_lock.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            match self.exec_lock.try_lock() {
                Ok(g) => g,
                Err(_) => return false,
            }
        };

        let (eng, hooks) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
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
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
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
        self.progress.publish(LoadProgressSnapshot::default());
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
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            Self::prune_expired_leases_locked(&mut st, now);
            if st.engine.is_none() {
                None
            } else if st.leases.is_empty() {
                if let Some(t0) = st.last_zero_leases {
                    (now.duration_since(t0).as_secs_f64() >= self.lease_grace_s)
                        .then_some(("leases_released", false))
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
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.engine
            .clone()
            .ok_or_else(|| EngineError::new("Engine is not loaded", "engine_unloaded"))
    }

    pub fn shutdown(&self) {
        if self.watchdog_closed.swap(true, Ordering::SeqCst) {
            return;
        }
        {
            let mut stopped = self.watchdog_stop.stopped.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            self.watchdog_stop.cv.notify_all();
        }
        if let Some(h) = self.watchdog_handle.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = h.join();
        }
        self.unload("shutdown", true, true);
        self.progress.close();
    }
}

impl EngineClient for EngineManager {
    fn info(&self) -> EngineInfo {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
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

    fn gdn_save(&self, slot: usize, path: &Path) -> Result<(), EngineError> {
        self.require_live_engine()?.gdn_save(slot, path)
    }

    fn gdn_load(&self, slot: usize, path: &Path) -> Result<(), EngineError> {
        self.require_live_engine()?.gdn_load(slot, path)
    }

    fn kv_save(&self, slot: usize, path: &Path, from_page: usize) -> Result<usize, EngineError> {
        self.require_live_engine()?.kv_save(slot, path, from_page)
    }

    fn kv_load(&self, slot: usize, path: &Path, pages: isize) -> Result<(), EngineError> {
        self.require_live_engine()?.kv_load(slot, path, pages)
    }

    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
        match self.state.lock().unwrap_or_else(|e| e.into_inner()).engine.clone() {
            Some(e) => e.mem_stats(),
            None => Ok(HashMap::new()),
        }
    }

    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
        match self.state.lock().unwrap_or_else(|e| e.into_inner()).engine.clone() {
            Some(e) => e.vision_status(),
            None => Ok(HashMap::new()),
        }
    }

    fn is_alive(&self) -> bool {
        self.is_loaded()
    }

    fn close(&self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::path::PathBuf;
    use crate::util::TestTempDir as TempDir;

    const COMPACT_V3_BYTES: u64 = 15_262_613_504;
    const MTP_BYTES: u64 = 375_226_368;

    fn make_sparse(path: &Path, len: u64) {
        let f = File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    struct StubMemEngine {
        stats: Result<HashMap<String, String>, EngineError>,
        alive: Arc<AtomicBool>,
        closed: Arc<AtomicBool>,
    }

    impl StubMemEngine {
        fn new(stats: Result<HashMap<String, String>, EngineError>) -> Self {
            Self {
                stats,
                alive: Arc::new(AtomicBool::new(true)),
                closed: Arc::new(AtomicBool::new(false)),
            }
        }
    }

    impl EngineClient for StubMemEngine {
        fn info(&self) -> EngineInfo {
            EngineInfo::default()
        }
        fn model_fingerprint(&self) -> &str {
            "stubfp"
        }
        fn prefill(
            &self,
            _: usize,
            _: &[u32],
            _: &[String],
            _: Option<&mut dyn FnMut(PrefillProgress)>,
            _: Option<&Arc<AtomicBool>>,
        ) -> Result<PrefillResult, EngineError> {
            Err(EngineError::generic("unused"))
        }
        fn decode(
            &self,
            _: usize,
            _: usize,
            _: &DecodeOptions,
            _: Option<&mut dyn FnMut(u32)>,
            _: Option<&Arc<AtomicBool>>,
        ) -> Result<DecodeResult, EngineError> {
            Err(EngineError::generic("unused"))
        }
        fn slot_reset(&self, _: usize) -> Result<(), EngineError> {
            Ok(())
        }
        fn gdn_save(&self, _: usize, _: &Path) -> Result<(), EngineError> {
            Ok(())
        }
        fn gdn_load(&self, _: usize, _: &Path) -> Result<(), EngineError> {
            Ok(())
        }
        fn kv_save(&self, _: usize, _: &Path, _: usize) -> Result<usize, EngineError> {
            Ok(0)
        }
        fn kv_load(&self, _: usize, _: &Path, _: isize) -> Result<(), EngineError> {
            Ok(())
        }
        fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
            self.stats.clone()
        }
        fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
            Ok(HashMap::new())
        }
        fn is_alive(&self) -> bool {
            self.alive.load(Ordering::Relaxed)
        }
        fn close(&self) {
            self.alive.store(false, Ordering::Relaxed);
            self.closed.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn estimate_required_mib_matches_measured_modes_and_overrides() {
        let tmp = TempDir::new().unwrap();
        let model = tmp.path().join("Compact-v3.strata");
        let mtp = tmp.path().join("MTP.strata");
        make_sparse(&model, COMPACT_V3_BYTES);
        make_sparse(&mtp, MTP_BYTES);

        // plain 1x8K int8
        let mut cfg = EngineLaunchConfig::new("qwen4-engine", &model);
        cfg.max_ctx = Some(8192);
        assert_eq!(estimate_required_mib(&cfg, 0), 14_431);

        // parallel=2 2x8K int8 (both split and `=` extra_args forms)
        cfg.extra_args = vec!["--parallel".to_string(), "2".to_string()];
        assert_eq!(estimate_required_mib(&cfg, 0), 14_673);
        cfg.extra_args = vec!["--parallel=2".to_string()];
        assert_eq!(estimate_required_mib(&cfg, 0), 14_673);
        cfg.extra_args.clear();

        // mtp 1x8K int8
        cfg.mtp_path = Some(mtp.clone());
        assert_eq!(estimate_required_mib(&cfg, 0), 14_819);

        // mtp 1x32K int8 (engine default) -> 15,155 MiB model + 512 headroom = 15,667 MiB (15.30 GiB)
        cfg.max_ctx = None;
        cfg.kv_format = None;
        let default_req = estimate_required_mib(&cfg, 0);
        assert_eq!(default_req, 15_155);
        assert_eq!(EngineManagerOptions::default().ram_headroom_mib, 512);
        assert_eq!(default_req + EngineManagerOptions::default().ram_headroom_mib, 15_667);

        // KV formats at 32K + MTP
        cfg.kv_format = Some("fp16".to_string());
        assert_eq!(estimate_required_mib(&cfg, 0), 15_603);
        cfg.kv_format = Some("k8v4".to_string());
        assert_eq!(estimate_required_mib(&cfg, 0), 15_059);
        cfg.kv_format = Some("q4_0".to_string());
        assert_eq!(estimate_required_mib(&cfg, 0), 14_963);

        // Explicit override short-circuits estimation
        assert_eq!(estimate_required_mib(&cfg, 12_345), 12_345);

        // Missing files fallback & pool cap behavior
        let mut missing = EngineLaunchConfig::new("qwen4-engine", PathBuf::from("/no/such/m.strata"));
        missing.mtp_path = Some(PathBuf::from("/no/such/mtp.strata"));
        assert_eq!(estimate_required_mib(&missing, 0), 15_158);
        missing.pool_mib = Some(10_000);
        assert_eq!(estimate_required_mib(&missing, 0), 10_256);
        missing.pool_mib = Some(0);
        assert_eq!(estimate_required_mib(&missing, 0), 15_158);
    }

    #[test]
    fn observed_required_mib_calibrates_from_mem_stats_and_respects_guards() {
        let tmp = TempDir::new().unwrap();
        let model = tmp.path().join("Compact-v3.strata");
        let mtp = tmp.path().join("MTP.strata");
        make_sparse(&model, COMPACT_V3_BYTES);
        make_sparse(&mtp, MTP_BYTES);

        let mut cfg = EngineLaunchConfig::new("qwen4-engine", &model);
        cfg.mtp_path = Some(mtp);

        // 1. Calibrates from MEM_STATS used_mib >= 2048 and persists across unload/reload
        let avail = Arc::new(Mutex::new(20_000u64));
        let avail_r = Arc::clone(&avail);
        let mgr = EngineManager::new(
            cfg.clone(),
            EngineManagerOptions {
                ram_headroom_mib: 1536,
                required_ram_mib: 0,
                engine_factory: Some(Arc::new(|_, _| {
                    Ok(Arc::new(StubMemEngine::new(Ok(HashMap::from([(
                        "used_mib".to_string(),
                        "14932".to_string(),
                    )])))) as Arc<dyn EngineClient>)
                })),
                meminfo_reader: Some(Arc::new(move || {
                    HashMap::from([
                        ("MemTotal".to_string(), 27_698),
                        ("MemAvailable".to_string(), *avail_r.lock().unwrap()),
                    ])
                })),
                ..EngineManagerOptions::default()
            },
        )
        .unwrap();

        assert_eq!(mgr.check_memory().required_mib, 15_155);
        mgr.ensure_loaded(false, "initial").unwrap();
        let after = mgr.check_memory();
        assert_eq!(after.required_mib, 15_122);
        assert_eq!(after.threshold_mib, 16_658);

        assert!(mgr.unload("test", true, true));
        assert_eq!(mgr.check_memory().required_mib, 15_122);

        *avail.lock().unwrap() = 16_650;
        match mgr.ensure_loaded(false, "reload_tight") {
            Err(ManagerError::InsufficientMemory(mc)) => {
                assert_eq!(mc.required_mib, 15_122);
                assert_eq!(mc.shortfall_mib, 8);
            }
            other => panic!("expected InsufficientMemory, got {other:?}"),
        }
        *avail.lock().unwrap() = 16_660;
        mgr.ensure_loaded(false, "reload_ok").unwrap();
        mgr.shutdown();

        // 2. Tiny mock used_mib (< 2048) and mem_stats errors do not overwrite estimate
        for stats in [
            Ok(HashMap::from([("used_mib".to_string(), "1000".to_string())])),
            Err(EngineError::generic("unsupported")),
        ] {
            let mgr = EngineManager::new(
                cfg.clone(),
                EngineManagerOptions {
                    required_ram_mib: 0,
                    engine_factory: Some(Arc::new(move |_, _| {
                        Ok(Arc::new(StubMemEngine::new(stats.clone())) as Arc<dyn EngineClient>)
                    })),
                    meminfo_reader: Some(Arc::new(|| {
                        HashMap::from([
                            ("MemTotal".to_string(), 27_698),
                            ("MemAvailable".to_string(), 20_000),
                        ])
                    })),
                    ..EngineManagerOptions::default()
                },
            )
            .unwrap();
            mgr.ensure_loaded(false, "test").unwrap();
            assert_eq!(mgr.check_memory().required_mib, 15_155);
            mgr.shutdown();
        }

        // 3. Explicit required_ram_mib override disables MEM_STATS calibration
        let mgr = EngineManager::new(
            cfg,
            EngineManagerOptions {
                required_ram_mib: 16_000,
                engine_factory: Some(Arc::new(|_, _| {
                    Ok(Arc::new(StubMemEngine::new(Ok(HashMap::from([(
                        "used_mib".to_string(),
                        "14932".to_string(),
                    )])))) as Arc<dyn EngineClient>)
                })),
                meminfo_reader: Some(Arc::new(|| {
                    HashMap::from([
                        ("MemTotal".to_string(), 27_698),
                        ("MemAvailable".to_string(), 20_000),
                    ])
                })),
                ..EngineManagerOptions::default()
            },
        )
        .unwrap();
        mgr.ensure_loaded(false, "override").unwrap();
        assert_eq!(mgr.check_memory().required_mib, 16_000);
        mgr.shutdown();
    }

    #[test]
    fn ensure_loaded_auto_recovers_when_engine_dies_unexpectedly() {
        struct StubHandle {
            alive: Arc<AtomicBool>,
            closed: Arc<AtomicBool>,
        }
        let instances: Arc<Mutex<Vec<StubHandle>>> = Arc::new(Mutex::new(Vec::new()));
        let inst_f = Arc::clone(&instances);
        let cfg = EngineLaunchConfig::new("qwen4-engine", PathBuf::from("/no/such/m.strata"));
        let mgr = EngineManager::new(
            cfg,
            EngineManagerOptions {
                required_ram_mib: 15_000,
                engine_factory: Some(Arc::new(move |_, _| {
                    let eng = StubMemEngine::new(Ok(HashMap::new()));
                    inst_f.lock().unwrap().push(StubHandle {
                        alive: Arc::clone(&eng.alive),
                        closed: Arc::clone(&eng.closed),
                    });
                    Ok(Arc::new(eng) as Arc<dyn EngineClient>)
                })),
                meminfo_reader: Some(Arc::new(|| {
                    HashMap::from([
                        ("MemTotal".to_string(), 27_698),
                        ("MemAvailable".to_string(), 20_000),
                    ])
                })),
                ..EngineManagerOptions::default()
            },
        )
        .unwrap();

        let hook_calls = Arc::new(AtomicU64::new(0));
        let hook_c = Arc::clone(&hook_calls);
        mgr.add_before_unload_hook(Arc::new(move || {
            hook_c.fetch_add(1, Ordering::Relaxed);
        }));

        // Initial load spawns engine #1
        mgr.ensure_loaded(false, "turn1").unwrap();
        assert!(mgr.is_loaded());
        assert_eq!(instances.lock().unwrap().len(), 1);
        assert_eq!(hook_calls.load(Ordering::Relaxed), 0);

        // Simulate unexpected child death
        instances.lock().unwrap()[0]
            .alive
            .store(false, Ordering::Relaxed);
        assert!(!mgr.is_loaded());
        assert!(!mgr.status_payload().loaded);

        // ensure_loaded detects dead engine, runs before_unload_hooks, closes dead engine, and respawns #2
        mgr.ensure_loaded(false, "turn2").unwrap();
        assert!(mgr.is_loaded());
        assert_eq!(instances.lock().unwrap().len(), 2);
        assert!(instances.lock().unwrap()[0].closed.load(Ordering::Relaxed));
        assert_eq!(hook_calls.load(Ordering::Relaxed), 1);
        let st = mgr.status_payload();
        assert_eq!(st.load_count, 2);
        assert_eq!(st.unload_count, 1);
        assert_eq!(st.last_unload_reason.as_deref(), Some("engine_died"));

        // acquire_lease(load=true) also recovers if engine #2 dies
        instances.lock().unwrap()[1]
            .alive
            .store(false, Ordering::Relaxed);
        let st = mgr.acquire_lease("tui-1", Some(60.0), true, false).unwrap();
        assert!(st.loaded);
        assert_eq!(instances.lock().unwrap().len(), 3);
        assert_eq!(hook_calls.load(Ordering::Relaxed), 2);

        mgr.shutdown();
    }

    #[test]
    fn check_vision_memory_uses_vision_file_size_plus_41_or_900_fallback_with_512_floor() {
        let tmp = TempDir::new().unwrap();
        let vision = tmp.path().join("Qwen4-35B-A3B-Vision.strata");
        // Exact real Vision checkpoint size from downloader.rs (893,190,144 bytes = 851 MiB)
        make_sparse(&vision, 893_190_144);

        let avail = Arc::new(Mutex::new(1000u64));
        let avail_r = Arc::clone(&avail);
        let mut cfg = EngineLaunchConfig::new("qwen4-engine", PathBuf::from("/no/such/m.strata"));
        cfg.vision_path = Some(vision);

        let mgr = EngineManager::new(
            cfg,
            EngineManagerOptions {
                meminfo_reader: Some(Arc::new(move || {
                    HashMap::from([
                        ("MemTotal".to_string(), 27_698),
                        ("MemAvailable".to_string(), *avail_r.lock().unwrap()),
                    ])
                })),
                ..EngineManagerOptions::default()
            },
        )
        .unwrap();

        // 851 + 41 = 892 MiB vision + 512 MiB default headroom = 1404 MiB
        let mc_low = mgr.check_vision_memory();
        assert_eq!(mc_low.required_mib, 892);
        assert_eq!(mc_low.headroom_mib, 512);
        assert_eq!(mc_low.threshold_mib, 1404);
        assert_eq!(mc_low.shortfall_mib, 404);
        assert!(!mc_low.ok);

        *avail.lock().unwrap() = 1404;
        let mc_ok = mgr.check_vision_memory();
        assert!(mc_ok.ok);
        assert_eq!(mc_ok.shortfall_mib, 0);
        mgr.shutdown();

        // Missing vision_path falls back to 900 MiB + 512 MiB = 1412 MiB
        let cfg_missing = EngineLaunchConfig::new("qwen4-engine", PathBuf::from("/no/such/m.strata"));
        let mgr2 = EngineManager::new(
            cfg_missing,
            EngineManagerOptions {
                meminfo_reader: Some(Arc::new(|| {
                    HashMap::from([
                        ("MemTotal".to_string(), 27_698),
                        ("MemAvailable".to_string(), 1200),
                    ])
                })),
                ..EngineManagerOptions::default()
            },
        )
        .unwrap();
        let mc_fb = mgr2.check_vision_memory();
        assert_eq!(mc_fb.required_mib, 900);
        assert_eq!(mc_fb.headroom_mib, 512);
        assert_eq!(mc_fb.threshold_mib, 1412);
        assert_eq!(mc_fb.shortfall_mib, 212);
        assert!(!mc_fb.ok);
        mgr2.shutdown();
    }
}
