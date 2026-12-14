use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

use crate::engine::{DecodeOptions, EngineClient, EngineError};
use crate::manager::{EngineManager, EngineStatusPayload, LiveMetricsSnapshot, LoadProgressSnapshot, ManagerError};
use crate::qwen4_format::{
    DEFAULT_MAX_TOOL_OUTPUT_TOKENS, ParsedToolCall, Qwen4StreamParser, StreamEvent,
    encode_delta_prompt, encode_full_prompt, normalize_effort,
};
use crate::state_store::{CommitParams, StateStore, StoreError};
use crate::tokenizer::Qwen4Tokenizer;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub code: String,
    pub details: Option<Value>,
}

impl ApiError {
    pub fn new(status: u16, message: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: code.into(),
            details: None,
        }
    }

    pub fn with_details(mut self, details: Value) -> Self {
        self.details = Some(details);
        self
    }

    pub fn to_body(&self) -> Value {
        let err_type = if self.status < 500 {
            "invalid_request_error"
        } else {
            "server_error"
        };
        let mut err = serde_json::Map::new();
        err.insert("message".to_string(), Value::String(self.message.clone()));
        err.insert("type".to_string(), Value::String(err_type.to_string()));
        err.insert("code".to_string(), Value::String(self.code.clone()));
        if let Some(d) = &self.details {
            err.insert("details".to_string(), d.clone());
        }
        json!({ "error": Value::Object(err) })
    }
}

impl From<ManagerError> for ApiError {
    fn from(err: ManagerError) -> Self {
        match err {
            ManagerError::InsufficientMemory(check) => {
                let msg = ManagerError::InsufficientMemory(check.clone()).message();
                ApiError::new(507, msg, "insufficient_memory")
                    .with_details(serde_json::to_value(check).unwrap_or(Value::Null))
            }
            ManagerError::InvalidArg(msg) => ApiError::new(400, msg, "invalid_request_error"),
            ManagerError::Engine(e) => ApiError::new(500, e.message, e.code),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HarnessConfig {
    pub model_id: String,
    pub default_effort: String,
    pub default_max_output_tokens: usize,
    pub max_tool_output_tokens: usize,
    pub default_temperature: f64,
    pub default_top_p: f64,
    pub default_top_k: usize,
    pub default_min_p: f64,
    pub default_spec: i32,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            model_id: "qwen4-35b-a3b-compact".to_string(),
            default_effort: "high".to_string(),
            default_max_output_tokens: 8192,
            max_tool_output_tokens: DEFAULT_MAX_TOOL_OUTPUT_TOKENS,
            default_temperature: 1.0,
            default_top_p: 0.95,
            default_top_k: 20,
            default_min_p: 0.0,
            default_spec: 1,
        }
    }
}

pub type EmitSseFn<'a> = &'a mut (dyn FnMut(&str, Value) + Send);

pub struct ResponsesService {
    engine: Arc<dyn EngineClient>,
    manager: Option<Arc<EngineManager>>,
    tok: Qwen4Tokenizer,
    store: Arc<StateStore>,
    cfg: HarnessConfig,
    exec_lock: Arc<Mutex<()>>,
}

fn new_id(prefix: &str) -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("{prefix}_{}", &hex[..24])
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

impl ResponsesService {
    pub fn new(
        engine: Arc<dyn EngineClient>,
        manager: Option<Arc<EngineManager>>,
        tokenizer: Qwen4Tokenizer,
        store: Arc<StateStore>,
        config: HarnessConfig,
    ) -> Arc<Self> {
        let exec_lock = manager
            .as_ref()
            .map(|m| m.exec_lock())
            .unwrap_or_else(|| Arc::new(Mutex::new(())));

        if let Some(mgr) = &manager {
            let store_clone = Arc::clone(&store);
            let tok_clone = tokenizer.clone();
            mgr.add_before_unload_hook(Arc::new(move || {
                let _ = store_clone.flush_hot_slot();
                store_clone.invalidate_hot_slot();
                tok_clone.release_resident();
            }));
        }

        Arc::new(Self {
            engine,
            manager,
            tok: tokenizer,
            store,
            cfg: config,
            exec_lock,
        })
    }

    pub fn store(&self) -> &Arc<StateStore> {
        &self.store
    }

    pub fn manager(&self) -> Option<&Arc<EngineManager>> {
        self.manager.as_ref()
    }

    pub fn engine_status(&self) -> EngineStatusPayload {
        if let Some(mgr) = &self.manager {
            return mgr.status_payload();
        }
        let info = self.engine.info();
        EngineStatusPayload {
            loaded: true,
            loading: false,
            active_leases: 0,
            leases: Vec::new(),
            lease_grace_s: 0.0,
            grace_remaining_s: 0.0,
            idle_timeout_s: 0.0,
            loaded_at: None,
            load_count: 1,
            unload_count: 0,
            last_unload_reason: None,
            memory: None,
            load_progress: LoadProgressSnapshot {
                state: "ready".to_string(),
                stage: "ready".to_string(),
                done_bytes: 0,
                total_bytes: 0,
                percent: 100.0,
                exact: true,
                elapsed_s: 0.0,
                bytes_per_sec: 0.0,
                error: None,
            },
            metrics: LiveMetricsSnapshot::idle(info.max_ctx),
        }
    }

    pub fn acquire_lease(&self, body: &Value) -> Result<EngineStatusPayload, ApiError> {
        let Some(obj) = body.as_object() else {
            return Err(ApiError::new(
                400,
                "Request body must be a JSON object",
                "invalid_request_error",
            ));
        };
        let client_id = obj
            .get("client_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if client_id.is_empty() {
            return Err(ApiError::new(
                400,
                "`client_id` must be a non-empty string",
                "invalid_request_error",
            ));
        }
        let ttl_s = obj.get("ttl_s").and_then(|v| v.as_f64());
        let load = obj.get("load").and_then(|v| v.as_bool()).unwrap_or(true);
        let force = obj.get("force").and_then(|v| v.as_bool()).unwrap_or(false);

        let Some(mgr) = &self.manager else {
            return Ok(self.engine_status());
        };
        mgr.acquire_lease(client_id, ttl_s, load, force)
            .map_err(ApiError::from)
    }

    pub fn release_lease(&self, client_id: &str, immediate: bool) -> EngineStatusPayload {
        if let Some(mgr) = &self.manager {
            mgr.release_lease(client_id, immediate)
        } else {
            self.engine_status()
        }
    }

    pub fn unload_engine(&self) -> Value {
        if let Some(mgr) = &self.manager {
            let unloaded = mgr.unload("manual", true, true);
            json!({
                "unloaded": unloaded,
                "status": mgr.status_payload(),
            })
        } else {
            json!({
                "unloaded": false,
                "status": self.engine_status(),
            })
        }
    }

    pub fn models_payload(&self) -> Value {
        let info = self.engine.info();
        json!({
            "object": "list",
            "data": [{
                "id": self.cfg.model_id,
                "object": "model",
                "created": now_unix_secs(),
                "owned_by": "local",
                "context_window": info.max_ctx,
                "max_tool_output_tokens": self.cfg.max_tool_output_tokens,
                "spec": info.spec,
                "vision": info.images,
            }]
        })
    }

    pub fn health_payload(&self) -> Value {
        let loaded = self.manager.as_ref().map(|m| m.is_loaded()).unwrap_or(true);
        let mut mem = serde_json::Map::new();
        let mut vision = serde_json::Map::new();
        if loaded
            && let Ok(_guard) = self.exec_lock.try_lock()
                && self.manager.as_ref().map(|m| m.is_loaded()).unwrap_or(true) {
                    if let Ok(ms) = self.engine.mem_stats() {
                        for (k, v) in ms {
                            mem.insert(k, Value::String(v));
                        }
                    }
                    if let Ok(vs) = self.engine.vision_status() {
                        for (k, v) in vs {
                            vision.insert(k, Value::String(v));
                        }
                    }
                }
        let info = self.engine.info();
        json!({
            "status": "ok",
            "model": self.cfg.model_id,
            "tokenizer_backend": self.tok.backend_name(),
            "engine_loaded": loaded,
            "engine": self.engine_status(),
            "max_ctx": info.max_ctx,
            "max_tool_output_tokens": self.cfg.max_tool_output_tokens,
            "spec": info.spec,
            "hot_response_id": self.store.hot_response_id(),
            "disk_cache_bytes": self.store.disk_usage_bytes(),
            "mem": Value::Object(mem),
            "vision": Value::Object(vision),
        })
    }

    pub fn get_response_object(&self, response_id: &str) -> Option<Value> {
        if !self.store.is_resumable(response_id) {
            return None;
        }
        let node = self.store.get_response(response_id).ok()??;
        if let Some(js) = node.response_json {
            return Some(js);
        }
        Some(json!({
            "id": node.response_id,
            "object": "response",
            "status": "completed",
            "model": self.cfg.model_id,
            "created_at": node.created_at as u64,
            "output": [],
        }))
    }

    pub fn delete_response(&self, response_id: &str) -> bool {
        self.store.delete_response(response_id).unwrap_or(false)
    }

    pub fn create_response(
        &self,
        body: &Value,
        emit_sse: Option<EmitSseFn<'_>>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<Value, ApiError> {
        let Some(obj) = body.as_object() else {
            return Err(ApiError::new(
                400,
                "Request body must be a JSON object",
                "invalid_request_error",
            ));
        };

        let req_model = obj
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.cfg.model_id)
            .to_string();

        let prev_id = obj
            .get("previous_response_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let instructions = match obj.get("instructions") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(_) => {
                return Err(ApiError::new(
                    400,
                    "`instructions` must be a string",
                    "invalid_request_error",
                ));
            }
        };

        let raw_input = obj.get("input");
        let tools = match obj.get("tools") {
            None | Some(Value::Null) => None,
            Some(Value::Array(arr)) => Some(arr.as_slice()),
            Some(_) => {
                return Err(ApiError::new(
                    400,
                    "`tools` must be a list",
                    "invalid_request_error",
                ));
            }
        };

        // Early validation before acquiring GPU lock or starting SSE headers.
        if let Some(pid) = &prev_id
            && !self.store.is_resumable(pid) {
                return Err(ApiError::new(
                    404,
                    format!("Previous response '{pid}' was not found or has been evicted."),
                    "previous_response_not_found",
                ));
            }

        let effort = normalize_effort(obj.get("reasoning"), &self.cfg.default_effort);
        let max_out = obj
            .get("max_output_tokens")
            .or_else(|| obj.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(self.cfg.default_max_output_tokens)
            .max(1);

        let temperature = obj
            .get("temperature")
            .and_then(|v| v.as_f64())
            .unwrap_or(self.cfg.default_temperature);
        let top_p = obj
            .get("top_p")
            .and_then(|v| v.as_f64())
            .unwrap_or(self.cfg.default_top_p);
        let top_k = obj
            .get("top_k")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(self.cfg.default_top_k);
        let min_p = obj
            .get("min_p")
            .and_then(|v| v.as_f64())
            .unwrap_or(self.cfg.default_min_p);
        let seed = obj.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
        let spec = obj
            .get("spec")
            .and_then(|v| v.as_i64())
            .map(|n| n as i32)
            .unwrap_or(self.cfg.default_spec);
        let store_flag = obj.get("store").and_then(|v| v.as_bool()).unwrap_or(true);

        let resp_id = new_id("resp");
        let created_at = now_unix_secs();
        let img_tmpdir = TempDir::with_prefix("chardx_img_")
            .map_err(|e| ApiError::new(500, format!("Failed to create temp dir: {e}"), "internal_error"))?;

        let _exec_guard = self.exec_lock.lock().unwrap();
        if let Some(mgr) = &self.manager {
            mgr.ensure_loaded_exec_locked(false, "request")
                .map_err(ApiError::from)?;
        }

        let res = self.execute_locked(
            &resp_id,
            created_at,
            &req_model,
            prev_id.as_deref(),
            instructions,
            raw_input,
            tools,
            &effort,
            max_out,
            DecodeOptions {
                temperature,
                top_p,
                top_k,
                min_p,
                seed,
                spec,
                stop_ids: Vec::new(),
            },
            store_flag,
            img_tmpdir.path(),
            emit_sse,
            abort,
        );

        if let Some(mgr) = &self.manager {
            mgr.mark_activity_done();
            mgr.update_metrics(|m| {
                m.generating = false;
                m.phase = "idle".to_string();
                m.live_tps = 0.0;
            });
        }

        res
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_locked(
        &self,
        resp_id: &str,
        created_at: u64,
        req_model: &str,
        prev_id: Option<&str>,
        instructions: Option<&str>,
        raw_input: Option<&Value>,
        tools: Option<&[Value]>,
        effort: &str,
        max_out: usize,
        decode_opts: DecodeOptions,
        store_flag: bool,
        img_tmpdir: &std::path::Path,
        mut emit_sse: Option<EmitSseFn<'_>>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<Value, ApiError> {
        // 1. Restore or reset slot 0 via StateStore
        let (parent, branch_id) = match self.store.prepare_for_request(prev_id) {
            Ok(v) => v,
            Err(StoreError::NotFound(msg)) => {
                return Err(ApiError::new(404, msg, "previous_response_not_found"));
            }
            Err(StoreError::Engine(e)) => {
                self.store.invalidate_hot_slot();
                let st = if e.code == "oom_kv_pages" { 507 } else { 500 };
                return Err(ApiError::new(st, e.message, e.code));
            }
            Err(e) => {
                return Err(ApiError::new(500, e.to_string(), "internal_error"));
            }
        };

        // 2. Encode prompt (full initial vs pure delta)
        let (enc, cached_tokens) = match &parent {
            None => {
                let enc = encode_full_prompt(
                    &self.tok,
                    instructions,
                    raw_input,
                    tools,
                    effort,
                    img_tmpdir,
                    self.cfg.max_tool_output_tokens,
                )
                .map_err(|e| ApiError::new(400, e, "invalid_request_error"))?;
                (enc, 0usize)
            }
            Some(p) => {
                let eff = if effort.is_empty() {
                    p.effort.as_str()
                } else {
                    effort
                };
                let enc = encode_delta_prompt(
                    &self.tok,
                    raw_input,
                    eff,
                    p.ended_with_im_end,
                    img_tmpdir,
                    self.cfg.max_tool_output_tokens,
                )
                .map_err(|e| ApiError::new(400, e, "invalid_request_error"))?;
                (enc, p.pos)
            }
        };

        for ev in &enc.truncated_tool_outputs {
            log::info!(
                "Capped tool output on {resp_id}: {} -> {} tokens (limit={})",
                ev.original_tokens,
                ev.truncated_tokens,
                ev.limit_tokens
            );
        }

        if enc.token_ids.is_empty() {
            return Err(ApiError::new(
                400,
                "Encoded prompt is empty",
                "invalid_request_error",
            ));
        }

        let max_ctx = self.engine.info().max_ctx;
        if cached_tokens + enc.token_ids.len() >= max_ctx {
            return Err(ApiError::new(
                400,
                format!(
                    "Context length exceeded ({} cached + {} new >= max_ctx {})",
                    cached_tokens,
                    enc.token_ids.len(),
                    max_ctx
                ),
                "context_length_exceeded",
            ));
        }

        let mut seq: u64 = 0;
        let send = |emit: &mut Option<EmitSseFn<'_>>, seq: &mut u64, ev_type: &str, mut payload: Value| {
            let Some(cb) = emit.as_deref_mut() else {
                return;
            };
            if let Some(map) = payload.as_object_mut() {
                map.insert("type".to_string(), Value::String(ev_type.to_string()));
                map.insert("sequence_number".to_string(), json!(*seq));
            }
            *seq += 1;
            cb(ev_type, payload);
        };

        let base_resp = json!({
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "in_progress",
            "model": req_model,
            "previous_response_id": prev_id,
            "output": [],
            "usage": Value::Null,
        });
        send(&mut emit_sse, &mut seq, "response.created", json!({ "response": base_resp }));
        send(&mut emit_sse, &mut seq, "response.in_progress", json!({ "response": base_resp }));

        let prompt_new_tokens = enc.token_ids.len();
        if let Some(mgr) = &self.manager {
            mgr.update_metrics(|m| {
                m.generating = true;
                m.phase = "prefill".to_string();
                m.used_tokens = cached_tokens;
                m.max_ctx = max_ctx;
                m.cached_tokens = cached_tokens;
                m.prefill_done = 0;
                m.prefill_total = prompt_new_tokens;
                m.output_tokens = 0;
                m.live_tps = 0.0;
            });
        }

        // 3. Run PREFILL on slot 0 (with live chunk progress telemetry)
        let pf = {
            let mgr_opt = self.manager.clone();
            let mut on_pp = |pp: crate::engine::PrefillProgress| {
                let used = cached_tokens + pp.done;
                if let Some(mgr) = &mgr_opt {
                    mgr.update_metrics(|m| {
                        m.phase = "prefill".to_string();
                        m.used_tokens = used;
                        m.prefill_done = pp.done;
                        m.prefill_total = pp.total;
                        m.prefill_tps = round1(pp.tps);
                    });
                }
                send(
                    &mut emit_sse,
                    &mut seq,
                    "chardx.metrics",
                    json!({
                        "phase": "prefill",
                        "used_tokens": used,
                        "max_ctx": max_ctx,
                        "cached_tokens": cached_tokens,
                        "prefill_done": pp.done,
                        "prefill_total": pp.total,
                        "output_tokens": 0,
                        "prefill_tps": round1(pp.tps),
                        "decode_tps": 0.0,
                        "live_tps": 0.0,
                    }),
                );
            };
            match self
                .engine
                .prefill(0, &enc.token_ids, &enc.images, Some(&mut on_pp), abort)
            {
                Ok(pf) => pf,
                Err(exc) => {
                    self.store.invalidate_hot_slot();
                    return Err(engine_err_to_api(exc));
                }
            }
        };

        if let Some(mgr) = &self.manager {
            mgr.update_metrics(|m| {
                m.phase = "decode".to_string();
                m.used_tokens = pf.pos;
                m.prefill_done = prompt_new_tokens;
                m.prefill_total = prompt_new_tokens;
                m.prefill_tps = round1(pf.tps);
            });
        }
        send(
            &mut emit_sse,
            &mut seq,
            "chardx.metrics",
            json!({
                "phase": "prefill_done",
                "used_tokens": pf.pos,
                "max_ctx": max_ctx,
                "cached_tokens": cached_tokens,
                "prefill_done": prompt_new_tokens,
                "prefill_total": prompt_new_tokens,
                "output_tokens": 0,
                "prefill_ms": round2(pf.ms),
                "prefill_tps": round1(pf.tps),
                "decode_tps": 0.0,
                "live_tps": 0.0,
            }),
        );

        // 4. Streaming DECODE + OpenAI Responses SSE state machine + smooth live TPS telemetry
        let mut parser = Qwen4StreamParser::new(self.tok.clone(), enc.effort != "off", tools);
        let mut state = SseTurnState::new();
        let decode_t0 = Instant::now();
        let mut token_times: VecDeque<Instant> = VecDeque::with_capacity(64);
        let mut last_metrics_emit = Instant::now() - Duration::from_secs(1);
        let mut emitted_count: usize = 0;

        let dec = {
            let mgr_opt = self.manager.clone();
            let mut on_tok = |tid: u32| {
                let evs = parser.push_token(tid);
                state.handle_events(evs, &mut emit_sse, &mut seq);

                emitted_count += 1;
                let now = Instant::now();
                token_times.push_back(now);
                while token_times.len() > 2
                    && now.duration_since(*token_times.front().unwrap()) > Duration::from_secs(1)
                {
                    token_times.pop_front();
                }

                let should_emit = emitted_count <= 2
                    || now.duration_since(last_metrics_emit) >= Duration::from_millis(80);
                if should_emit {
                    last_metrics_emit = now;
                    let total_dt = now.duration_since(decode_t0).as_secs_f64().max(1e-6);
                    let avg_tps = (emitted_count as f64) / total_dt;
                    let live_tps = if token_times.len() >= 4 {
                        let wdt = now
                            .duration_since(*token_times.front().unwrap())
                            .as_secs_f64();
                        if wdt >= 0.05 {
                            ((token_times.len() - 1) as f64) / wdt
                        } else {
                            avg_tps
                        }
                    } else {
                        avg_tps
                    };
                    let used = pf.pos + emitted_count;
                    if let Some(mgr) = &mgr_opt {
                        mgr.update_metrics(|m| {
                            m.phase = "decode".to_string();
                            m.used_tokens = used;
                            m.output_tokens = emitted_count;
                            m.decode_tps = round2(avg_tps);
                            m.live_tps = round2(live_tps);
                        });
                    }
                    send(
                        &mut emit_sse,
                        &mut seq,
                        "chardx.metrics",
                        json!({
                            "phase": "decode",
                            "used_tokens": used,
                            "max_ctx": max_ctx,
                            "cached_tokens": cached_tokens,
                            "output_tokens": emitted_count,
                            "prefill_tps": round1(pf.tps),
                            "decode_tps": round2(avg_tps),
                            "live_tps": round2(live_tps),
                        }),
                    );
                }
            };

            match self
                .engine
                .decode(0, max_out, &decode_opts, Some(&mut on_tok), abort)
            {
                Ok(dec) => dec,
                Err(exc) => {
                    self.store.invalidate_hot_slot();
                    return Err(engine_err_to_api(exc));
                }
            }
        };

        let tail_evs = parser.finish();
        state.handle_events(tail_evs, &mut emit_sse, &mut seq);
        state.close_reasoning(&mut emit_sse, &mut seq);
        state.close_message(&mut emit_sse, &mut seq);

        let final_pos = pf.pos + dec.tokens.len();
        let ended_with_im_end = dec
            .tokens
            .last()
            .map(|&t| t == self.tok.id_im_end() || t == self.tok.id_endoftext())
            .unwrap_or(false);

        let (resp_status, incomplete_details) = match dec.finish_reason.as_str() {
            "stop" => ("completed", Value::Null),
            "length" => ("incomplete", json!({ "reason": "max_output_tokens" })),
            "cancel" => ("incomplete", json!({ "reason": "cancelled" })),
            "oom" => ("incomplete", json!({ "reason": "oom_kv_pages" })),
            other => ("failed", json!({ "reason": other })),
        };

        let total_input_tokens = cached_tokens + enc.token_ids.len();
        let output_tokens = dec.tokens.len();

        let final_resp = json!({
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": resp_status,
            "incomplete_details": incomplete_details,
            "model": req_model,
            "previous_response_id": prev_id,
            "output": state.output_items,
            "usage": {
                "input_tokens": total_input_tokens,
                "input_tokens_details": { "cached_tokens": cached_tokens },
                "output_tokens": output_tokens,
                "output_tokens_details": { "reasoning_tokens": parser.reasoning_tokens },
                "total_tokens": total_input_tokens + output_tokens,
            },
            "metadata": {
                "branch_id": branch_id,
                "slot_pos": final_pos,
                "used_tokens": final_pos,
                "max_ctx": max_ctx,
                "cached_tokens": cached_tokens,
                "prefill_ms": round2(pf.ms),
                "prefill_tps": round1(pf.tps),
                "decode_ms": round2(dec.decode_ms),
                "decode_tps": round2(dec.tps),
            }
        });

        if let Some(mgr) = &self.manager {
            mgr.update_metrics(|m| {
                m.used_tokens = final_pos;
                m.max_ctx = max_ctx;
                m.cached_tokens = cached_tokens;
                m.output_tokens = output_tokens;
                m.prefill_tps = round1(pf.tps);
                m.decode_tps = round2(dec.tps);
            });
        }

        // 5. Commit DAG node & apply checkpoint policy
        if store_flag && dec.finish_reason != "oom" && dec.finish_reason != "nonfinite" {
            let mut turn_delta_tokens = Vec::with_capacity(enc.token_ids.len() + dec.tokens.len());
            turn_delta_tokens.extend_from_slice(&enc.token_ids);
            turn_delta_tokens.extend_from_slice(&dec.tokens);
            let commit_res = self.store.commit_response(CommitParams {
                response_id: resp_id,
                parent_id: parent.as_ref().map(|p| p.response_id.as_str()),
                branch_id: &branch_id,
                pos: final_pos,
                ended_with_im_end,
                delta_tokens: &turn_delta_tokens,
                effort: &enc.effort,
                has_tool_calls: !state.tool_calls_seen.is_empty(),
                response_json: &final_resp,
            });
            if let Err(e) = commit_res {
                log::error!("StateStore commit_response failed: {e}");
            }
        } else if dec.finish_reason == "oom" || dec.finish_reason == "nonfinite" {
            self.store.invalidate_hot_slot();
        }

        let terminal_event = if resp_status == "completed" {
            "response.completed"
        } else {
            "response.incomplete"
        };
        send(
            &mut emit_sse,
            &mut seq,
            terminal_event,
            json!({ "response": final_resp }),
        );
        Ok(final_resp)
    }
}

fn engine_err_to_api(exc: EngineError) -> ApiError {
    let status = if exc.code == "oom_kv_pages" { 507 } else { 500 };
    ApiError::new(status, exc.message, exc.code)
}

struct SseTurnState {
    output_items: Vec<Value>,
    output_index: usize,
    rs_open: bool,
    rs_id: String,
    rs_idx: usize,
    rs_buf: String,
    msg_open: bool,
    msg_id: String,
    msg_idx: usize,
    msg_buf: String,
    tool_calls_seen: Vec<ParsedToolCall>,
}

impl SseTurnState {
    fn new() -> Self {
        Self {
            output_items: Vec::new(),
            output_index: 0,
            rs_open: false,
            rs_id: String::new(),
            rs_idx: 0,
            rs_buf: String::new(),
            msg_open: false,
            msg_id: String::new(),
            msg_idx: 0,
            msg_buf: String::new(),
            tool_calls_seen: Vec::new(),
        }
    }

    fn emit(emit_sse: &mut Option<EmitSseFn<'_>>, seq: &mut u64, ev_type: &str, mut payload: Value) {
        let Some(cb) = emit_sse.as_deref_mut() else {
            return;
        };
        if let Some(map) = payload.as_object_mut() {
            map.insert("type".to_string(), Value::String(ev_type.to_string()));
            map.insert("sequence_number".to_string(), json!(*seq));
        }
        *seq += 1;
        cb(ev_type, payload);
    }

    fn open_reasoning(&mut self, emit_sse: &mut Option<EmitSseFn<'_>>, seq: &mut u64) {
        if self.rs_open {
            return;
        }
        self.rs_open = true;
        self.rs_id = new_id("rs");
        self.rs_idx = self.output_index;
        self.output_index += 1;
        self.rs_buf.clear();
        Self::emit(
            emit_sse,
            seq,
            "response.output_item.added",
            json!({
                "output_index": self.rs_idx,
                "item": { "id": self.rs_id, "type": "reasoning", "status": "in_progress", "summary": [] }
            }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.reasoning_summary_part.added",
            json!({
                "item_id": self.rs_id,
                "output_index": self.rs_idx,
                "summary_index": 0,
                "part": { "type": "summary_text", "text": "" }
            }),
        );
    }

    fn close_reasoning(&mut self, emit_sse: &mut Option<EmitSseFn<'_>>, seq: &mut u64) {
        if !self.rs_open {
            return;
        }
        self.rs_open = false;
        let full_rs = std::mem::take(&mut self.rs_buf);
        let part = json!({ "type": "summary_text", "text": full_rs });
        let item = json!({ "id": self.rs_id, "type": "reasoning", "status": "completed", "summary": [part] });
        Self::emit(
            emit_sse,
            seq,
            "response.reasoning_summary_text.done",
            json!({ "item_id": self.rs_id, "output_index": self.rs_idx, "summary_index": 0, "text": full_rs }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.reasoning_summary_part.done",
            json!({ "item_id": self.rs_id, "output_index": self.rs_idx, "summary_index": 0, "part": part }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.output_item.done",
            json!({ "output_index": self.rs_idx, "item": item }),
        );
        self.output_items.push(item);
    }

    fn open_message(&mut self, emit_sse: &mut Option<EmitSseFn<'_>>, seq: &mut u64) {
        if self.msg_open {
            return;
        }
        self.close_reasoning(emit_sse, seq);
        self.msg_open = true;
        self.msg_id = new_id("msg");
        self.msg_idx = self.output_index;
        self.output_index += 1;
        self.msg_buf.clear();
        Self::emit(
            emit_sse,
            seq,
            "response.output_item.added",
            json!({
                "output_index": self.msg_idx,
                "item": {
                    "id": self.msg_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": []
                }
            }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.content_part.added",
            json!({
                "item_id": self.msg_id,
                "output_index": self.msg_idx,
                "content_index": 0,
                "part": { "type": "output_text", "text": "", "annotations": [] }
            }),
        );
    }

    fn close_message(&mut self, emit_sse: &mut Option<EmitSseFn<'_>>, seq: &mut u64) {
        if !self.msg_open {
            return;
        }
        self.msg_open = false;
        let full_txt = std::mem::take(&mut self.msg_buf);
        let part = json!({ "type": "output_text", "text": full_txt, "annotations": [] });
        let item = json!({
            "id": self.msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part]
        });
        Self::emit(
            emit_sse,
            seq,
            "response.output_text.done",
            json!({ "item_id": self.msg_id, "output_index": self.msg_idx, "content_index": 0, "text": full_txt }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.content_part.done",
            json!({ "item_id": self.msg_id, "output_index": self.msg_idx, "content_index": 0, "part": part }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.output_item.done",
            json!({ "output_index": self.msg_idx, "item": item }),
        );
        self.output_items.push(item);
    }

    fn emit_tool_call(
        &mut self,
        tc: ParsedToolCall,
        emit_sse: &mut Option<EmitSseFn<'_>>,
        seq: &mut u64,
    ) {
        self.close_reasoning(emit_sse, seq);
        self.close_message(emit_sse, seq);
        let fc_id = new_id("fc");
        let idx = self.output_index;
        self.output_index += 1;

        let in_prog = json!({
            "id": fc_id,
            "type": "function_call",
            "status": "in_progress",
            "call_id": tc.call_id,
            "name": tc.name,
            "arguments": "",
        });
        let done_item = json!({
            "id": fc_id,
            "type": "function_call",
            "status": "completed",
            "call_id": tc.call_id,
            "name": tc.name,
            "arguments": tc.arguments_json,
        });
        Self::emit(
            emit_sse,
            seq,
            "response.output_item.added",
            json!({ "output_index": idx, "item": in_prog }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.function_call_arguments.delta",
            json!({ "item_id": fc_id, "output_index": idx, "delta": tc.arguments_json }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.function_call_arguments.done",
            json!({ "item_id": fc_id, "output_index": idx, "name": tc.name, "arguments": tc.arguments_json }),
        );
        Self::emit(
            emit_sse,
            seq,
            "response.output_item.done",
            json!({ "output_index": idx, "item": done_item }),
        );
        self.output_items.push(done_item);
        self.tool_calls_seen.push(tc);
    }

    fn handle_events(
        &mut self,
        evs: Vec<StreamEvent>,
        emit_sse: &mut Option<EmitSseFn<'_>>,
        seq: &mut u64,
    ) {
        for ev in evs {
            match ev {
                StreamEvent::ReasoningDelta(txt) => {
                    self.open_reasoning(emit_sse, seq);
                    self.rs_buf.push_str(&txt);
                    Self::emit(
                        emit_sse,
                        seq,
                        "response.reasoning_summary_text.delta",
                        json!({
                            "item_id": self.rs_id,
                            "output_index": self.rs_idx,
                            "summary_index": 0,
                            "delta": txt
                        }),
                    );
                }
                StreamEvent::TextDelta(txt) => {
                    self.open_message(emit_sse, seq);
                    self.msg_buf.push_str(&txt);
                    Self::emit(
                        emit_sse,
                        seq,
                        "response.output_text.delta",
                        json!({
                            "item_id": self.msg_id,
                            "output_index": self.msg_idx,
                            "content_index": 0,
                            "delta": txt
                        }),
                    );
                }
                StreamEvent::ToolCall(tc) => {
                    self.emit_tool_call(tc, emit_sse, seq);
                }
            }
        }
    }
}
