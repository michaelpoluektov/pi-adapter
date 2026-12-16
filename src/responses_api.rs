use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::engine::{DecodeOptions, EngineClient, EngineError};
use crate::manager::{
    EngineManager, EngineStatusPayload, LiveMetricsSnapshot, LoadProgressSnapshot, ManagerError,
};
use crate::qwen4_format::{
    DEFAULT_MAX_TOOL_OUTPUT_TOKENS, ParsedToolCall, Qwen4StreamParser, StreamEvent,
    TempImageFiles, encode_delta_prompt, encode_full_prompt_split, encode_system_prefix,
    normalize_effort, prompt_ends_in_think,
};
use crate::state_store::{
    CommitParams, PrefixPrepare, StateStore, StoreError, hash_prefix_tokens,
};
use crate::tokenizer::Qwen4Tokenizer;
use crate::util::{rand_hex, round1, round2};

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub code: String,
    pub scope: Option<String>,
    pub details: Option<Value>,
}

impl ApiError {
    pub fn new(status: u16, message: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: code.into(),
            scope: None,
            details: None,
        }
    }

    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = Some(scope.into());
        self
    }

    pub fn with_details(mut self, details: Value) -> Self {
        self.details = Some(details);
        self
    }

    pub fn insufficient_vision_memory(check: crate::manager::MemoryCheck) -> Self {
        let msg = format!(
            "Insufficient available RAM to load Vision encoder: need {} MiB ({} MiB vision + {} MiB headroom), {} MiB available (short by {} MiB).",
            check.threshold_mib,
            check.required_mib,
            check.headroom_mib,
            check.mem_available_mib,
            check.shortfall_mib
        );
        Self::new(507, msg, "insufficient_memory")
            .with_scope("vision")
            .with_details(serde_json::to_value(check).unwrap_or(Value::Null))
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
        if let Some(scope) = &self.scope {
            err.insert("scope".to_string(), Value::String(scope.clone()));
        }
        if let Some(d) = &self.details {
            err.insert("details".to_string(), d.clone());
            if self.code == "insufficient_memory" {
                err.insert("memory".to_string(), d.clone());
            }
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
    pub default_post_temperature: f64,
    pub default_top_p: f64,
    pub default_non_thinking_temperature: f64,
    pub default_non_thinking_top_p: f64,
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
            default_post_temperature: 0.3,
            default_top_p: 0.95,
            default_non_thinking_temperature: 0.7,
            default_non_thinking_top_p: 0.80,
            default_top_k: 20,
            default_min_p: 0.0,
            default_spec: -1,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SamplingRequestParams {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub min_p: Option<f64>,
    pub seed: Option<u64>,
    pub spec: Option<i32>,
}

/// Resolve effective engine `DECODE` sampling options for a turn:
/// - Thinking ON without explicit `temperature`: `temp=1.0`, `top_p=0.95` (unless overridden),
///   `top_k=20`, plus phase switching (`post_temp=0.3`, dynamic `<think>`/`</think>` IDs, `in_think`).
/// - Thinking OFF (`effort == "off"`): `temp=0.7`, `top_p=0.80` (unless overridden), `top_k=20`, no `post_temp`.
/// - Explicit caller `temperature`: forward caller's `temperature` untouched and omit `post_temp`.
pub fn resolve_decode_options(
    cfg: &HarnessConfig,
    effective_effort: &str,
    req: &SamplingRequestParams,
    think_ids: Option<(u32, u32)>,
    prompt_tokens: &[u32],
) -> DecodeOptions {
    let thinking_on = effective_effort != "off";
    let default_temp = if thinking_on {
        cfg.default_temperature
    } else {
        cfg.default_non_thinking_temperature
    };
    let default_top_p = if thinking_on {
        cfg.default_top_p
    } else {
        cfg.default_non_thinking_top_p
    };

    let (post_temp, think_start_id, think_end_id, in_think) =
        if thinking_on && req.temperature.is_none() && cfg.default_post_temperature >= 0.0 {
            if let Some((ts, te)) = think_ids {
                (
                    Some(cfg.default_post_temperature),
                    Some(ts),
                    Some(te),
                    prompt_ends_in_think(prompt_tokens, ts, te),
                )
            } else {
                (None, None, None, false)
            }
        } else {
            (None, None, None, false)
        };

    DecodeOptions {
        temperature: req.temperature.unwrap_or(default_temp),
        top_p: req.top_p.unwrap_or(default_top_p),
        top_k: req.top_k.unwrap_or(cfg.default_top_k),
        min_p: req.min_p.unwrap_or(cfg.default_min_p),
        seed: req.seed.unwrap_or(0),
        spec: req.spec.unwrap_or(cfg.default_spec),
        stop_ids: Vec::new(),
        post_temp,
        think_start_id,
        think_end_id,
        in_think,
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
    format!("{prefix}_{}", rand_hex(12))
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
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
                percent: 100.0,
                exact: true,
                ..LoadProgressSnapshot::default()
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
            && self.manager.as_ref().map(|m| m.is_loaded()).unwrap_or(true)
        {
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

    pub fn is_response_resumable(&self, response_id: &str) -> bool {
        self.store.is_resumable(response_id)
    }

    pub fn get_response_object(&self, response_id: &str) -> Option<Value> {
        let node = self.store.get_resumable_response(response_id).ok()??;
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

    pub fn warmup_prefix(&self, body: &Value) -> Result<Value, ApiError> {
        let Some(obj) = body.as_object() else {
            return Err(ApiError::new(
                400,
                "Request body must be a JSON object",
                "invalid_request_error",
            ));
        };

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
        let reasoning_opt = obj
            .get("reasoning")
            .filter(|v| !v.is_null())
            .or_else(|| obj.get("thinking").filter(|v| !v.is_null()));
        let effort = normalize_effort(reasoning_opt, &self.cfg.default_effort);

        // Background warmup must never trigger a model load or 507 insufficient_memory error.
        if let Some(mgr) = &self.manager
            && !mgr.is_loaded()
        {
            return Ok(json!({
                "status": "skipped",
                "reason": "engine_not_loaded",
            }));
        }

        let mut img_temps = TempImageFiles::default();
        let (prefix_tokens, prefix_images) = encode_system_prefix(
            &self.tok,
            instructions,
            raw_input,
            tools,
            &effort,
            &mut img_temps,
        )
        .map_err(|e| ApiError::new(400, e, "invalid_request_error"))?;

        if prefix_tokens.is_empty() || !prefix_images.is_empty() {
            return Ok(json!({
                "status": "skipped",
                "reason": "uncacheable_prefix",
            }));
        }

        let max_ctx = self.engine.info().max_ctx;
        if prefix_tokens.len() >= max_ctx {
            return Err(ApiError::new(
                400,
                format!(
                    "Prefix length {} exceeds max_ctx {}",
                    prefix_tokens.len(),
                    max_ctx
                ),
                "context_length_exceeded",
            ));
        }

        let prefix_hash = hash_prefix_tokens(&prefix_tokens);

        let _exec_guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mgr) = &self.manager
            && !mgr.is_loaded()
        {
            return Ok(json!({
                "status": "skipped",
                "reason": "engine_not_loaded",
            }));
        }

        let warm_res = match self.store.warmup_prefix_slot(&prefix_hash) {
            Ok(Some(pos)) => Ok(json!({
                "status": "warm",
                "prefix_hash": prefix_hash,
                "cached": true,
                "prefix_tokens": pos,
            })),
            Ok(None) => {
                let pf = match self.engine.prefill(0, &prefix_tokens, &[], None, None) {
                    Ok(pf) => pf,
                    Err(exc) => {
                        self.store.invalidate_hot_slot();
                        return Err(engine_err_to_api(exc));
                    }
                };
                if let Err(e) = self.store.save_prefix_checkpoint(&prefix_hash, pf.pos, true) {
                    self.store.invalidate_hot_slot();
                    return Err(match e {
                        StoreError::Engine(exc) => engine_err_to_api(exc),
                        other => ApiError::new(500, other.to_string(), "internal_error"),
                    });
                }
                Ok(json!({
                    "status": "warm",
                    "prefix_hash": prefix_hash,
                    "cached": false,
                    "prefix_tokens": pf.pos,
                }))
            }
            Err(StoreError::Engine(e)) => {
                self.store.invalidate_hot_slot();
                Err(engine_err_to_api(e))
            }
            Err(e) => Err(ApiError::new(500, e.to_string(), "internal_error")),
        };

        if let Some(mgr) = &self.manager {
            mgr.mark_activity_done();
        }
        warm_res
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
            && !self.store.is_resumable(pid)
        {
            return Err(ApiError::new(
                404,
                format!("Previous response '{pid}' was not found or has been evicted."),
                "previous_response_not_found",
            ));
        }

        let reasoning_opt = obj
            .get("reasoning")
            .filter(|v| !v.is_null())
            .or_else(|| obj.get("thinking").filter(|v| !v.is_null()));
        let effort = normalize_effort(reasoning_opt, &self.cfg.default_effort);
        let max_out = obj
            .get("max_output_tokens")
            .or_else(|| obj.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(self.cfg.default_max_output_tokens)
            .max(1);

        let sampling_req = SamplingRequestParams {
            temperature: obj.get("temperature").and_then(|v| v.as_f64()),
            top_p: obj.get("top_p").and_then(|v| v.as_f64()),
            top_k: obj.get("top_k").and_then(|v| v.as_u64()).map(|n| n as usize),
            min_p: obj.get("min_p").and_then(|v| v.as_f64()),
            seed: obj.get("seed").and_then(|v| v.as_u64()),
            spec: obj.get("spec").and_then(|v| v.as_i64()).map(|n| n as i32),
        };
        let store_flag = obj.get("store").and_then(|v| v.as_bool()).unwrap_or(true);
        let force_vision = obj
            .get("force_vision")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let resp_id = new_id("resp");
        let created_at = now_unix_secs();

        let _exec_guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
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
            &sampling_req,
            store_flag,
            force_vision,
            SseEmitter::new(emit_sse),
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
        sampling_req: &SamplingRequestParams,
        store_flag: bool,
        force_vision: bool,
        mut emitter: SseEmitter<'_>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<Value, ApiError> {
        // 1 & 2. Encode prompt and prepare slot 0 via StateStore (delta resume vs prefix-cached fresh turn)
        let mut img_temps = TempImageFiles::default();
        let max_ctx = self.engine.info().max_ctx;

        enum PrefillPlan {
            Single {
                token_ids: Vec<u32>,
                images: Vec<String>,
            },
            PrefixMiss {
                prefix_hash: String,
                prefix_ids: Vec<u32>,
                suffix_ids: Vec<u32>,
                suffix_images: Vec<String>,
            },
        }

        let (
            parent,
            branch_id,
            cached_tokens,
            effective_effort,
            truncated_tool_outputs,
            prefill_plan,
            prompt_tokens_for_commit,
        ) = if let Some(pid) = prev_id {
            let (parent, branch_id) = match self.store.prepare_for_request(Some(pid)) {
                Ok(v) => v,
                Err(StoreError::NotFound(msg)) => {
                    return Err(ApiError::new(404, msg, "previous_response_not_found"));
                }
                Err(StoreError::Engine(e)) => {
                    self.store.invalidate_hot_slot();
                    return Err(engine_err_to_api(e));
                }
                Err(e) => {
                    return Err(ApiError::new(500, e.to_string(), "internal_error"));
                }
            };
            let p = parent.as_ref().expect("parent must exist when prev_id is Some");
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
                &mut img_temps,
                self.cfg.max_tool_output_tokens,
            )
            .map_err(|e| ApiError::new(400, e, "invalid_request_error"))?;

            let cached = p.pos;
            let commit_toks = enc.token_ids.clone();
            (
                parent,
                branch_id,
                cached,
                enc.effort,
                enc.truncated_tool_outputs,
                PrefillPlan::Single {
                    token_ids: enc.token_ids,
                    images: enc.images,
                },
                commit_toks,
            )
        } else {
            let split = encode_full_prompt_split(
                &self.tok,
                instructions,
                raw_input,
                tools,
                effort,
                &mut img_temps,
                self.cfg.max_tool_output_tokens,
            )
            .map_err(|e| ApiError::new(400, e, "invalid_request_error"))?;

            let total_prompt_len = split.prefix_token_ids.len() + split.suffix_token_ids.len();
            if total_prompt_len == 0 {
                return Err(ApiError::new(
                    400,
                    "Encoded prompt is empty",
                    "invalid_request_error",
                ));
            }
            if total_prompt_len >= max_ctx {
                return Err(ApiError::new(
                    400,
                    format!(
                        "Context length exceeded (0 cached + {total_prompt_len} new >= max_ctx {max_ctx})"
                    ),
                    "context_length_exceeded",
                ));
            }

            let mut commit_toks = Vec::with_capacity(total_prompt_len);
            commit_toks.extend_from_slice(&split.prefix_token_ids);
            commit_toks.extend_from_slice(&split.suffix_token_ids);

            if !split.prefix_token_ids.is_empty() && split.prefix_images.is_empty() {
                let prefix_hash = hash_prefix_tokens(&split.prefix_token_ids);
                let prep = match self.store.prepare_for_prefix(&prefix_hash) {
                    Ok(v) => v,
                    Err(StoreError::Engine(e)) => {
                        self.store.invalidate_hot_slot();
                        return Err(engine_err_to_api(e));
                    }
                    Err(e) => {
                        return Err(ApiError::new(500, e.to_string(), "internal_error"));
                    }
                };
                match prep {
                    PrefixPrepare::Hot { branch_id, pos }
                    | PrefixPrepare::Loaded { branch_id, pos } => (
                        None,
                        branch_id,
                        pos,
                        split.effort,
                        split.truncated_tool_outputs,
                        PrefillPlan::Single {
                            token_ids: split.suffix_token_ids,
                            images: split.suffix_images,
                        },
                        commit_toks,
                    ),
                    PrefixPrepare::Miss { branch_id } => (
                        None,
                        branch_id,
                        0usize,
                        split.effort,
                        split.truncated_tool_outputs,
                        PrefillPlan::PrefixMiss {
                            prefix_hash,
                            prefix_ids: split.prefix_token_ids,
                            suffix_ids: split.suffix_token_ids,
                            suffix_images: split.suffix_images,
                        },
                        commit_toks,
                    ),
                }
            } else {
                let (_, branch_id) = match self.store.prepare_for_request(None) {
                    Ok(v) => v,
                    Err(StoreError::Engine(e)) => {
                        self.store.invalidate_hot_slot();
                        return Err(engine_err_to_api(e));
                    }
                    Err(e) => {
                        return Err(ApiError::new(500, e.to_string(), "internal_error"));
                    }
                };
                let mut all_images = split.prefix_images;
                all_images.extend(split.suffix_images);
                (
                    None,
                    branch_id,
                    0usize,
                    split.effort,
                    split.truncated_tool_outputs,
                    PrefillPlan::Single {
                        token_ids: commit_toks.clone(),
                        images: all_images,
                    },
                    commit_toks,
                )
            }
        };

        for ev in &truncated_tool_outputs {
            log::info!(
                "Capped tool output on {resp_id}: {} -> {} tokens (limit={})",
                ev.original_tokens,
                ev.truncated_tokens,
                ev.limit_tokens
            );
        }

        let prompt_new_tokens = match &prefill_plan {
            PrefillPlan::Single { token_ids, .. } => token_ids.len(),
            PrefillPlan::PrefixMiss {
                prefix_ids,
                suffix_ids,
                ..
            } => prefix_ids.len() + suffix_ids.len(),
        };

        if prompt_new_tokens == 0 {
            return Err(ApiError::new(
                400,
                "Encoded prompt is empty",
                "invalid_request_error",
            ));
        }

        if cached_tokens + prompt_new_tokens >= max_ctx {
            return Err(ApiError::new(
                400,
                format!(
                    "Context length exceeded ({cached_tokens} cached + {prompt_new_tokens} new >= max_ctx {max_ctx})"
                ),
                "context_length_exceeded",
            ));
        }

        let has_images = match &prefill_plan {
            PrefillPlan::Single { images, .. } => !images.is_empty(),
            PrefillPlan::PrefixMiss { suffix_images, .. } => !suffix_images.is_empty(),
        };
        if has_images
            && !force_vision
            && let Some(mgr) = &self.manager
        {
            let mc = mgr.check_vision_memory();
            if !mc.ok {
                log::warn!(
                    "Refusing Vision encoder load on {resp_id}: MemAvailable={} MiB < threshold={} MiB ({} + {} headroom)",
                    mc.mem_available_mib,
                    mc.threshold_mib,
                    mc.required_mib,
                    mc.headroom_mib
                );
                return Err(ApiError::insufficient_vision_memory(mc));
            }
        }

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
        emitter.emit("response.created", json!({ "response": base_resp }));
        emitter.emit("response.in_progress", json!({ "response": base_resp }));

        let mut live = LiveMetricsSnapshot {
            generating: true,
            phase: "prefill".to_string(),
            used_tokens: cached_tokens,
            max_ctx,
            cached_tokens,
            prefill_total: prompt_new_tokens,
            ..LiveMetricsSnapshot::default()
        };
        if let Some(mgr) = &self.manager {
            mgr.update_metrics(|m| *m = live.clone());
        }

        // 3. Run PREFILL on slot 0 (with live chunk progress telemetry)
        let pf = {
            let mgr_opt = self.manager.clone();
            match &prefill_plan {
                PrefillPlan::Single { token_ids, images } => {
                    let mut on_pp = |pp: crate::engine::PrefillProgress| {
                        live.phase = "prefill".to_string();
                        live.used_tokens = cached_tokens + pp.done;
                        live.prefill_done = pp.done;
                        live.prefill_total = pp.total;
                        live.prefill_tps = round1(pp.tps);
                        if let Some(mgr) = &mgr_opt {
                            mgr.update_metrics(|m| *m = live.clone());
                        }
                        emitter.emit_metrics(&live, None);
                    };
                    match self
                        .engine
                        .prefill(0, token_ids, images, Some(&mut on_pp), abort)
                    {
                        Ok(pf) => pf,
                        Err(exc) => {
                            self.store.invalidate_hot_slot();
                            return Err(engine_err_to_api(exc));
                        }
                    }
                }
                PrefillPlan::PrefixMiss {
                    prefix_hash,
                    prefix_ids,
                    suffix_ids,
                    suffix_images,
                } => {
                    let prefix_len = prefix_ids.len();
                    let pf_prefix = {
                        let mut on_pp = |pp: crate::engine::PrefillProgress| {
                            live.phase = "prefill".to_string();
                            live.used_tokens = pp.done;
                            live.prefill_done = pp.done;
                            live.prefill_total = prompt_new_tokens;
                            live.prefill_tps = round1(pp.tps);
                            if let Some(mgr) = &mgr_opt {
                                mgr.update_metrics(|m| *m = live.clone());
                            }
                            emitter.emit_metrics(&live, None);
                        };
                        match self
                            .engine
                            .prefill(0, prefix_ids, &[], Some(&mut on_pp), abort)
                        {
                            Ok(pf) => pf,
                            Err(exc) => {
                                self.store.invalidate_hot_slot();
                                return Err(engine_err_to_api(exc));
                            }
                        }
                    };

                    if let Err(e) =
                        self.store
                            .save_prefix_checkpoint(prefix_hash, pf_prefix.pos, false)
                    {
                        log::warn!("Failed to save system prefix checkpoint {prefix_hash}: {e}");
                    }

                    if abort.is_some_and(|a| a.load(std::sync::atomic::Ordering::Relaxed)) {
                        self.store.invalidate_hot_slot();
                        return Err(ApiError::new(500, "Prefill cancelled", "cancelled"));
                    }

                    let pf_suffix = {
                        let mut on_pp = |pp: crate::engine::PrefillProgress| {
                            live.phase = "prefill".to_string();
                            live.used_tokens = prefix_len + pp.done;
                            live.prefill_done = prefix_len + pp.done;
                            live.prefill_total = prompt_new_tokens;
                            live.prefill_tps = round1(pp.tps);
                            if let Some(mgr) = &mgr_opt {
                                mgr.update_metrics(|m| *m = live.clone());
                            }
                            emitter.emit_metrics(&live, None);
                        };
                        match self.engine.prefill(
                            0,
                            suffix_ids,
                            suffix_images,
                            Some(&mut on_pp),
                            abort,
                        ) {
                            Ok(pf) => pf,
                            Err(exc) => {
                                self.store.invalidate_hot_slot();
                                return Err(engine_err_to_api(exc));
                            }
                        }
                    };

                    let total_ms = pf_prefix.ms + pf_suffix.ms;
                    let combined_tps =
                        (prompt_new_tokens as f64) / (total_ms / 1000.0).max(1e-9);
                    crate::engine::PrefillResult {
                        pos: pf_suffix.pos,
                        ms: total_ms,
                        tps: combined_tps,
                    }
                }
            }
        };

        live.used_tokens = pf.pos;
        live.prefill_done = prompt_new_tokens;
        live.prefill_total = prompt_new_tokens;
        live.prefill_tps = round1(pf.tps);
        live.phase = "prefill_done".to_string();
        emitter.emit_metrics(&live, Some(round2(pf.ms)));
        live.phase = "decode".to_string();
        if let Some(mgr) = &self.manager {
            mgr.update_metrics(|m| *m = live.clone());
        }

        // 4. Streaming DECODE + OpenAI Responses SSE state machine + smooth live TPS telemetry
        let decode_opts = resolve_decode_options(
            &self.cfg,
            &effective_effort,
            sampling_req,
            self.tok.think_token_ids(),
            &prompt_tokens_for_commit,
        );
        let mut parser =
            Qwen4StreamParser::new(self.tok.clone(), effective_effort != "off", tools);
        let mut state = SseTurnState::new();
        let decode_t0 = Instant::now();
        let mut token_times: VecDeque<Instant> = VecDeque::with_capacity(64);
        let mut last_metrics_emit = Instant::now() - Duration::from_secs(1);
        let mut emitted_count: usize = 0;

        let dec = {
            let mgr_opt = self.manager.clone();
            let mut on_tok = |tid: u32| {
                let evs = parser.push_token(tid);
                state.handle_events(evs, &mut emitter);

                emitted_count += 1;
                let now = Instant::now();
                token_times.push_back(now);
                while token_times.len() > 2
                    && now.duration_since(*token_times.front().unwrap()) > Duration::from_secs(1)
                {
                    token_times.pop_front();
                }

                if emitted_count <= 2
                    || now.duration_since(last_metrics_emit) >= Duration::from_millis(80)
                {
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
                    live.phase = "decode".to_string();
                    live.used_tokens = pf.pos + emitted_count;
                    live.output_tokens = emitted_count;
                    live.decode_tps = round2(avg_tps);
                    live.live_tps = round2(live_tps);
                    if let Some(mgr) = &mgr_opt {
                        mgr.update_metrics(|m| *m = live.clone());
                    }
                    emitter.emit_metrics(&live, None);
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

        let tail_evs = if dec.finish_reason == "stop" {
            parser.finish()
        } else {
            parser.finish_incomplete()
        };
        state.handle_events(tail_evs, &mut emitter);
        state.close_reasoning(&mut emitter);
        state.close_message(&mut emitter);

        let final_pos = pf.pos + dec.tokens.len();
        let ended_with_im_end = dec
            .tokens
            .last()
            .is_some_and(|&t| t == self.tok.id_im_end() || t == self.tok.id_endoftext());

        let (resp_status, incomplete_details) = match dec.finish_reason.as_str() {
            "stop" => ("completed", Value::Null),
            "length" => ("incomplete", json!({ "reason": "max_output_tokens" })),
            "cancel" => ("incomplete", json!({ "reason": "cancelled" })),
            "oom" => ("incomplete", json!({ "reason": "oom_kv_pages" })),
            other => ("failed", json!({ "reason": other })),
        };

        let total_input_tokens = cached_tokens + prompt_new_tokens;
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
            live.used_tokens = final_pos;
            live.output_tokens = output_tokens;
            live.decode_tps = round2(dec.tps);
            mgr.update_metrics(|m| *m = live.clone());
        }

        // 5. Commit DAG node & apply checkpoint policy
        // Never commit cancelled/oom/nonfinite responses (avoids flushing aborted GDN/KV to SSD
        // and polluting hot slot 0 with uncommitted tokens).
        if store_flag && !matches!(dec.finish_reason.as_str(), "oom" | "nonfinite" | "cancel") {
            let mut turn_delta_tokens =
                Vec::with_capacity(prompt_tokens_for_commit.len() + dec.tokens.len());
            turn_delta_tokens.extend_from_slice(&prompt_tokens_for_commit);
            turn_delta_tokens.extend_from_slice(&dec.tokens);
            let commit_res = self.store.commit_response(CommitParams {
                response_id: resp_id,
                parent_id: parent.as_ref().map(|p| p.response_id.as_str()),
                branch_id: &branch_id,
                pos: final_pos,
                ended_with_im_end,
                delta_tokens: &turn_delta_tokens,
                effort: &effective_effort,
                has_tool_calls: !state.tool_calls_seen.is_empty(),
                response_json: &final_resp,
            });
            if let Err(e) = commit_res {
                log::error!("StateStore commit_response failed: {e}");
            }
        } else {
            self.store.invalidate_hot_slot();
        }

        let terminal_event = if resp_status == "completed" {
            "response.completed"
        } else {
            "response.incomplete"
        };
        emitter.emit(terminal_event, json!({ "response": final_resp }));
        Ok(final_resp)
    }
}

fn engine_err_to_api(exc: EngineError) -> ApiError {
    let status = if exc.code == "oom_kv_pages" { 507 } else { 500 };
    ApiError::new(status, exc.message, exc.code)
}

struct SseEmitter<'a> {
    cb: Option<EmitSseFn<'a>>,
    seq: u64,
}

impl<'a> SseEmitter<'a> {
    fn new(cb: Option<EmitSseFn<'a>>) -> Self {
        Self { cb, seq: 0 }
    }

    fn emit(&mut self, ev_type: &str, mut payload: Value) {
        let Some(cb) = self.cb.as_deref_mut() else {
            return;
        };
        if let Some(map) = payload.as_object_mut() {
            map.insert("type".to_string(), Value::String(ev_type.to_string()));
            map.insert("sequence_number".to_string(), json!(self.seq));
        }
        self.seq += 1;
        cb(ev_type, payload);
    }

    fn emit_metrics(&mut self, snap: &LiveMetricsSnapshot, prefill_ms: Option<f64>) {
        if self.cb.is_none() {
            return;
        }
        let mut payload = serde_json::to_value(snap).unwrap_or_else(|_| json!({}));
        if let (Some(ms), Some(map)) = (prefill_ms, payload.as_object_mut()) {
            map.insert("prefill_ms".to_string(), json!(ms));
        }
        self.emit("chardx.metrics", payload);
    }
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

    fn open_reasoning(&mut self, emitter: &mut SseEmitter<'_>) {
        if self.rs_open {
            return;
        }
        self.rs_open = true;
        self.rs_id = new_id("rs");
        self.rs_idx = self.output_index;
        self.output_index += 1;
        self.rs_buf.clear();
        emitter.emit(
            "response.output_item.added",
            json!({
                "output_index": self.rs_idx,
                "item": { "id": self.rs_id, "type": "reasoning", "status": "in_progress", "summary": [] }
            }),
        );
        emitter.emit(
            "response.reasoning_summary_part.added",
            json!({
                "item_id": self.rs_id,
                "output_index": self.rs_idx,
                "summary_index": 0,
                "part": { "type": "summary_text", "text": "" }
            }),
        );
    }

    fn close_reasoning(&mut self, emitter: &mut SseEmitter<'_>) {
        if !self.rs_open {
            return;
        }
        self.rs_open = false;
        let full_rs = std::mem::take(&mut self.rs_buf);
        let part = json!({ "type": "summary_text", "text": full_rs });
        let item = json!({ "id": self.rs_id, "type": "reasoning", "status": "completed", "summary": [part] });
        emitter.emit(
            "response.reasoning_summary_text.done",
            json!({ "item_id": self.rs_id, "output_index": self.rs_idx, "summary_index": 0, "text": full_rs }),
        );
        emitter.emit(
            "response.reasoning_summary_part.done",
            json!({ "item_id": self.rs_id, "output_index": self.rs_idx, "summary_index": 0, "part": part }),
        );
        emitter.emit(
            "response.output_item.done",
            json!({ "output_index": self.rs_idx, "item": item }),
        );
        self.output_items.push(item);
    }

    fn open_message(&mut self, emitter: &mut SseEmitter<'_>) {
        if self.msg_open {
            return;
        }
        self.close_reasoning(emitter);
        self.msg_open = true;
        self.msg_id = new_id("msg");
        self.msg_idx = self.output_index;
        self.output_index += 1;
        self.msg_buf.clear();
        emitter.emit(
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
        emitter.emit(
            "response.content_part.added",
            json!({
                "item_id": self.msg_id,
                "output_index": self.msg_idx,
                "content_index": 0,
                "part": { "type": "output_text", "text": "", "annotations": [] }
            }),
        );
    }

    fn close_message(&mut self, emitter: &mut SseEmitter<'_>) {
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
        emitter.emit(
            "response.output_text.done",
            json!({ "item_id": self.msg_id, "output_index": self.msg_idx, "content_index": 0, "text": full_txt }),
        );
        emitter.emit(
            "response.content_part.done",
            json!({ "item_id": self.msg_id, "output_index": self.msg_idx, "content_index": 0, "part": part }),
        );
        emitter.emit(
            "response.output_item.done",
            json!({ "output_index": self.msg_idx, "item": item }),
        );
        self.output_items.push(item);
    }

    fn emit_tool_call(&mut self, tc: ParsedToolCall, emitter: &mut SseEmitter<'_>) {
        self.close_reasoning(emitter);
        self.close_message(emitter);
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
        emitter.emit(
            "response.output_item.added",
            json!({ "output_index": idx, "item": in_prog }),
        );
        emitter.emit(
            "response.function_call_arguments.delta",
            json!({ "item_id": fc_id, "output_index": idx, "delta": tc.arguments_json }),
        );
        emitter.emit(
            "response.function_call_arguments.done",
            json!({ "item_id": fc_id, "output_index": idx, "name": tc.name, "arguments": tc.arguments_json }),
        );
        emitter.emit(
            "response.output_item.done",
            json!({ "output_index": idx, "item": done_item }),
        );
        self.output_items.push(done_item);
        self.tool_calls_seen.push(tc);
    }

    fn handle_events(&mut self, evs: Vec<StreamEvent>, emitter: &mut SseEmitter<'_>) {
        for ev in evs {
            match ev {
                StreamEvent::ReasoningDelta(txt) => {
                    self.open_reasoning(emitter);
                    self.rs_buf.push_str(&txt);
                    emitter.emit(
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
                    self.open_message(emitter);
                    self.msg_buf.push_str(&txt);
                    emitter.emit(
                        "response.output_text.delta",
                        json!({
                            "item_id": self.msg_id,
                            "output_index": self.msg_idx,
                            "content_index": 0,
                            "delta": txt
                        }),
                    );
                }
                StreamEvent::ToolCall(tc) => self.emit_tool_call(tc, emitter),
            }
        }
    }
}
