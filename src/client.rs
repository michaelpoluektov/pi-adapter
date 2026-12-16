use std::io::Read;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::http_lite::{
    CancelToken, ParsedUrl, SseLineDecoder, send_request, send_request_streaming,
};
use crate::manager::{EngineStatusPayload, LiveMetricsSnapshot, LoadProgressSnapshot, MemoryCheck};
use crate::util::percent_encode_segment;

pub type ClientMetrics = LiveMetricsSnapshot;

#[derive(Debug, Clone)]
pub enum LeaseError {
    InsufficientMemory {
        check: MemoryCheck,
        message: String,
        for_vision: bool,
    },
    Http {
        status: u16,
        message: String,
    },
    Network(String),
}

impl std::fmt::Display for LeaseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LeaseError::InsufficientMemory { message, .. } => f.write_str(message),
            LeaseError::Http { status, message } => write!(f, "HTTP {status}: {message}"),
            LeaseError::Network(s) => f.write_str(s),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientToolCall {
    pub fc_id: String,
    pub call_id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub enum ResponseStreamEvent {
    Created(String),
    ReasoningDelta(String),
    TextDelta(String),
    ToolCallDone(ClientToolCall),
    Metrics(ClientMetrics),
    Completed(Value),
    Incomplete(Value),
    InsufficientVisionMemory(MemoryCheck),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct ProgressUpdateEvent {
    pub loaded: bool,
    pub progress: LoadProgressSnapshot,
}

pub struct ProgressSubHandle {
    cancel: CancelToken,
    handle: Option<thread::JoinHandle<()>>,
}

impl ProgressSubHandle {
    pub fn stop(mut self) {
        self.cancel.cancel();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ProgressSubHandle {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[derive(Clone)]
pub struct DaemonClient {
    base_url: String,
    connect_addr: String,
    host_header: String,
    base_path: String,
}

impl DaemonClient {
    pub fn new(base_url: &str) -> Result<Self, String> {
        let parsed = ParsedUrl::parse(base_url)?;
        Ok(Self {
            base_url: parsed.base_url,
            connect_addr: parsed.connect_addr,
            host_header: parsed.host_header,
            base_path: parsed.base_path,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn full_path(&self, path_suffix: &str) -> String {
        format!("{}{path_suffix}", self.base_path)
    }

    fn request_json(
        &self,
        method: &str,
        path_suffix: &str,
        json_body: Option<&Value>,
        timeout: Duration,
    ) -> Result<(u16, Value), String> {
        let encoded = match json_body {
            Some(val) => {
                Some(serde_json::to_vec(val).map_err(|e| format!("JSON encode error: {e}"))?)
            }
            None => None,
        };
        let body_arg = encoded.as_deref().map(|b| ("application/json", b));
        let resp = send_request(
            &self.connect_addr,
            &self.host_header,
            method,
            &self.full_path(path_suffix),
            body_arg,
            timeout,
        )?;
        let val = serde_json::from_slice::<Value>(&resp.body).unwrap_or(Value::Null);
        Ok((resp.status, val))
    }

    fn request_ok_status(&self, method: &str, path_suffix: &str, timeout: Duration) -> bool {
        send_request(
            &self.connect_addr,
            &self.host_header,
            method,
            &self.full_path(path_suffix),
            None,
            timeout,
        )
        .is_ok_and(|r| (200..300).contains(&r.status))
    }

    pub fn acquire_lease(
        &self,
        client_id: &str,
        ttl_s: u64,
        load: bool,
        force: bool,
        timeout: Duration,
    ) -> Result<EngineStatusPayload, LeaseError> {
        let payload = json!({
            "client_id": client_id,
            "ttl_s": ttl_s,
            "load": load,
            "force": force,
        });
        let (status, body_val) = self
            .request_json("POST", "/engine/leases", Some(&payload), timeout)
            .map_err(|e| {
                LeaseError::Network(format!("chardx daemon unreachable at {}: {e}", self.base_url))
            })?;

        if (200..300).contains(&status) {
            serde_json::from_value::<EngineStatusPayload>(body_val).map_err(|e| LeaseError::Http {
                status,
                message: format!("Malformed lease status response: {e}"),
            })
        } else {
            Err(parse_lease_error(status, &body_val))
        }
    }

    pub fn release_lease(&self, client_id: &str) -> bool {
        let enc = percent_encode_segment(client_id);
        self.request_ok_status(
            "DELETE",
            &format!("/engine/leases/{enc}"),
            Duration::from_secs(2),
        )
    }

    pub fn unload_engine(&self) -> Result<bool, String> {
        let (status, body) = self
            .request_json(
                "POST",
                "/engine/unload",
                Some(&json!({})),
                Duration::from_secs(15),
            )
            .map_err(|e| format!("Failed to unload Qwen4 (network error: {e})"))?;
        if !(200..300).contains(&status) {
            return Err(format!("Failed to unload Qwen4 (HTTP {status})."));
        }
        Ok(body
            .get("unloaded")
            .and_then(|v| v.as_bool())
            .unwrap_or(false))
    }

    /// 250ms HEAD probe matching `qwen4-stateful.ts:isResponseResumable`.
    pub fn head_response_resumable(&self, response_id: &str) -> bool {
        let enc = percent_encode_segment(response_id);
        self.request_ok_status(
            "HEAD",
            &format!("/responses/{enc}"),
            Duration::from_millis(250),
        )
    }

    /// Delete a stored response (`DELETE /v1/responses/{id}`) to release ephemeral state.
    pub fn delete_response(&self, response_id: &str) -> bool {
        let enc = percent_encode_segment(response_id);
        self.request_ok_status(
            "DELETE",
            &format!("/responses/{enc}"),
            Duration::from_secs(2),
        )
    }

    /// Pre-warm slot 0 with the deterministic system-prompt + tools prefix (`POST /v1/responses/warmup`).
    pub fn warmup_prefix(&self, payload: &Value) -> Result<Value, String> {
        let (status, body) = self
            .request_json(
                "POST",
                "/responses/warmup",
                Some(payload),
                Duration::from_secs(60),
            )
            .map_err(|e| format!("Warmup request failed: {e}"))?;
        if !(200..300).contains(&status) {
            return Err(format!("Warmup failed (HTTP {status}): {body}"));
        }
        Ok(body)
    }

    /// Background subscriber for `GET /v1/engine/progress` SSE stream.
    pub fn spawn_progress_subscriber(
        &self,
        tx: mpsc::Sender<ProgressUpdateEvent>,
    ) -> ProgressSubHandle {
        self.spawn_progress_subscriber_fn(move |ev| tx.send(ev).is_ok())
    }

    /// Background subscriber invoking `on_event` directly for each `engine.progress` event.
    pub fn spawn_progress_subscriber_fn<F>(&self, mut on_event: F) -> ProgressSubHandle
    where
        F: FnMut(ProgressUpdateEvent) -> bool + Send + 'static,
    {
        let client = self.clone();
        let cancel = CancelToken::new();
        let cancel_bg = cancel.clone();
        let handle = thread::Builder::new()
            .name("chardx-progress-sub".to_string())
            .spawn(move || {
                let path = client.full_path("/engine/progress");
                let mut buf = [0u8; 4096];
                loop {
                    if cancel_bg.is_cancelled() {
                        return;
                    }
                    let Ok(mut resp) = send_request_streaming(
                        &client.connect_addr,
                        &client.host_header,
                        "GET",
                        &path,
                        None,
                        Duration::from_secs(2),
                        None,
                        Some(&cancel_bg),
                    ) else {
                        if cancel_bg.sleep_interruptible(Duration::from_millis(750)) {
                            return;
                        }
                        continue;
                    };
                    if !(200..300).contains(&resp.status) {
                        if cancel_bg.sleep_interruptible(Duration::from_millis(750)) {
                            return;
                        }
                        continue;
                    }

                    let mut sse = SseLineDecoder::new();
                    loop {
                        if cancel_bg.is_cancelled() {
                            return;
                        }
                        let n = match resp.body.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => n,
                            Err(_) => break,
                        };
                        let keep_going = sse.push(&buf[..n], |ev, data| {
                            if (ev.is_empty() || ev == "engine.progress")
                                && let Ok(v) = serde_json::from_str::<Value>(data)
                            {
                                let loaded =
                                    v.get("loaded").and_then(|x| x.as_bool()).unwrap_or(false);
                                let prog_val = v.get("progress").unwrap_or(&v);
                                if let Ok(progress) =
                                    serde_json::from_value::<LoadProgressSnapshot>(prog_val.clone())
                                {
                                    return on_event(ProgressUpdateEvent { loaded, progress });
                                }
                            }
                            !cancel_bg.is_cancelled()
                        });
                        if !keep_going {
                            return;
                        }
                    }

                    if cancel_bg.sleep_interruptible(Duration::from_millis(500)) {
                        return;
                    }
                }
            })
            .ok();

        ProgressSubHandle { cancel, handle }
    }

    /// Stream `POST /v1/responses` SSE frames via callback `on_event` (supports `<1ms` abort via `CancelToken`).
    pub fn stream_response_with<F>(
        &self,
        payload: &Value,
        cancel: &CancelToken,
        mut on_event: F,
    ) -> Result<(), LeaseError>
    where
        F: FnMut(ResponseStreamEvent) -> bool,
    {
        if cancel.is_cancelled() {
            return Ok(());
        }
        let body_bytes = serde_json::to_vec(payload)
            .map_err(|e| LeaseError::Network(format!("JSON encode error: {e}")))?;

        let mut resp = match send_request_streaming(
            &self.connect_addr,
            &self.host_header,
            "POST",
            &self.full_path("/responses"),
            Some(("application/json", &body_bytes)),
            Duration::from_secs(10),
            None,
            Some(cancel),
        ) {
            Ok(r) => r,
            Err(_) if cancel.is_cancelled() => return Ok(()),
            Err(e) => {
                return Err(LeaseError::Network(format!(
                    "POST {}/responses failed: {e}",
                    self.base_url
                )));
            }
        };

        if !(200..300).contains(&resp.status) {
            let bytes = resp.body.read_all_capped(1024 * 1024).unwrap_or_default();
            let body = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
            return Err(parse_lease_error(resp.status, &body));
        }

        let mut sse = SseLineDecoder::new();
        let mut buf = [0u8; 4096];
        loop {
            if cancel.is_cancelled() {
                return Ok(());
            }
            let n = match resp.body.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(_) if cancel.is_cancelled() => return Ok(()),
                Err(e) => return Err(LeaseError::Network(format!("SSE read error: {e}"))),
            };
            let keep_going = sse.push(&buf[..n], |ev, data| {
                if data.is_empty() || data == "[DONE]" {
                    return true;
                }
                if let Ok(val) = serde_json::from_str::<Value>(data) {
                    let ev_type = val.get("type").and_then(|v| v.as_str()).unwrap_or(ev);
                    if let Some(parsed) = decode_sse_event(ev_type, &val) {
                        return on_event(parsed);
                    }
                }
                true
            });
            if !keep_going {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Stream `POST /v1/responses` SSE frames into `tx`.
    pub fn stream_response(
        &self,
        payload: &Value,
        tx: mpsc::Sender<ResponseStreamEvent>,
        cancel: &CancelToken,
    ) -> Result<(), LeaseError> {
        self.stream_response_with(payload, cancel, move |ev| tx.send(ev).is_ok())
    }
}

fn parse_lease_error(status: u16, body: &Value) -> LeaseError {
    let err = body.get("error");
    let code = err
        .and_then(|e| e.get("code"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let msg = err
        .and_then(|e| e.get("message"))
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Failed to reach Qwen4 (HTTP {status})"));

    if status == 507
        && code == "insufficient_memory"
        && let Some(mem_val) = err.and_then(|e| e.get("memory").or_else(|| e.get("details")))
        && let Ok(check) = serde_json::from_value::<MemoryCheck>(mem_val.clone())
    {
        let for_vision = err
            .and_then(|e| e.get("scope"))
            .and_then(|v| v.as_str())
            == Some("vision");
        return LeaseError::InsufficientMemory {
            check,
            message: msg,
            for_vision,
        };
    }
    LeaseError::Http {
        status,
        message: msg,
    }
}

fn decode_sse_event(ev_type: &str, val: &Value) -> Option<ResponseStreamEvent> {
    match ev_type {
        "response.created" => {
            let id = val
                .get("response")
                .and_then(|r| r.get("id"))
                .and_then(|v| v.as_str())?
                .to_string();
            Some(ResponseStreamEvent::Created(id))
        }
        "response.reasoning_summary_text.delta" => {
            let delta = val.get("delta").and_then(|v| v.as_str())?.to_string();
            Some(ResponseStreamEvent::ReasoningDelta(delta))
        }
        "response.output_text.delta" => {
            let delta = val.get("delta").and_then(|v| v.as_str())?.to_string();
            Some(ResponseStreamEvent::TextDelta(delta))
        }
        "response.output_item.done" => {
            let item = val.get("item")?;
            if item.get("type").and_then(|v| v.as_str()) == Some("function_call") {
                return Some(ResponseStreamEvent::ToolCallDone(ClientToolCall {
                    fc_id: item.get("id").and_then(|v| v.as_str()).unwrap_or("").into(),
                    call_id: item
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .into(),
                    name: item
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .into(),
                    arguments: item
                        .get("arguments")
                        .and_then(|v| v.as_str())
                        .unwrap_or("{}")
                        .into(),
                }));
            }
            None
        }
        "chardx.metrics" => serde_json::from_value::<ClientMetrics>(val.clone())
            .ok()
            .map(ResponseStreamEvent::Metrics),
        "response.completed" => val
            .get("response")
            .cloned()
            .map(ResponseStreamEvent::Completed),
        "response.incomplete" => val
            .get("response")
            .cloned()
            .map(ResponseStreamEvent::Incomplete),
        "error" => {
            if let Some(err) = val.get("error")
                && err.get("code").and_then(|v| v.as_str()) == Some("insufficient_memory")
                && err.get("scope").and_then(|v| v.as_str()) == Some("vision")
                && let Some(mem_val) = err.get("memory").or_else(|| err.get("details"))
                && let Ok(check) = serde_json::from_value::<MemoryCheck>(mem_val.clone())
            {
                return Some(ResponseStreamEvent::InsufficientVisionMemory(check));
            }
            let msg = val
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| val.to_string());
            Some(ResponseStreamEvent::Error(msg))
        }
        _ => None,
    }
}
