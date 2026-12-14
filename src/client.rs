use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::manager::{EngineStatusPayload, LoadProgressSnapshot, MemoryCheck};

#[derive(Debug, Clone)]
pub enum LeaseError {
    InsufficientMemory {
        check: MemoryCheck,
        message: String,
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

#[derive(Debug, Clone)]
pub struct ClientToolCall {
    pub fc_id: String,
    pub call_id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default)]
pub struct ClientMetrics {
    pub phase: String,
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

#[derive(Debug, Clone)]
pub enum ResponseStreamEvent {
    Created(String),
    ReasoningDelta(String),
    TextDelta(String),
    ToolCallDone(ClientToolCall),
    Metrics(ClientMetrics),
    Completed(Value),
    Incomplete(Value),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct ProgressUpdateEvent {
    pub loaded: bool,
    pub progress: LoadProgressSnapshot,
}

#[derive(Clone)]
pub struct DaemonClient {
    base_url: String,
    http: reqwest::Client,
}

impl DaemonClient {
    pub fn new(base_url: &str) -> Result<Self, String> {
        let trimmed = base_url.trim().trim_end_matches('/').to_string();
        let http = reqwest::Client::builder()
            .user_agent(format!("chardx/{}", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| format!("Failed to construct HTTP client: {e}"))?;
        Ok(Self {
            base_url: trimmed,
            http,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub async fn engine_status(&self) -> Result<EngineStatusPayload, String> {
        let url = format!("{}/engine/status", self.base_url);
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(3))
            .send()
            .await
            .map_err(|e| format!("daemon unreachable at {}: {e}", self.base_url))?;
        if !resp.status().is_success() {
            return Err(format!("GET {url} returned HTTP {}", resp.status()));
        }
        resp.json::<EngineStatusPayload>()
            .await
            .map_err(|e| format!("Invalid status JSON: {e}"))
    }

    pub async fn acquire_lease(
        &self,
        client_id: &str,
        ttl_s: u64,
        load: bool,
        force: bool,
        timeout: Duration,
    ) -> Result<EngineStatusPayload, LeaseError> {
        let url = format!("{}/engine/leases", self.base_url);
        let resp = self
            .http
            .post(&url)
            .timeout(timeout)
            .json(&json!({
                "client_id": client_id,
                "ttl_s": ttl_s,
                "load": load,
                "force": force,
            }))
            .send()
            .await
            .map_err(|e| {
                LeaseError::Network(format!("chardx daemon unreachable at {}: {e}", self.base_url))
            })?;

        let status = resp.status();
        let body_val = resp.json::<Value>().await.unwrap_or(Value::Null);
        if status.is_success() {
            serde_json::from_value::<EngineStatusPayload>(body_val).map_err(|e| LeaseError::Http {
                status: status.as_u16(),
                message: format!("Malformed lease status response: {e}"),
            })
        } else {
            Err(parse_lease_error(status.as_u16(), &body_val))
        }
    }

    pub async fn release_lease(&self, client_id: &str) -> bool {
        let enc = utf8_percent_encode(client_id, NON_ALPHANUMERIC).to_string();
        let url = format!("{}/engine/leases/{enc}", self.base_url);
        match self
            .http
            .delete(&url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            Ok(r) => r.status().is_success(),
            Err(_) => false,
        }
    }

    pub async fn unload_engine(&self) -> Result<bool, String> {
        let url = format!("{}/engine/unload", self.base_url);
        let resp = self
            .http
            .post(&url)
            .timeout(Duration::from_secs(15))
            .json(&json!({}))
            .send()
            .await
            .map_err(|e| format!("Failed to unload Qwen4 (network error: {e})"))?;
        let status = resp.status();
        let body = resp.json::<Value>().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(format!("Failed to unload Qwen4 (HTTP {}).", status.as_u16()));
        }
        Ok(body
            .get("unloaded")
            .and_then(|v| v.as_bool())
            .unwrap_or(false))
    }

    /// 250ms HEAD probe matching `qwen4-stateful.ts:isResponseResumable`.
    pub async fn head_response_resumable(&self, response_id: &str) -> bool {
        let enc = utf8_percent_encode(response_id, NON_ALPHANUMERIC).to_string();
        let url = format!("{}/responses/{enc}", self.base_url);
        match self
            .http
            .head(&url)
            .timeout(Duration::from_millis(250))
            .send()
            .await
        {
            Ok(r) => r.status().is_success(),
            Err(_) => false,
        }
    }

    /// Background subscriber for `GET /v1/engine/progress` SSE stream.
    pub fn spawn_progress_subscriber(
        &self,
        tx: mpsc::UnboundedSender<ProgressUpdateEvent>,
    ) -> tokio::task::JoinHandle<()> {
        let client = self.clone();
        tokio::spawn(async move {
            let url = format!("{}/engine/progress", client.base_url);
            loop {
                if tx.is_closed() {
                    return;
                }
                let Ok(resp) = client.http.get(&url).send().await else {
                    tokio::time::sleep(Duration::from_millis(750)).await;
                    continue;
                };
                if !resp.status().is_success() {
                    tokio::time::sleep(Duration::from_millis(750)).await;
                    continue;
                }

                let mut stream = resp.bytes_stream();
                let mut byte_buf: Vec<u8> = Vec::new();
                let mut cur_event = String::new();
                while let Some(chunk) = stream.next().await {
                    if tx.is_closed() {
                        return;
                    }
                    let Ok(bytes) = chunk else {
                        break;
                    };
                    byte_buf.extend_from_slice(&bytes);
                    while let Some(nl) = byte_buf.iter().position(|&b| b == b'\n') {
                        let raw_line: Vec<u8> = byte_buf.drain(..=nl).collect();
                        let line = String::from_utf8_lossy(&raw_line)
                            .trim_end_matches(['\r', '\n'])
                            .to_string();
                        if line.is_empty() {
                            cur_event.clear();
                        } else if let Some(ev) = line.strip_prefix("event:") {
                            cur_event = ev.trim().to_string();
                        } else if let Some(data) = line.strip_prefix("data:")
                            && (cur_event.is_empty() || cur_event == "engine.progress")
                                && let Ok(v) = serde_json::from_str::<Value>(data.trim())
                            {
                                let loaded =
                                    v.get("loaded").and_then(|x| x.as_bool()).unwrap_or(false);
                                let prog_val = v.get("progress").unwrap_or(&v);
                                if let Ok(progress) =
                                    serde_json::from_value::<LoadProgressSnapshot>(prog_val.clone())
                                    && tx.send(ProgressUpdateEvent { loaded, progress }).is_err()
                                {
                                    return;
                                }
                            }
                    }
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        })
    }

    /// Stream `POST /v1/responses` SSE frames into `tx`.
    pub async fn stream_response(
        &self,
        payload: &Value,
        tx: mpsc::UnboundedSender<ResponseStreamEvent>,
        abort: Arc<AtomicBool>,
    ) -> Result<(), LeaseError> {
        let url = format!("{}/responses", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(payload)
            .send()
            .await
            .map_err(|e| LeaseError::Network(format!("POST {url} failed: {e}")))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.json::<Value>().await.unwrap_or(Value::Null);
            return Err(parse_lease_error(status.as_u16(), &body));
        }

        let mut stream = resp.bytes_stream();
        let mut byte_buf: Vec<u8> = Vec::new();
        let mut cur_event = String::new();

        while let Some(chunk) = stream.next().await {
            if abort.load(Ordering::Relaxed) {
                return Ok(());
            }
            let bytes = chunk.map_err(|e| LeaseError::Network(format!("SSE read error: {e}")))?;
            byte_buf.extend_from_slice(&bytes);

            while let Some(nl) = byte_buf.iter().position(|&b| b == b'\n') {
                let raw_line: Vec<u8> = byte_buf.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&raw_line)
                    .trim_end_matches(['\r', '\n'])
                    .to_string();
                if line.is_empty() {
                    cur_event.clear();
                    continue;
                }
                if let Some(ev) = line.strip_prefix("event:") {
                    cur_event = ev.trim().to_string();
                    continue;
                }
                if let Some(data) = line.strip_prefix("data:") {
                    let trimmed = data.trim();
                    if trimmed.is_empty() || trimmed == "[DONE]" {
                        continue;
                    }
                    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                        continue;
                    };
                    let ev_type = val
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or(cur_event.as_str());
                    if let Some(ev) = decode_sse_event(ev_type, &val)
                        && tx.send(ev).is_err()
                    {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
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

    if status == 507 && code == "insufficient_memory"
        && let Some(details) = err.and_then(|e| e.get("details"))
            && let Ok(check) = serde_json::from_value::<MemoryCheck>(details.clone()) {
                return LeaseError::InsufficientMemory {
                    check,
                    message: msg,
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
                    fc_id: item
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    call_id: item
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    name: item
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    arguments: item
                        .get("arguments")
                        .and_then(|v| v.as_str())
                        .unwrap_or("{}")
                        .to_string(),
                }));
            }
            None
        }
        "chardx.metrics" => Some(ResponseStreamEvent::Metrics(ClientMetrics {
            phase: val
                .get("phase")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            used_tokens: val
                .get("used_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            max_ctx: val.get("max_ctx").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            cached_tokens: val
                .get("cached_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            prefill_done: val
                .get("prefill_done")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            prefill_total: val
                .get("prefill_total")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            output_tokens: val
                .get("output_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            prefill_tps: val
                .get("prefill_tps")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0),
            decode_tps: val
                .get("decode_tps")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0),
            live_tps: val.get("live_tps").and_then(|v| v.as_f64()).unwrap_or(0.0),
        })),
        "response.completed" => val
            .get("response")
            .cloned()
            .map(ResponseStreamEvent::Completed),
        "response.incomplete" => val
            .get("response")
            .cloned()
            .map(ResponseStreamEvent::Incomplete),
        "error" => {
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
