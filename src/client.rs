use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use bytes::Bytes;
use http::{Method, Request, Uri, header};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

use crate::manager::{EngineStatusPayload, LiveMetricsSnapshot, LoadProgressSnapshot, MemoryCheck};
use crate::util::percent_encode_segment;

pub type ClientMetrics = LiveMetricsSnapshot;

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
    connect_addr: String,
    host_header: String,
    base_path: String,
}

impl DaemonClient {
    pub fn new(base_url: &str) -> Result<Self, String> {
        let trimmed = base_url.trim().trim_end_matches('/').to_string();
        let uri: Uri = trimmed
            .parse()
            .map_err(|e| format!("Invalid daemon URL '{trimmed}': {e}"))?;
        if uri.scheme_str() != Some("http") {
            return Err(format!(
                "Unsupported daemon URL scheme in '{trimmed}' (expected http://)"
            ));
        }
        let authority = uri
            .authority()
            .ok_or_else(|| format!("Daemon URL missing host: '{trimmed}'"))?;
        let port = authority.port_u16().unwrap_or(80);
        let connect_addr = format!("{}:{port}", authority.host());
        let host_header = authority.as_str().to_string();
        let base_path = uri.path().trim_end_matches('/').to_string();
        Ok(Self {
            base_url: trimmed,
            connect_addr,
            host_header,
            base_path,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn send_raw(
        &self,
        method: Method,
        path_suffix: &str,
        json_body: Option<&Value>,
    ) -> Result<hyper::Response<Incoming>, String> {
        let stream = TcpStream::connect(&self.connect_addr)
            .await
            .map_err(|e| format!("connect {}: {e}", self.connect_addr))?;
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .map_err(|e| format!("HTTP handshake failed: {e}"))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let full_path = format!("{}{path_suffix}", self.base_path);
        let mut builder = Request::builder()
            .method(method)
            .uri(&full_path)
            .header(header::HOST, &self.host_header)
            .header(
                header::USER_AGENT,
                format!("chardx/{}", env!("CARGO_PKG_VERSION")),
            )
            .header(header::CONNECTION, "close");

        let body_bytes = if let Some(val) = json_body {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Bytes::from(serde_json::to_vec(val).map_err(|e| format!("JSON encode error: {e}"))?)
        } else {
            Bytes::new()
        };

        let req = builder
            .body(Full::new(body_bytes))
            .map_err(|e| format!("Invalid HTTP request: {e}"))?;
        sender
            .send_request(req)
            .await
            .map_err(|e| format!("HTTP request failed: {e}"))
    }

    async fn request_json(
        &self,
        method: Method,
        path_suffix: &str,
        json_body: Option<&Value>,
        timeout: Duration,
    ) -> Result<(u16, Value), String> {
        let fut = async {
            let resp = self.send_raw(method, path_suffix, json_body).await?;
            let status = resp.status().as_u16();
            let bytes = resp
                .into_body()
                .collect()
                .await
                .map_err(|e| format!("HTTP read error: {e}"))?
                .to_bytes();
            let val = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
            Ok((status, val))
        };
        tokio::time::timeout(timeout, fut)
            .await
            .map_err(|_| format!("request timed out after {}ms", timeout.as_millis()))?
    }

    async fn request_ok_status(&self, method: Method, path_suffix: &str, timeout: Duration) -> bool {
        tokio::time::timeout(timeout, self.send_raw(method, path_suffix, None))
            .await
            .ok()
            .and_then(Result::ok)
            .is_some_and(|r| r.status().is_success())
    }

    pub async fn acquire_lease(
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
            .request_json(Method::POST, "/engine/leases", Some(&payload), timeout)
            .await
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

    pub async fn release_lease(&self, client_id: &str) -> bool {
        let enc = percent_encode_segment(client_id);
        self.request_ok_status(
            Method::DELETE,
            &format!("/engine/leases/{enc}"),
            Duration::from_secs(2),
        )
        .await
    }

    pub async fn unload_engine(&self) -> Result<bool, String> {
        let (status, body) = self
            .request_json(
                Method::POST,
                "/engine/unload",
                Some(&json!({})),
                Duration::from_secs(15),
            )
            .await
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
    pub async fn head_response_resumable(&self, response_id: &str) -> bool {
        let enc = percent_encode_segment(response_id);
        self.request_ok_status(
            Method::HEAD,
            &format!("/responses/{enc}"),
            Duration::from_millis(250),
        )
        .await
    }

    /// Delete a stored response (`DELETE /v1/responses/{id}`) to release ephemeral state.
    pub async fn delete_response(&self, response_id: &str) -> bool {
        let enc = percent_encode_segment(response_id);
        self.request_ok_status(
            Method::DELETE,
            &format!("/responses/{enc}"),
            Duration::from_secs(2),
        )
        .await
    }

    /// Pre-warm slot 0 with the deterministic system-prompt + tools prefix (`POST /v1/responses/warmup`).
    pub async fn warmup_prefix(&self, payload: &Value) -> Result<Value, String> {
        let (status, body) = self
            .request_json(
                Method::POST,
                "/responses/warmup",
                Some(payload),
                Duration::from_secs(60),
            )
            .await
            .map_err(|e| format!("Warmup request failed: {e}"))?;
        if !(200..300).contains(&status) {
            return Err(format!("Warmup failed (HTTP {status}): {body}"));
        }
        Ok(body)
    }

    /// Background subscriber for `GET /v1/engine/progress` SSE stream.
    pub fn spawn_progress_subscriber(
        &self,
        tx: mpsc::UnboundedSender<ProgressUpdateEvent>,
    ) -> tokio::task::JoinHandle<()> {
        let client = self.clone();
        tokio::spawn(async move {
            loop {
                if tx.is_closed() {
                    return;
                }
                let Ok(resp) = client.send_raw(Method::GET, "/engine/progress", None).await else {
                    tokio::time::sleep(Duration::from_millis(750)).await;
                    continue;
                };
                if !resp.status().is_success() {
                    tokio::time::sleep(Duration::from_millis(750)).await;
                    continue;
                }

                let mut body = resp.into_body();
                let mut sse = SseLineDecoder::new();
                while let Some(frame_res) = body.frame().await {
                    if tx.is_closed() {
                        return;
                    }
                    let Ok(frame) = frame_res else {
                        break;
                    };
                    let Some(bytes) = frame.data_ref() else {
                        continue;
                    };
                    let keep_going = sse.push(bytes, |ev, data| {
                        if (ev.is_empty() || ev == "engine.progress")
                            && let Ok(v) = serde_json::from_str::<Value>(data)
                        {
                            let loaded = v.get("loaded").and_then(|x| x.as_bool()).unwrap_or(false);
                            let prog_val = v.get("progress").unwrap_or(&v);
                            if let Ok(progress) =
                                serde_json::from_value::<LoadProgressSnapshot>(prog_val.clone())
                            {
                                return tx.send(ProgressUpdateEvent { loaded, progress }).is_ok();
                            }
                        }
                        !tx.is_closed()
                    });
                    if !keep_going {
                        return;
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
        let resp = self
            .send_raw(Method::POST, "/responses", Some(payload))
            .await
            .map_err(|e| LeaseError::Network(format!("POST {}/responses failed: {e}", self.base_url)))?;

        let status = resp.status();
        if !status.is_success() {
            let bytes = resp
                .into_body()
                .collect()
                .await
                .map(|c| c.to_bytes())
                .unwrap_or_default();
            let body = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
            return Err(parse_lease_error(status.as_u16(), &body));
        }

        let mut body = resp.into_body();
        let mut sse = SseLineDecoder::new();

        loop {
            if abort.load(Ordering::Relaxed) {
                return Ok(());
            }
            let frame = match tokio::time::timeout(Duration::from_millis(100), body.frame()).await {
                Ok(Some(res)) => {
                    res.map_err(|e| LeaseError::Network(format!("SSE read error: {e}")))?
                }
                Ok(None) => break,
                Err(_) => continue,
            };
            let Some(bytes) = frame.data_ref() else {
                continue;
            };
            let keep_going = sse.push(bytes, |ev, data| {
                if data.is_empty() || data == "[DONE]" {
                    return true;
                }
                if let Ok(val) = serde_json::from_str::<Value>(data) {
                    let ev_type = val.get("type").and_then(|v| v.as_str()).unwrap_or(ev);
                    if let Some(parsed) = decode_sse_event(ev_type, &val) {
                        return tx.send(parsed).is_ok();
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
}

struct SseLineDecoder {
    buf: Vec<u8>,
    event: String,
}

impl SseLineDecoder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            event: String::new(),
        }
    }

    fn push(&mut self, bytes: &[u8], mut on_data: impl FnMut(&str, &str) -> bool) -> bool {
        self.buf.extend_from_slice(bytes);
        let mut start = 0usize;
        let mut keep_going = true;
        while let Some(rel_nl) = self.buf[start..].iter().position(|&b| b == b'\n') {
            let nl = start + rel_nl;
            let mut end = nl;
            if end > start && self.buf[end - 1] == b'\r' {
                end -= 1;
            }
            let slice = &self.buf[start..end];
            start = nl + 1;
            let line_cow = match std::str::from_utf8(slice) {
                Ok(s) => std::borrow::Cow::Borrowed(s),
                Err(_) => String::from_utf8_lossy(slice),
            };
            let line = line_cow.as_ref();
            if line.is_empty() {
                self.event.clear();
            } else if let Some(ev) = line.strip_prefix("event:") {
                self.event.clear();
                self.event.push_str(ev.trim());
            } else if let Some(data) = line.strip_prefix("data:")
                && !on_data(&self.event, data.trim())
            {
                keep_going = false;
                break;
            }
        }
        if start == self.buf.len() {
            self.buf.clear();
        } else if start > 0 {
            self.buf.drain(..start);
        }
        keep_going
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
        && let Some(details) = err.and_then(|e| e.get("details"))
        && let Ok(check) = serde_json::from_value::<MemoryCheck>(details.clone())
    {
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
