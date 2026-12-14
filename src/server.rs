use std::collections::HashMap;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use futures_util::Stream;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::responses_api::{ApiError, ResponsesService};

pub fn build_router(service: Arc<ResponsesService>) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/engine/status", get(handle_engine_status))
        .route("/v1/engine/progress", get(handle_engine_progress))
        .route("/v1/engine/leases", post(handle_acquire_lease))
        .route("/v1/engine/leases/{client_id}", delete(handle_release_lease))
        .route("/v1/engine/unload", post(handle_unload_engine))
        .route("/v1/responses", post(handle_create_response))
        .route(
            "/v1/responses/{response_id}",
            get(handle_get_response)
                .head(handle_head_response)
                .delete(handle_delete_response),
        )
        .fallback(handle_not_found)
        .with_state(service)
}

fn json_response(status: u16, body: Value) -> Response {
    let sc = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (sc, axum::Json(body)).into_response()
}

fn parse_json_body(bytes: &Bytes) -> Result<Value, ApiError> {
    if bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(json!({}));
    }
    let val: Value = serde_json::from_slice(bytes).map_err(|e| {
        ApiError::new(400, format!("Malformed JSON body: {e}"), "invalid_request_error")
    })?;
    if !val.is_object() {
        return Err(ApiError::new(
            400,
            "JSON body must be an object",
            "invalid_request_error",
        ));
    }
    Ok(val)
}

async fn handle_health(State(svc): State<Arc<ResponsesService>>) -> Response {
    let payload = tokio::task::spawn_blocking(move || svc.health_payload())
        .await
        .unwrap_or_else(|e| json!({ "status": "error", "message": e.to_string() }));
    json_response(200, payload)
}

async fn handle_models(State(svc): State<Arc<ResponsesService>>) -> Response {
    json_response(200, svc.models_payload())
}

async fn handle_engine_status(State(svc): State<Arc<ResponsesService>>) -> Response {
    let payload = tokio::task::spawn_blocking(move || {
        serde_json::to_value(svc.engine_status()).unwrap_or(Value::Null)
    })
    .await
    .unwrap_or(Value::Null);
    json_response(200, payload)
}

async fn handle_engine_progress(
    State(svc): State<Arc<ResponsesService>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let (tx, rx) = mpsc::channel::<Event>(32);

    tokio::spawn(async move {
        let Some(mgr) = svc.manager().cloned() else {
            let snap = svc.engine_status();
            let data = serde_json::to_string(&snap.load_progress).unwrap_or_else(|_| "{}".into());
            let _ = tx
                .send(Event::default().event("engine.progress").data(data))
                .await;
            return;
        };

        let mut watch_rx = mgr.subscribe_progress();
        let send_snap = |mgr: &crate::manager::EngineManager| -> Event {
            let prog = mgr.current_progress();
            let payload = json!({
                "loaded": mgr.is_loaded(),
                "progress": prog,
            });
            Event::default()
                .event("engine.progress")
                .data(payload.to_string())
        };

        if tx.send(send_snap(&mgr)).await.is_err() {
            return;
        }

        let mut ticker = tokio::time::interval(Duration::from_millis(250));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                res = watch_rx.changed() => {
                    if res.is_err() {
                        break;
                    }
                    if tx.send(send_snap(&mgr)).await.is_err() {
                        break;
                    }
                }
                _ = ticker.tick() => {
                    let cur = mgr.current_progress();
                    if cur.state == "loading" && tx.send(send_snap(&mgr)).await.is_err() {
                        break;
                    }
                }
                _ = tx.closed() => {
                    break;
                }
            }
        }
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx).map_ok();
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

trait MapOkExt: Stream + Sized {
    fn map_ok(self) -> MapOkStream<Self> {
        MapOkStream(self)
    }
}

impl<S: Stream> MapOkExt for S {}

struct MapOkStream<S>(S);

impl<S: Stream + Unpin> Stream for MapOkStream<S> {
    type Item = Result<S::Item, Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.0).poll_next(cx) {
            Poll::Ready(Some(v)) => Poll::Ready(Some(Ok(v))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

async fn handle_acquire_lease(
    State(svc): State<Arc<ResponsesService>>,
    body_bytes: Bytes,
) -> Response {
    let body = match parse_json_body(&body_bytes) {
        Ok(b) => b,
        Err(e) => return json_response(e.status, e.to_body()),
    };
    let res = tokio::task::spawn_blocking(move || svc.acquire_lease(&body)).await;
    match res {
        Ok(Ok(status)) => json_response(200, serde_json::to_value(status).unwrap_or(Value::Null)),
        Ok(Err(err)) => json_response(err.status, err.to_body()),
        Err(e) => json_response(
            500,
            ApiError::new(500, e.to_string(), "internal_error").to_body(),
        ),
    }
}

async fn handle_release_lease(
    State(svc): State<Arc<ResponsesService>>,
    AxumPath(client_id): AxumPath<String>,
    Query(qs): Query<HashMap<String, String>>,
) -> Response {
    let immediate = qs
        .get("immediate")
        .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let res = tokio::task::spawn_blocking(move || svc.release_lease(&client_id, immediate)).await;
    match res {
        Ok(status) => json_response(200, serde_json::to_value(status).unwrap_or(Value::Null)),
        Err(e) => json_response(
            500,
            ApiError::new(500, e.to_string(), "internal_error").to_body(),
        ),
    }
}

async fn handle_unload_engine(State(svc): State<Arc<ResponsesService>>) -> Response {
    let res = tokio::task::spawn_blocking(move || svc.unload_engine()).await;
    match res {
        Ok(val) => json_response(200, val),
        Err(e) => json_response(
            500,
            ApiError::new(500, e.to_string(), "internal_error").to_body(),
        ),
    }
}

async fn handle_get_response(
    State(svc): State<Arc<ResponsesService>>,
    AxumPath(response_id): AxumPath<String>,
) -> Response {
    match svc.get_response_object(&response_id) {
        Some(obj) => json_response(200, obj),
        None => json_response(
            404,
            ApiError::new(
                404,
                format!("Response '{response_id}' not found"),
                "response_not_found",
            )
            .to_body(),
        ),
    }
}

async fn handle_head_response(
    State(svc): State<Arc<ResponsesService>>,
    AxumPath(response_id): AxumPath<String>,
) -> StatusCode {
    if svc.get_response_object(&response_id).is_some() {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }
}

async fn handle_delete_response(
    State(svc): State<Arc<ResponsesService>>,
    AxumPath(response_id): AxumPath<String>,
) -> Response {
    if svc.delete_response(&response_id) {
        json_response(
            200,
            json!({
                "id": response_id,
                "object": "response.deleted",
                "deleted": true,
            }),
        )
    } else {
        json_response(
            404,
            ApiError::new(
                404,
                format!("Response '{response_id}' not found"),
                "response_not_found",
            )
            .to_body(),
        )
    }
}

enum SseMsg {
    Event(String, Value),
    PreStreamError(ApiError),
}

struct AbortOnDropStream {
    first: Option<Event>,
    rx: mpsc::Receiver<SseMsg>,
    abort: Arc<AtomicBool>,
    finished: bool,
}

impl Stream for AbortOnDropStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(ev) = self.first.take() {
            return Poll::Ready(Some(Ok(ev)));
        }
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(SseMsg::Event(name, val))) => {
                Poll::Ready(Some(Ok(Event::default().event(name).data(val.to_string()))))
            }
            Poll::Ready(Some(SseMsg::PreStreamError(err))) => Poll::Ready(Some(Ok(
                Event::default()
                    .event("error")
                    .data(err.to_body().to_string()),
            ))),
            Poll::Ready(None) => {
                self.finished = true;
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for AbortOnDropStream {
    fn drop(&mut self) {
        if !self.finished {
            self.abort.store(true, Ordering::Relaxed);
        }
    }
}

async fn handle_create_response(
    State(svc): State<Arc<ResponsesService>>,
    body_bytes: Bytes,
) -> Response {
    let body = match parse_json_body(&body_bytes) {
        Ok(b) => b,
        Err(e) => return json_response(e.status, e.to_body()),
    };

    let stream_flag = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if !stream_flag {
        let res = tokio::task::spawn_blocking(move || svc.create_response(&body, None, None)).await;
        return match res {
            Ok(Ok(val)) => json_response(200, val),
            Ok(Err(err)) => json_response(err.status, err.to_body()),
            Err(e) => json_response(
                500,
                ApiError::new(500, e.to_string(), "internal_error").to_body(),
            ),
        };
    }

    // Streaming SSE path: wait for the first event before committing 200 text/event-stream headers
    // so pre-flight errors (400, 404 previous_response_not_found, 507 insufficient_memory)
    // return proper HTTP JSON error responses.
    let (tx, mut rx) = mpsc::channel::<SseMsg>(128);
    let abort = Arc::new(AtomicBool::new(false));
    let abort_worker = Arc::clone(&abort);

    tokio::task::spawn_blocking(move || {
        let mut emitted_any = false;
        let tx_emit = tx.clone();
        let abort_emit = Arc::clone(&abort_worker);
        let mut emit_fn = |ev_type: &str, payload: Value| {
            emitted_any = true;
            if abort_emit.load(Ordering::Relaxed) {
                return;
            }
            if tx_emit
                .blocking_send(SseMsg::Event(ev_type.to_string(), payload))
                .is_err()
            {
                abort_emit.store(true, Ordering::Relaxed);
            }
        };

        let res = svc.create_response(&body, Some(&mut emit_fn), Some(&abort_worker));
        if let Err(err) = res {
            if !emitted_any {
                let _ = tx.blocking_send(SseMsg::PreStreamError(err));
            } else {
                let _ = tx.blocking_send(SseMsg::Event("error".to_string(), err.to_body()));
            }
        }
    });

    match rx.recv().await {
        Some(SseMsg::PreStreamError(err)) => json_response(err.status, err.to_body()),
        Some(SseMsg::Event(name, val)) => {
            let first = Event::default().event(name).data(val.to_string());
            let stream = AbortOnDropStream {
                first: Some(first),
                rx,
                abort,
                finished: false,
            };
            Sse::new(stream).into_response()
        }
        None => json_response(
            500,
            ApiError::new(500, "Response stream ended unexpectedly", "internal_error").to_body(),
        ),
    }
}

async fn handle_not_found(uri: Uri) -> Response {
    let path = uri.path();
    json_response(
        404,
        ApiError::new(
            404,
            format!(
                "Unsupported endpoint '{path}'. Only stateful POST /v1/responses and /v1/engine/* are enabled."
            ),
            "not_found",
        )
        .to_body(),
    )
}
