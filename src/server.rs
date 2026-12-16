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
        .route("/v1/responses/warmup", post(handle_warmup_prefix))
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

fn api_error_response(err: ApiError) -> Response {
    json_response(err.status, err.to_body())
}

fn internal_error_response(msg: impl Into<String>) -> Response {
    api_error_response(ApiError::new(500, msg, "internal_error"))
}

fn response_not_found(response_id: &str) -> Response {
    api_error_response(ApiError::new(
        404,
        format!("Response '{response_id}' not found"),
        "response_not_found",
    ))
}

async fn blocking_json<F>(f: F) -> Response
where
    F: FnOnce() -> Result<Value, ApiError> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(val)) => json_response(200, val),
        Ok(Err(err)) => api_error_response(err),
        Err(e) => internal_error_response(e.to_string()),
    }
}

fn parse_json_body(bytes: &Bytes) -> Result<Value, ApiError> {
    if bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(json!({}));
    }
    let val: Value = serde_json::from_slice(bytes).map_err(|e| {
        ApiError::new(
            400,
            format!("Malformed JSON body: {e}"),
            "invalid_request_error",
        )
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

struct ReceiverOkStream(mpsc::Receiver<Event>);

impl Stream for ReceiverOkStream {
    type Item = Result<Event, Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|opt| opt.map(Ok))
    }
}

fn progress_sse_event(loaded: bool, progress: &crate::manager::LoadProgressSnapshot) -> Event {
    let payload = json!({ "loaded": loaded, "progress": progress });
    Event::default()
        .event("engine.progress")
        .data(payload.to_string())
}

async fn handle_engine_progress(
    State(svc): State<Arc<ResponsesService>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let (tx, rx) = mpsc::channel::<Event>(32);

    tokio::spawn(async move {
        let Some(mgr) = svc.manager().cloned() else {
            let snap = svc.engine_status();
            let _ = tx
                .send(progress_sse_event(snap.loaded, &snap.load_progress))
                .await;
            return;
        };

        let mut watch_rx = mgr.subscribe_progress();
        let initial_prog = mgr.current_progress();
        let mut is_loading = initial_prog.state == "loading";
        if tx
            .send(progress_sse_event(mgr.is_loaded(), &initial_prog))
            .await
            .is_err()
        {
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
                    let snap = mgr.current_progress();
                    is_loading = snap.state == "loading";
                    if tx.send(progress_sse_event(mgr.is_loaded(), &snap)).await.is_err() {
                        break;
                    }
                }
                _ = ticker.tick(), if is_loading => {
                    let snap = mgr.current_progress();
                    is_loading = snap.state == "loading";
                    if is_loading && tx.send(progress_sse_event(mgr.is_loaded(), &snap)).await.is_err() {
                        break;
                    }
                }
                _ = tx.closed() => break,
            }
        }
    });

    Sse::new(ReceiverOkStream(rx)).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

async fn handle_acquire_lease(
    State(svc): State<Arc<ResponsesService>>,
    body_bytes: Bytes,
) -> Response {
    let body = match parse_json_body(&body_bytes) {
        Ok(b) => b,
        Err(e) => return api_error_response(e),
    };
    blocking_json(move || {
        svc.acquire_lease(&body)
            .map(|st| serde_json::to_value(st).unwrap_or(Value::Null))
    })
    .await
}

async fn handle_release_lease(
    State(svc): State<Arc<ResponsesService>>,
    AxumPath(client_id): AxumPath<String>,
    Query(qs): Query<HashMap<String, String>>,
) -> Response {
    let immediate = qs
        .get("immediate")
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes"));
    blocking_json(move || {
        Ok(serde_json::to_value(svc.release_lease(&client_id, immediate)).unwrap_or(Value::Null))
    })
    .await
}

async fn handle_unload_engine(State(svc): State<Arc<ResponsesService>>) -> Response {
    blocking_json(move || Ok(svc.unload_engine())).await
}

async fn handle_warmup_prefix(
    State(svc): State<Arc<ResponsesService>>,
    body_bytes: Bytes,
) -> Response {
    let body = match parse_json_body(&body_bytes) {
        Ok(b) => b,
        Err(e) => return api_error_response(e),
    };
    blocking_json(move || svc.warmup_prefix(&body)).await
}

async fn handle_get_response(
    State(svc): State<Arc<ResponsesService>>,
    AxumPath(response_id): AxumPath<String>,
) -> Response {
    let rid = response_id.clone();
    match tokio::task::spawn_blocking(move || svc.get_response_object(&rid)).await {
        Ok(Some(obj)) => json_response(200, obj),
        Ok(None) => response_not_found(&response_id),
        Err(e) => internal_error_response(e.to_string()),
    }
}

async fn handle_head_response(
    State(svc): State<Arc<ResponsesService>>,
    AxumPath(response_id): AxumPath<String>,
) -> StatusCode {
    match tokio::task::spawn_blocking(move || svc.is_response_resumable(&response_id)).await {
        Ok(true) => StatusCode::OK,
        Ok(false) => StatusCode::NOT_FOUND,
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

async fn handle_delete_response(
    State(svc): State<Arc<ResponsesService>>,
    AxumPath(response_id): AxumPath<String>,
) -> Response {
    let rid = response_id.clone();
    match tokio::task::spawn_blocking(move || svc.delete_response(&rid)).await {
        Ok(true) => json_response(
            200,
            json!({
                "id": response_id,
                "object": "response.deleted",
                "deleted": true,
            }),
        ),
        Ok(false) => response_not_found(&response_id),
        Err(e) => internal_error_response(e.to_string()),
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
        Err(e) => return api_error_response(e),
    };

    if !body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
        return blocking_json(move || svc.create_response(&body, None, None)).await;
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

        if let Err(err) = svc.create_response(&body, Some(&mut emit_fn), Some(&abort_worker)) {
            let msg = if !emitted_any {
                SseMsg::PreStreamError(err)
            } else {
                SseMsg::Event("error".to_string(), err.to_body())
            };
            let _ = tx.blocking_send(msg);
        }
    });

    match rx.recv().await {
        Some(SseMsg::PreStreamError(err)) => api_error_response(err),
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
        None => internal_error_response("Response stream ended unexpectedly"),
    }
}

async fn handle_not_found(uri: Uri) -> Response {
    let path = uri.path();
    api_error_response(ApiError::new(
        404,
        format!(
            "Unsupported endpoint '{path}'. Only stateful POST /v1/responses and /v1/engine/* are enabled."
        ),
        "not_found",
    ))
}
