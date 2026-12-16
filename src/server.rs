use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};

use crate::http_lite::{
    DEFAULT_SSE_KEEP_ALIVE, HttpHandler, HttpRequest, HttpResponse, SseEvent, SseItem, SseResponse,
    percent_decode_segment,
};
use crate::manager::{LoadProgressSnapshot, ProgressWait};
use crate::responses_api::{ApiError, ResponsesService};

pub fn build_handler(service: Arc<ResponsesService>) -> HttpHandler {
    Arc::new(move |req: HttpRequest| dispatch(&service, req))
}

fn dispatch(svc: &Arc<ResponsesService>, req: HttpRequest) -> HttpResponse {
    let segs = req.path_segments();
    let method = req.method.as_str();

    match segs.as_slice() {
        ["health"] => match method {
            "GET" | "HEAD" => handle_health(svc),
            _ => method_not_allowed("GET, HEAD"),
        },
        ["v1", "models"] => match method {
            "GET" | "HEAD" => handle_models(svc),
            _ => method_not_allowed("GET, HEAD"),
        },
        ["v1", "engine", "status"] => match method {
            "GET" | "HEAD" => handle_engine_status(svc),
            _ => method_not_allowed("GET, HEAD"),
        },
        ["v1", "engine", "progress"] => match method {
            "GET" | "HEAD" => handle_engine_progress(svc),
            _ => method_not_allowed("GET, HEAD"),
        },
        ["v1", "engine", "leases"] => match method {
            "POST" => handle_acquire_lease(svc, &req.body),
            _ => method_not_allowed("POST"),
        },
        ["v1", "engine", "leases", raw_client_id] => match method {
            "DELETE" => match percent_decode_segment(raw_client_id) {
                Ok(client_id) => handle_release_lease(svc, &client_id, &req),
                Err(e) => api_error_response(ApiError::new(
                    400,
                    format!("Invalid client_id encoding: {e}"),
                    "invalid_request_error",
                )),
            },
            _ => method_not_allowed("DELETE"),
        },
        ["v1", "engine", "unload"] => match method {
            "POST" => handle_unload_engine(svc),
            _ => method_not_allowed("POST"),
        },
        ["v1", "responses"] => match method {
            "POST" => handle_create_response(svc, &req.body),
            _ => method_not_allowed("POST"),
        },
        ["v1", "responses", "warmup"] if method == "POST" => handle_warmup_prefix(svc, &req.body),
        ["v1", "responses", raw_response_id] => {
            let response_id = match percent_decode_segment(raw_response_id) {
                Ok(id) => id,
                Err(e) => {
                    return api_error_response(ApiError::new(
                        400,
                        format!("Invalid response_id encoding: {e}"),
                        "invalid_request_error",
                    ));
                }
            };
            match method {
                "GET" => handle_get_response(svc, &response_id),
                "HEAD" => handle_head_response(svc, &response_id),
                "DELETE" => handle_delete_response(svc, &response_id),
                _ => method_not_allowed("GET, HEAD, DELETE"),
            }
        }
        _ => handle_not_found(&req.raw_path),
    }
}

fn json_response(status: u16, body: &Value) -> HttpResponse {
    HttpResponse::json(status, body)
}

fn api_error_response(err: ApiError) -> HttpResponse {
    json_response(err.status, &err.to_body())
}

fn method_not_allowed(allow: &str) -> HttpResponse {
    api_error_response(ApiError::new(
        405,
        format!("Method not allowed (allowed: {allow})"),
        "method_not_allowed",
    ))
    .with_header("Allow", allow)
}

fn response_not_found(response_id: &str) -> HttpResponse {
    api_error_response(ApiError::new(
        404,
        format!("Response '{response_id}' not found"),
        "response_not_found",
    ))
}

fn parse_json_body(bytes: &[u8]) -> Result<Value, ApiError> {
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

fn handle_health(svc: &Arc<ResponsesService>) -> HttpResponse {
    json_response(200, &svc.health_payload())
}

fn handle_models(svc: &Arc<ResponsesService>) -> HttpResponse {
    json_response(200, &svc.models_payload())
}

fn handle_engine_status(svc: &Arc<ResponsesService>) -> HttpResponse {
    let payload = serde_json::to_value(svc.engine_status()).unwrap_or(Value::Null);
    json_response(200, &payload)
}

fn progress_sse_event(loaded: bool, progress: &LoadProgressSnapshot) -> SseEvent {
    let payload = json!({ "loaded": loaded, "progress": progress });
    SseEvent::named("engine.progress", payload.to_string())
}

fn handle_engine_progress(svc: &Arc<ResponsesService>) -> HttpResponse {
    let (tx, rx) = mpsc::sync_channel::<SseItem>(32);
    let cancel = Arc::new(AtomicBool::new(false));

    let Some(mgr) = svc.manager().cloned() else {
        let snap = svc.engine_status();
        let _ = tx.send(SseItem::Event(progress_sse_event(
            snap.loaded,
            &snap.load_progress,
        )));
        return HttpResponse::Sse(SseResponse {
            rx,
            cancel,
            on_cancel: None,
            keep_alive: DEFAULT_SSE_KEEP_ALIVE,
            cancel_on_shutdown: true,
        });
    };

    let mgr_worker = Arc::clone(&mgr);
    let mgr_wake = Arc::clone(&mgr);
    let cancel_worker = Arc::clone(&cancel);
    let _ = thread::Builder::new()
        .name("chardx-sse-progress".to_string())
        .spawn(move || {
            let (initial_prog, mut sub) = mgr_worker.subscribe_progress();
            let mut is_loading = initial_prog.state == "loading";
            if tx
                .send(SseItem::Event(progress_sse_event(
                    mgr_worker.is_loaded(),
                    &initial_prog,
                )))
                .is_err()
            {
                return;
            }

            loop {
                let timeout = if is_loading {
                    Some(Duration::from_millis(250))
                } else {
                    None
                };
                match sub.wait_change(timeout, &cancel_worker) {
                    ProgressWait::Closed => break,
                    ProgressWait::Changed(mut snap) => {
                        if snap.state == "loading" {
                            snap = mgr_worker.current_progress();
                        }
                        is_loading = snap.state == "loading";
                        if tx
                            .send(SseItem::Event(progress_sse_event(
                                mgr_worker.is_loaded(),
                                &snap,
                            )))
                            .is_err()
                        {
                            break;
                        }
                    }
                    ProgressWait::Timeout => {
                        let snap = mgr_worker.current_progress();
                        is_loading = snap.state == "loading";
                        if is_loading
                            && tx
                                .send(SseItem::Event(progress_sse_event(
                                    mgr_worker.is_loaded(),
                                    &snap,
                                )))
                                .is_err()
                        {
                            break;
                        }
                    }
                }
            }
        });

    HttpResponse::Sse(SseResponse {
        rx,
        cancel,
        on_cancel: Some(Box::new(move || mgr_wake.notify_progress_waiters())),
        keep_alive: DEFAULT_SSE_KEEP_ALIVE,
        cancel_on_shutdown: true,
    })
}

fn handle_acquire_lease(svc: &Arc<ResponsesService>, body_bytes: &[u8]) -> HttpResponse {
    let body = match parse_json_body(body_bytes) {
        Ok(b) => b,
        Err(e) => return api_error_response(e),
    };
    match svc.acquire_lease(&body) {
        Ok(st) => json_response(200, &serde_json::to_value(st).unwrap_or(Value::Null)),
        Err(err) => api_error_response(err),
    }
}

fn handle_release_lease(
    svc: &Arc<ResponsesService>,
    client_id: &str,
    req: &HttpRequest,
) -> HttpResponse {
    let immediate = req
        .query
        .get("immediate")
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes"));
    let st = svc.release_lease(client_id, immediate);
    json_response(200, &serde_json::to_value(st).unwrap_or(Value::Null))
}

fn handle_unload_engine(svc: &Arc<ResponsesService>) -> HttpResponse {
    json_response(200, &svc.unload_engine())
}

fn handle_warmup_prefix(svc: &Arc<ResponsesService>, body_bytes: &[u8]) -> HttpResponse {
    let body = match parse_json_body(body_bytes) {
        Ok(b) => b,
        Err(e) => return api_error_response(e),
    };
    match svc.warmup_prefix(&body) {
        Ok(val) => json_response(200, &val),
        Err(err) => api_error_response(err),
    }
}

fn handle_get_response(svc: &Arc<ResponsesService>, response_id: &str) -> HttpResponse {
    match svc.get_response_object(response_id) {
        Some(obj) => json_response(200, &obj),
        None => response_not_found(response_id),
    }
}

fn handle_head_response(svc: &Arc<ResponsesService>, response_id: &str) -> HttpResponse {
    if svc.is_response_resumable(response_id) {
        HttpResponse::empty(200)
    } else {
        HttpResponse::empty(404)
    }
}

fn handle_delete_response(svc: &Arc<ResponsesService>, response_id: &str) -> HttpResponse {
    if svc.delete_response(response_id) {
        json_response(
            200,
            &json!({
                "id": response_id,
                "object": "response.deleted",
                "deleted": true,
            }),
        )
    } else {
        response_not_found(response_id)
    }
}

fn handle_create_response(svc: &Arc<ResponsesService>, body_bytes: &[u8]) -> HttpResponse {
    let body = match parse_json_body(body_bytes) {
        Ok(b) => b,
        Err(e) => return api_error_response(e),
    };

    if !body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
        return match svc.create_response(&body, None, None) {
            Ok(val) => json_response(200, &val),
            Err(err) => api_error_response(err),
        };
    }

    // Streaming SSE path: worker sends items over bounded channel. `http_lite` waits for the
    // first item before committing HTTP 200 text/event-stream headers so pre-flight errors
    // (400, 404 previous_response_not_found, 507 insufficient_memory) return JSON HTTP errors.
    let (tx, rx) = mpsc::sync_channel::<SseItem>(128);
    let abort = Arc::new(AtomicBool::new(false));
    let abort_worker = Arc::clone(&abort);
    let svc_worker = Arc::clone(svc);

    let spawn_res = thread::Builder::new()
        .name("chardx-sse-response".to_string())
        .spawn(move || {
            let mut emitted_any = false;
            let tx_emit = tx.clone();
            let abort_emit = Arc::clone(&abort_worker);
            let mut emit_fn = |ev_type: &str, payload: Value| {
                emitted_any = true;
                if abort_emit.load(Ordering::Acquire) {
                    return;
                }
                let item = SseItem::Event(SseEvent::named(ev_type, payload.to_string()));
                if tx_emit.send(item).is_err() {
                    abort_emit.store(true, Ordering::Release);
                }
            };

            if let Err(err) =
                svc_worker.create_response(&body, Some(&mut emit_fn), Some(&abort_worker))
            {
                let item = if !emitted_any {
                    SseItem::PreStreamError(api_error_response(err))
                } else {
                    SseItem::Event(SseEvent::named("error", err.to_body().to_string()))
                };
                let _ = tx.send(item);
            }
        });

    if let Err(e) = spawn_res {
        return api_error_response(ApiError::new(
            500,
            format!("Failed to spawn response worker thread: {e}"),
            "internal_error",
        ));
    }

    HttpResponse::Sse(SseResponse {
        rx,
        cancel: abort,
        on_cancel: None,
        keep_alive: DEFAULT_SSE_KEEP_ALIVE,
        cancel_on_shutdown: true,
    })
}

fn handle_not_found(path: &str) -> HttpResponse {
    api_error_response(ApiError::new(
        404,
        format!(
            "Unsupported endpoint '{path}'. Only stateful POST /v1/responses and /v1/engine/* are enabled."
        ),
        "not_found",
    ))
}
