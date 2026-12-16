use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use chardx::util::TestTempDir as TempDir;

use chardx::client::{
    ClientMetrics, ClientToolCall, DaemonClient, LeaseError, ResponseStreamEvent,
};
use chardx::config::{ChatArgs, Cli, Commands};
use chardx::engine::{
    DecodeOptions, DecodeResult, EngineClient, EngineError, EngineInfo, EngineLaunchConfig,
    LoadProgressUpdate, PrefillProgress, PrefillResult, SubprocessEngine, format_decode_cmd,
};
use chardx::http_lite::{CancelToken, ServerConfig, ServerHandle, send_request, spawn_server};
use chardx::manager::{EngineManager, EngineManagerOptions, LoadProgressSnapshot, MemoryCheck};
use chardx::qwen4_format::{
    TempImageFiles, encode_system_prefix, prompt_ends_in_think,
};
use chardx::responses_api::{
    HarnessConfig, ResponsesService, SamplingRequestParams, resolve_decode_options,
};
use chardx::server::build_handler;
use chardx::state_store::{CommitParams, StateStore, StoreError, hash_prefix_tokens};
use chardx::tokenizer::Qwen4Tokenizer;
use chardx::tools::gate::{describe_tool_call, execute_tool_with_gate};
use chardx::tools::sandbox::{
    FsChange, FsChangeKind, SandboxProbe, bwrap_available, probe_bash,
};
use chardx::tools::{SessionToolEnv, execute_tool};
use chardx::tui::session::{NoticeLevel, SessionEntry, SessionState};
use chardx::tui::session_store::{list_sessions, load_session, save_session};
use chardx::tui::term::{
    BufferSink, CLEAR_ALL_SCROLLBACK_HOME, InlineRenderer, SYNC_END, SYNC_START,
};
use chardx::tui::ui::{
    ActiveModal, ApprovalModalCache, StreamingView, UiViewState, render_inline_frame,
};
use chardx::tui::{HELP_TEXT, run_headless_print};

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum FakeOp {
    Prefill(usize),
    Decode(usize),
    SlotReset(usize),
    GdnSave(String, usize),
    GdnLoad(String, usize),
    KvSave(String, usize, usize),
    KvLoad(String, usize),
}

struct FakeState {
    pos: usize,
    tokens: Vec<u32>,
    reply_scripts: VecDeque<Vec<u32>>,
    ops: Vec<FakeOp>,
    decode_opts: Vec<DecodeOptions>,
}

struct FakeEngine {
    tok: Qwen4Tokenizer,
    info: EngineInfo,
    fingerprint: String,
    state: Mutex<FakeState>,
}

impl FakeEngine {
    fn new(tok: Qwen4Tokenizer, scripts: Vec<Vec<u32>>) -> Arc<Self> {
        Self::new_with_fingerprint(tok, "fakehash01234567", scripts)
    }

    fn new_with_fingerprint(
        tok: Qwen4Tokenizer,
        fingerprint: &str,
        scripts: Vec<Vec<u32>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            tok,
            info: EngineInfo {
                max_ctx: 8192,
                kv_pages: 128,
                spec: "mtp".to_string(),
                images: true,
                model: "fake".to_string(),
            },
            fingerprint: fingerprint.to_string(),
            state: Mutex::new(FakeState {
                pos: 0,
                tokens: Vec::new(),
                reply_scripts: scripts.into_iter().collect(),
                ops: Vec::new(),
                decode_opts: Vec::new(),
            }),
        })
    }

    fn ops(&self) -> Vec<FakeOp> {
        self.state.lock().unwrap().ops.clone()
    }

    fn decode_opts(&self) -> Vec<DecodeOptions> {
        self.state.lock().unwrap().decode_opts.clone()
    }

    fn clear_ops(&self) {
        self.state.lock().unwrap().ops.clear();
    }

    fn tokens(&self) -> Vec<u32> {
        self.state.lock().unwrap().tokens.clone()
    }
}

impl EngineClient for FakeEngine {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn model_fingerprint(&self) -> &str {
        &self.fingerprint
    }

    fn prefill(
        &self,
        _slot: usize,
        ids: &[u32],
        _images: &[String],
        on_progress: Option<&mut dyn FnMut(PrefillProgress)>,
        _abort: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefillResult, EngineError> {
        let mut st = self.state.lock().unwrap();
        st.ops.push(FakeOp::Prefill(ids.len()));
        st.tokens.extend_from_slice(ids);
        st.pos = st.tokens.len();
        if let Some(cb) = on_progress {
            cb(PrefillProgress {
                done: ids.len(),
                total: ids.len(),
                tps: 1000.0,
            });
        }
        Ok(PrefillResult {
            pos: st.pos,
            ms: 1.0,
            tps: 1000.0,
        })
    }

    fn decode(
        &self,
        _slot: usize,
        max_new: usize,
        opts: &DecodeOptions,
        mut on_token: Option<&mut dyn FnMut(u32)>,
        abort: Option<&Arc<AtomicBool>>,
    ) -> Result<DecodeResult, EngineError> {
        let mut st = self.state.lock().unwrap();
        st.decode_opts.push(opts.clone());
        let script = st.reply_scripts.pop_front().unwrap_or_else(|| {
            let mut v = self.tok.encode_data("plan");
            v.push(self.tok.id_think_end());
            v.extend(self.tok.encode_data("ok"));
            v.push(self.tok.id_im_end());
            v
        });
        let mut cancelled = false;
        let mut emitted = Vec::new();
        for tid in script.into_iter().take(max_new) {
            if abort.is_some_and(|a| a.load(std::sync::atomic::Ordering::Relaxed)) {
                cancelled = true;
                break;
            }
            st.tokens.push(tid);
            emitted.push(tid);
            if let Some(cb) = on_token.as_deref_mut() {
                cb(tid);
            }
        }
        st.ops.push(FakeOp::Decode(emitted.len()));
        st.pos = st.tokens.len();
        let reason = if cancelled {
            "cancel"
        } else if emitted.last().copied() == Some(self.tok.id_im_end()) {
            "stop"
        } else {
            "length"
        };
        Ok(DecodeResult {
            tokens: emitted,
            finish_reason: reason.to_string(),
            decode_ms: 10.0,
            tps: 50.0,
        })
    }

    fn slot_reset(&self, slot: usize) -> Result<(), EngineError> {
        let mut st = self.state.lock().unwrap();
        st.ops.push(FakeOp::SlotReset(slot));
        st.tokens.clear();
        st.pos = 0;
        Ok(())
    }

    fn gdn_save(&self, _slot: usize, path: &Path) -> Result<(), EngineError> {
        let mut st = self.state.lock().unwrap();
        let payload = json!({ "pos": st.pos, "tokens": st.tokens }).to_string();
        std::fs::write(path, payload.as_bytes()).map_err(|e| EngineError::generic(e.to_string()))?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let pos = st.pos;
        st.ops.push(FakeOp::GdnSave(name, pos));
        Ok(())
    }

    fn gdn_load(&self, _slot: usize, path: &Path) -> Result<(), EngineError> {
        let raw = std::fs::read_to_string(path).map_err(|e| EngineError::generic(e.to_string()))?;
        let data: Value =
            serde_json::from_str(&raw).map_err(|e| EngineError::generic(e.to_string()))?;
        let mut st = self.state.lock().unwrap();
        st.tokens = data["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        st.pos = data["pos"].as_u64().unwrap() as usize;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let pos = st.pos;
        st.ops.push(FakeOp::GdnLoad(name, pos));
        Ok(())
    }

    fn kv_save(&self, _slot: usize, path: &Path, from_page: usize) -> Result<usize, EngineError> {
        let mut st = self.state.lock().unwrap();
        let total_pages = st.pos.div_ceil(64).max(1);
        let buf = vec![b'K'; total_pages * 4096];
        std::fs::write(path, &buf).map_err(|e| EngineError::generic(e.to_string()))?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        st.ops.push(FakeOp::KvSave(name, from_page, total_pages));
        Ok(total_pages)
    }

    fn kv_load(&self, _slot: usize, path: &Path, pages: isize) -> Result<(), EngineError> {
        let sz = std::fs::metadata(path)
            .map_err(|e| EngineError::generic(e.to_string()))?
            .len() as usize;
        let loaded = if pages > 0 {
            pages as usize
        } else {
            (sz / 4096).max(1)
        };
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        self.state.lock().unwrap().ops.push(FakeOp::KvLoad(name, loaded));
        Ok(())
    }

    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
        Ok(HashMap::from([
            ("total_mib".to_string(), "18432".to_string()),
            ("used_mib".to_string(), "15000".to_string()),
            ("untracked_allocs".to_string(), "0".to_string()),
        ]))
    }

    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
        Ok(HashMap::from([
            ("loaded".to_string(), "0".to_string()),
            ("bytes".to_string(), "0".to_string()),
        ]))
    }

    fn close(&self) {}
}

struct TestHttp {
    addr: String,
}

impl TestHttp {
    fn send(&self, method: &str, path: &str, body: Option<&Value>) -> (u16, String) {
        let encoded = body.map(|val| serde_json::to_vec(val).unwrap());
        let body_arg = encoded.as_deref().map(|b| ("application/json", b));
        let resp = send_request(
            &self.addr,
            &self.addr,
            method,
            path,
            body_arg,
            Duration::from_secs(10),
        )
        .unwrap();
        (resp.status, String::from_utf8_lossy(&resp.body).into_owned())
    }

    fn get_json(&self, path: &str) -> (u16, Value) {
        let (st, txt) = self.send("GET", path, None);
        (st, serde_json::from_str(&txt).unwrap_or(Value::Null))
    }

    fn post_json(&self, path: &str, body: &Value) -> (u16, Value) {
        let (st, txt) = self.send("POST", path, Some(body));
        (st, serde_json::from_str(&txt).unwrap_or(Value::Null))
    }

    fn delete_json(&self, path: &str) -> (u16, Value) {
        let (st, txt) = self.send("DELETE", path, None);
        (st, serde_json::from_str(&txt).unwrap_or(Value::Null))
    }
}

fn spawn_test_server(svc: Arc<ResponsesService>) -> (TestHttp, ServerHandle) {
    let handler = build_handler(svc);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let handle = spawn_server(listener, handler, ServerConfig::default()).unwrap();
    let addr = handle.addr().to_string();
    (TestHttp { addr }, handle)
}

fn parse_sse(raw: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut cur_ev = String::new();
    for line in raw.lines() {
        if let Some(ev) = line.strip_prefix("event: ") {
            cur_ev = ev.trim().to_string();
        } else if let Some(data) = line.strip_prefix("data: ")
            && let Ok(v) = serde_json::from_str::<Value>(data)
        {
            out.push((cur_ev.clone(), v));
        }
    }
    out
}

#[test]
fn stateful_tool_loop_rewind_fork_cap_and_metrics() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let cap = 320usize;

    let mut tool_reply = tok.encode_data("need file");
    tool_reply.push(tok.id_think_end());
    tool_reply.push(tok.id_tool_call_start());
    tool_reply.extend(
        tok.encode_data("\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"),
    );
    tool_reply.push(tok.id_tool_call_end());
    tool_reply.push(tok.id_im_end());

    let mut final_reply = tok.encode_data("done");
    final_reply.push(tok.id_think_end());
    final_reply.extend(tok.encode_data("All good."));
    final_reply.push(tok.id_im_end());

    let mut branch_reply = tok.encode_data("b2");
    branch_reply.push(tok.id_think_end());
    branch_reply.extend(tok.encode_data("Forked!"));
    branch_reply.push(tok.id_im_end());

    let eng = FakeEngine::new(tok.clone(), vec![tool_reply, final_reply, branch_reply]);
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(
        eng.clone(),
        None,
        tok.clone(),
        store.clone(),
        HarnessConfig {
            model_id: "qwen4-test".to_string(),
            max_tool_output_tokens: cap,
            ..HarnessConfig::default()
        },
    );
    let (http, srv_handle) = spawn_test_server(svc);

    // /health advertises configured max_tool_output_tokens
    let (st, health) = http.get_json("/health");
    assert_eq!(st, 200);
    assert_eq!(health["max_tool_output_tokens"].as_u64(), Some(cap as u64));

    // Chat completions must be rejected (404)
    let (st, _) = http.post_json("/v1/chat/completions", &json!({"messages": []}));
    assert_eq!(st, 404);

    // Turn 1 (SSE): reasoning + tool_call + chardx.metrics -> stays hot (no GDN_SAVE)
    let (st, body_txt) = http.send(
        "POST",
        "/v1/responses",
        Some(&json!({
            "model": "qwen4-test",
            "instructions": "You are pi.",
            "input": "list files",
            "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}],
            "stream": true
        })),
    );
    assert_eq!(st, 200);
    let evs = parse_sse(&body_txt);
    let ev_names: Vec<&str> = evs.iter().map(|(n, _)| n.as_str()).collect();
    assert!(ev_names.contains(&"response.created"));
    assert!(ev_names.contains(&"response.reasoning_summary_text.delta"));
    assert!(ev_names.contains(&"response.function_call_arguments.done"));
    assert!(ev_names.contains(&"chardx.metrics"));
    assert_eq!(ev_names.last().copied(), Some("response.completed"));

    let r1 = &evs.last().unwrap().1["response"];
    let r1_id = r1["id"].as_str().unwrap().to_string();
    assert_eq!(r1["usage"]["input_tokens_details"]["cached_tokens"], 0);
    assert!(r1["metadata"]["used_tokens"].as_u64().unwrap() > 0);
    assert_eq!(r1["metadata"]["max_ctx"].as_u64().unwrap(), 8192);
    assert!(!eng.ops().iter().any(|op| matches!(op, FakeOp::GdnSave(n, _) if n.contains(&r1_id))));

    // Turn 2 (hot continuation with oversized 4,000-byte function_call_output):
    // zero GDN_LOAD, enforces max_tool_output_tokens cap, flushes on user end_turn
    let call_id = r1["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|it| it["type"] == "function_call")
        .unwrap()["call_id"]
        .as_str()
        .unwrap();
    let mut big_out = String::new();
    for i in 1..=100 {
        big_out.push_str(&format!("ROW_{i:03}: 0123456789abcdef0123456789abcdef\n"));
    }
    big_out.push_str("EXIT_CODE=1");

    eng.clear_ops();
    let (st, r2) = http.post_json(
        "/v1/responses",
        &json!({
            "model": "qwen4-test",
            "previous_response_id": r1_id,
            "input": [{"type": "function_call_output", "call_id": call_id, "output": big_out}],
            "stream": false
        }),
    );
    assert_eq!(st, 200);
    assert_eq!(r2["status"], "completed");
    let r2_id = r2["id"].as_str().unwrap().to_string();
    assert!(r2["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0);
    assert!(!eng.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));
    // Lazy checkpointing: while r2 stays hot in RAM (< checkpoint_interval), zero SSD writes occur.
    assert!(!eng.ops().iter().any(|op| matches!(op, FakeOp::GdnSave(n, _) if n.contains(&r2_id))));

    let prefill_n = eng
        .ops()
        .into_iter()
        .find_map(|op| match op {
            FakeOp::Prefill(n) => Some(n),
            _ => None,
        })
        .expect("expected delta prefill");
    assert!(
        prefill_n <= cap + 32,
        "expected capped delta prefill <= {}, got {prefill_n}",
        cap + 32
    );
    let full_decoded = tok.decode(&eng.tokens(), false);
    assert!(full_decoded.contains("ROW_001:"));
    assert!(full_decoded.contains("EXIT_CODE=1"));
    assert!(full_decoded.contains("tool output capped at 320 tokens"));

    // Turn 3 (unrelated session switches slot 0 -> flushes hot r2 to disk, then cold-resume r2)
    eng.clear_ops();
    let (st, _) = http.post_json(
        "/v1/responses",
        &json!({"model": "qwen4-test", "input": "unrelated"}),
    );
    assert_eq!(st, 200);
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::GdnSave(n, _) if n.contains(&r2_id))));

    eng.clear_ops();
    let (st, r3) = http.post_json(
        "/v1/responses",
        &json!({"model": "qwen4-test", "previous_response_id": r2_id, "input": "now explain"}),
    );
    assert_eq!(st, 200);
    assert_eq!(
        r3["usage"]["input_tokens_details"]["cached_tokens"],
        r2["metadata"]["slot_pos"]
    );
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::KvLoad(_, _))));
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));

    // HEAD /v1/responses/{id} -> 200 for resumable, 404 for unknown
    assert_eq!(http.send("HEAD", &format!("/v1/responses/{r2_id}"), None).0, 200);
    assert_eq!(
        http.send("HEAD", "/v1/responses/resp_does_not_exist", None).0,
        404
    );

    srv_handle.stop();
    store.close();
}

#[test]
fn uncheckpointed_rewind_and_disk_quota() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let eng = FakeEngine::new(tok, vec![]);
    let store = StateStore::new(tmp.path(), eng.clone(), 0.0001, 4096).unwrap();
    store.set_max_cache_bytes_for_test(20_000);

    let (_, b1) = store.prepare_for_request(None).unwrap();
    eng.prefill(0, &[10, 20, 30], &[], None, None).unwrap();
    store
        .commit_response(CommitParams {
            response_id: "resp_1",
            parent_id: None,
            branch_id: &b1,
            pos: 3,
            ended_with_im_end: true,
            delta_tokens: &[10, 20, 30],
            effort: "high",
            has_tool_calls: false,
            response_json: &json!({"id": "resp_1"}),
        })
        .unwrap();
    // Explicitly flush resp_1 to create a disk checkpoint boundary before uncheckpointed resp_2.
    store.flush_hot_slot().unwrap();

    store.prepare_for_request(Some("resp_1")).unwrap();
    eng.prefill(0, &[40, 50], &[], None, None).unwrap();
    store
        .commit_response(CommitParams {
            response_id: "resp_2",
            parent_id: Some("resp_1"),
            branch_id: &b1,
            pos: 5,
            ended_with_im_end: true,
            delta_tokens: &[40, 50],
            effort: "high",
            has_tool_calls: true,
            response_json: &json!({"id": "resp_2"}),
        })
        .unwrap();
    assert!(!store.get_response("resp_2").unwrap().unwrap().gdn_saved);

    store.prepare_for_request(Some("resp_2")).unwrap();
    eng.prefill(0, &[60, 70], &[], None, None).unwrap();
    store
        .commit_response(CommitParams {
            response_id: "resp_3",
            parent_id: Some("resp_2"),
            branch_id: &b1,
            pos: 7,
            ended_with_im_end: true,
            delta_tokens: &[60, 70],
            effort: "high",
            has_tool_calls: false,
            response_json: &json!({"id": "resp_3"}),
        })
        .unwrap();

    // Rewind & fork directly from uncheckpointed resp_2 -> loads resp_1 + replays [40, 50]
    eng.clear_ops();
    let (parent, b2) = store.prepare_for_request(Some("resp_2")).unwrap();
    assert_eq!(parent.unwrap().response_id, "resp_2");
    assert_ne!(b2, b1);
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(n, _) if n.contains("resp_1"))));
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::Prefill(2))));
    assert_eq!(eng.tokens(), vec![10, 20, 30, 40, 50]);

    assert!(matches!(
        store.prepare_for_request(Some("resp_missing")),
        Err(StoreError::NotFound(_))
    ));

    // Trigger LRU disk quota eviction: tighten quota to 6 KB (each branch .kv is 4096 bytes)
    // and commit a new branch; oldest inactive branch (b1) must be evicted while active tip survives.
    store.set_max_cache_bytes_for_test(6_000);
    std::thread::sleep(Duration::from_millis(5));
    let (_, b3) = store.prepare_for_request(None).unwrap();
    eng.prefill(0, &[90, 91], &[], None, None).unwrap();
    store
        .commit_response(CommitParams {
            response_id: "resp_b3",
            parent_id: None,
            branch_id: &b3,
            pos: 2,
            ended_with_im_end: true,
            delta_tokens: &[90, 91],
            effort: "high",
            has_tool_calls: false,
            response_json: &json!({"id": "resp_b3"}),
        })
        .unwrap();
    store.flush_hot_slot().unwrap();

    assert!(
        store.disk_usage_bytes() <= 6_000,
        "disk quota not enforced: {} bytes",
        store.disk_usage_bytes()
    );
    assert!(!store.is_resumable("resp_1"));
    assert!(!store.is_resumable("resp_3"));
    assert!(store.is_resumable("resp_b3"));
    store.close();
}

#[test]
fn engine_leases_ram_preflight_load_progress_and_unload_resume() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let spawned: Arc<Mutex<Vec<Arc<FakeEngine>>>> = Arc::new(Mutex::new(Vec::new()));
    let avail_mib = Arc::new(Mutex::new(12000u64));

    let spawned_f = Arc::clone(&spawned);
    let tok_f = tok.clone();
    let factory = Arc::new(
        move |_cfg: &EngineLaunchConfig,
              on_prog: Option<Arc<dyn Fn(LoadProgressUpdate) + Send + Sync>>| {
            if let Some(cb) = &on_prog {
                cb(LoadProgressUpdate {
                    stage: "trunk".to_string(),
                    done_bytes: 2_000_000_000,
                    total_bytes: 15_000_000_000,
                    exact: true,
                });
                cb(LoadProgressUpdate {
                    stage: "experts".to_string(),
                    done_bytes: 15_000_000_000,
                    total_bytes: 15_000_000_000,
                    exact: true,
                });
            }
            let eng = FakeEngine::new(tok_f.clone(), vec![]);
            spawned_f.lock().unwrap().push(eng.clone());
            Ok(eng as Arc<dyn EngineClient>)
        },
    );

    let avail_r = Arc::clone(&avail_mib);
    let mem_reader = Arc::new(move || {
        HashMap::from([
            ("MemTotal".to_string(), 27698u64),
            ("MemAvailable".to_string(), *avail_r.lock().unwrap()),
            ("SwapFree".to_string(), 0u64),
        ])
    });

    let mut cfg = EngineLaunchConfig::new("fake", "/nonexistent/model.strata");
    cfg.max_ctx = Some(8192);

    let mgr = EngineManager::new(
        cfg,
        EngineManagerOptions {
            ram_headroom_mib: 1500,
            required_ram_mib: 17000,
            lease_grace_s: 0.15,
            watchdog_interval: Duration::from_millis(40),
            engine_factory: Some(factory),
            meminfo_reader: Some(mem_reader),
            ..EngineManagerOptions::default()
        },
    )
    .unwrap();

    let store = Arc::new(StateStore::new(tmp.path(), mgr.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(
        mgr.clone(),
        Some(mgr.clone()),
        tok,
        store.clone(),
        HarnessConfig {
            model_id: "qwen4-test".to_string(),
            ..HarnessConfig::default()
        },
    );
    let (http, srv_handle) = spawn_test_server(svc);

    // 1. Lazy start: not loaded yet, /health works with 0 spawns, and Condvar SSE reports idle
    let (st, h) = http.get_json("/health");
    assert_eq!(st, 200);
    assert_eq!(h["engine_loaded"], false);
    assert_eq!(spawned.lock().unwrap().len(), 0);

    let prog_client = DaemonClient::new(&format!("http://{}/v1", http.addr)).unwrap();
    let (ptx, prx) = mpsc::channel();
    let prog_sub = prog_client.spawn_progress_subscriber(ptx);
    let init_ev = prx.recv_timeout(Duration::from_secs(2)).expect("initial progress SSE");
    assert!(!init_ev.loaded);
    assert_eq!(init_ev.progress.state, "idle");

    // 2. Low RAM -> HTTP 507 with exact shortfall
    let (st, err) = http.post_json(
        "/v1/engine/leases",
        &json!({"client_id": "pi-1", "ttl_s": 60, "load": true}),
    );
    assert_eq!(st, 507);
    assert_eq!(err["error"]["code"], "insufficient_memory");
    assert_eq!(err["error"]["details"]["shortfall_mib"], 6500);
    assert_eq!(spawned.lock().unwrap().len(), 0);

    // 3. Free RAM -> Retry succeeds & spawns engine once with load_progress == 100%
    *avail_mib.lock().unwrap() = 20000;
    let (st, body) = http.post_json(
        "/v1/engine/leases",
        &json!({"client_id": "pi-1", "ttl_s": 60, "load": true}),
    );
    assert_eq!(st, 200);
    assert_eq!(body["loaded"], true);
    assert_eq!(body["active_leases"], 1);
    assert_eq!(body["load_progress"]["state"], "ready");
    assert_eq!(body["load_progress"]["percent"], 100.0);
    assert_eq!(spawned.lock().unwrap().len(), 1);

    // Condvar progress SSE subscriber must receive the ready update promptly without polling
    let mut saw_ready = false;
    let prog_dl = Instant::now() + Duration::from_secs(2);
    while Instant::now() < prog_dl {
        let rem = prog_dl.saturating_duration_since(Instant::now());
        match prx.recv_timeout(rem) {
            Ok(ev) if ev.loaded && ev.progress.state == "ready" => {
                saw_ready = true;
                break;
            }
            Ok(_) => continue,
            Err(_) => break,
        }
    }
    assert!(saw_ready, "Condvar progress SSE did not emit ready transition");
    prog_sub.stop();

    // Second client shares loaded engine (refcount = 2)
    let (_, body) = http.post_json(
        "/v1/engine/leases",
        &json!({"client_id": "pi-2", "ttl_s": 60, "load": true}),
    );
    assert_eq!(body["active_leases"], 2);
    assert_eq!(spawned.lock().unwrap().len(), 1);

    // Run a turn so there is saved state on disk
    let (_, r1) = http.post_json(
        "/v1/responses",
        &json!({"model": "qwen4-test", "input": "hello"}),
    );
    let r1_id = r1["id"].as_str().unwrap().to_string();

    // Release pi-1 -> still loaded
    let (_, body) = http.delete_json("/v1/engine/leases/pi-1");
    assert_eq!(body["active_leases"], 1);
    assert_eq!(body["loaded"], true);

    // Release pi-2 -> watchdog unloads after 0.15s grace
    let _ = http.delete_json("/v1/engine/leases/pi-2");
    let deadline = Instant::now() + Duration::from_secs(2);
    while mgr.is_loaded() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(40));
    }
    assert!(!mgr.is_loaded());

    // Heartbeat-only renewal (`load: false`) after unload must NOT reload
    let (_, body) = http.post_json(
        "/v1/engine/leases",
        &json!({"client_id": "pi-1", "ttl_s": 60, "load": false}),
    );
    assert_eq!(body["loaded"], false);
    assert_eq!(spawned.lock().unwrap().len(), 1);

    // Force load under low RAM succeeds
    *avail_mib.lock().unwrap() = 12000;
    let (_, body) = http.post_json(
        "/v1/engine/leases",
        &json!({"client_id": "pi-3", "ttl_s": 60, "load": true, "force": true}),
    );
    assert_eq!(body["loaded"], true);
    assert_eq!(spawned.lock().unwrap().len(), 2);

    // Resume r1 from disk into the new engine instance!
    let (_, r2) = http.post_json(
        "/v1/responses",
        &json!({"model": "qwen4-test", "previous_response_id": r1_id, "input": "follow up"}),
    );
    assert!(r2["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0);
    let last_ops = spawned.lock().unwrap().last().unwrap().ops();
    assert!(last_ops.iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));

    // Manual POST /v1/engine/unload unloads immediately and clears leases
    let (_, body) = http.post_json("/v1/engine/unload", &json!({}));
    assert_eq!(body["unloaded"], true);
    assert_eq!(body["status"]["loaded"], false);
    assert_eq!(body["status"]["active_leases"], 0);

    srv_handle.stop();
    mgr.shutdown();
    store.close();
}

#[test]
fn subprocess_engine_parses_load_progress_and_stdio_ipc() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let script_path = tmp.path().join("fake-qwen4-engine.sh");
    let script = r#"#!/bin/sh
echo "LOAD_PROGRESS init 0 1000"
echo "LOAD_PROGRESS trunk 250 1000"
echo "LOAD_PROGRESS experts 900 1000"
echo "LOAD_PROGRESS ready 1000 1000"
echo "INFO model=fake-sh spec=mtp images=1 kv_pages=64 chunk=512 vocab=248320"
echo "READY 4096 stop"
while IFS= read -r line; do
  case "$line" in
    SLOT_RESET*) echo "OK SLOT_RESET 0" ;;
    PREFILL*)
      echo "PP 4 4 2.0 2000.0"
      echo "PREFILLED 0 4 2.0 2000.0"
      ;;
    DECODE*)
      echo "T 0 100"
      echo "T 0 248046"
      echo "DONE 0 2 20.0 stop"
      ;;
    MEM_STATS) echo "MEM used_mib=1000 total_mib=18432" ;;
    QUIT) exit 0 ;;
    *) echo "ERR unknown: $line" ;;
  esac
done
"#;
    std::fs::write(&script_path, script).unwrap();
    let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script_path, perms).unwrap();

    let mut cfg = EngineLaunchConfig::new(
        script_path.to_string_lossy().into_owned(),
        tmp.path().join("dummy.strata"),
    );
    cfg.max_ctx = Some(4096);
    cfg.chunk = Some(512);

    let stages = Arc::new(Mutex::new(Vec::<(String, u64, u64, bool)>::new()));
    let st_cb = Arc::clone(&stages);
    let eng = SubprocessEngine::spawn(
        &cfg,
        Duration::from_secs(5),
        Some(Arc::new(move |u| {
            st_cb
                .lock()
                .unwrap()
                .push((u.stage, u.done_bytes, u.total_bytes, u.exact));
        })),
    )
    .expect("spawn fake subprocess engine");

    assert_eq!(eng.info().max_ctx, 4096);
    assert_eq!(eng.info().spec, "mtp");
    assert!(eng.info().images);
    let recorded = stages.lock().unwrap().clone();
    assert!(recorded
        .iter()
        .any(|(s, d, t, e)| s == "experts" && *d == 900 && *t == 1000 && *e));

    eng.slot_reset(0).unwrap();
    let mut saw_pp = false;
    let pf = eng
        .prefill(
            0,
            &[1, 2, 3, 4],
            &[],
            Some(&mut |pp| {
                saw_pp = pp.done == 4 && pp.total == 4;
            }),
            None,
        )
        .unwrap();
    assert!(saw_pp);
    assert_eq!(pf.pos, 4);

    let mut streamed = Vec::new();
    let dec = eng
        .decode(
            0,
            16,
            &DecodeOptions::default(),
            Some(&mut |t| streamed.push(t)),
            None,
        )
        .unwrap();
    assert_eq!(streamed, vec![100, 248046]);
    assert_eq!(dec.finish_reason, "stop");
    let ms = eng.mem_stats().unwrap();
    assert_eq!(ms.get("used_mib").map(String::as_str), Some("1000"));
    eng.close();
}

#[test]
fn all_four_core_tools_work_and_removed_tools_rejected() {
    let dir = TempDir::new().unwrap();
    let env = SessionToolEnv {
        session_id: "sess-1".into(),
        provider: "qwen4".into(),
        model: "qwen4-35b-a3b-compact".into(),
        reasoning_level: "medium".into(),
    };

    let w = execute_tool(
        "write",
        &json!({ "path": "sub/hello.txt", "content": "line1\nline2\nneedle here\nline4\n" }),
        dir.path(),
        &env,
        None,
    );
    assert!(!w.is_error);
    assert_eq!(w.as_text(), "Successfully wrote to sub/hello.txt");

    let r = execute_tool(
        "read",
        &json!({ "path": "sub/hello.txt", "offset": 2, "limit": 2 }),
        dir.path(),
        &env,
        None,
    );
    assert!(!r.is_error);
    assert!(r.as_text().starts_with("line2\nneedle here"));
    assert!(r.as_text().contains("[2 more lines in file. Use offset=4 to continue.]"));

    let e = execute_tool(
        "edit",
        &json!({
            "path": "sub/hello.txt",
            "edits": [{ "oldText": "line2", "newText": "LINE_TWO" }]
        }),
        dir.path(),
        &env,
        None,
    );
    assert!(!e.is_error);
    assert_eq!(e.as_text(), "Successfully replaced 1 block(s) in sub/hello.txt.");

    for removed in ["grep", "find", "ls"] {
        let res = execute_tool(removed, &json!({}), dir.path(), &env, None);
        assert!(res.is_error, "{removed} should be rejected");
        assert!(res.as_text().contains("not found"), "{removed}: {}", res.as_text());
    }

    let b = execute_tool(
        "bash",
        &json!({ "command": "echo $PI_MODEL && exit 7" }),
        dir.path(),
        &env,
        None,
    );
    assert!(b.is_error);
    assert!(b.as_text().contains("qwen4-35b-a3b-compact"));
    assert!(b.as_text().contains("Command exited with code 7"));
}

#[test]
fn headless_agent_loop_enforces_gate_and_uses_stateful_delta() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();

    // Turn 1: calls read (auto-approved) AND write (must be blocked in headless mode!)
    let mut t1 = tok.encode_data("inspecting");
    t1.push(tok.id_think_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(
        tok.encode_data("\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n"),
    );
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(tok.encode_data(
        "\n<function=write>\n<parameter=path>\n/tmp/should_not_exist_chardx_test\n</parameter>\n<parameter=content>\nboom\n</parameter>\n</function>\n",
    ));
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_im_end());

    let mut t2 = tok.encode_data("done");
    t2.push(tok.id_think_end());
    t2.extend(tok.encode_data("Finished inspection safely."));
    t2.push(tok.id_im_end());

    let eng = FakeEngine::new(tok.clone(), vec![t1, t2]);
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(eng, None, tok, store.clone(), HarnessConfig::default());

    let (http, srv) = spawn_test_server(svc);
    let base_v1 = format!("http://{}/v1", http.addr);

    // Verify /v1/engine/progress SSE endpoint streams immediately with consistent {loaded, progress} envelope
    let client = DaemonClient::new(&base_v1).unwrap();
    let (ptx, prx) = mpsc::channel();
    let ph = client.spawn_progress_subscriber(ptx);
    let first_prog = prx
        .recv_timeout(Duration::from_secs(2))
        .expect("progress sse recv");
    assert!(first_prog.loaded);
    assert_eq!(first_prog.progress.state, "ready");
    ph.stop();

    let args = ChatArgs {
        url: base_v1,
        model: "qwen4-35b-a3b-compact".into(),
        context_window: 32768,
        max_tokens: 8192,
        thinking: "medium".into(),
        tools: "read,bash,edit,write".into(),
        allow_unconfirmed_writes: false,
        print: Some("check repo".into()),
        append_system_prompt: None,
        lease_ttl_s: 60,
        heartbeat_ms: 20000,
    };

    run_headless_print(args, "check repo".into()).expect("headless run succeeds");

    assert!(!Path::new("/tmp/should_not_exist_chardx_test").exists());
    // Ephemeral -p run deletes its server-side conversation responses (while reusable prefix cache stays).
    assert!(store.hot_response_id().is_none());
    let leftover_branch_files: Vec<String> = std::fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("branch_") || n.starts_with("resp_"))
        .collect();
    assert!(
        leftover_branch_files.is_empty(),
        "ephemeral -p left branch/response files behind: {leftover_branch_files:?}"
    );

    srv.stop();
    store.close();
}

fn strip_ansi_plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for ch in chars.by_ref() {
                if ('@'..='~').contains(&ch) {
                    break;
                }
            }
            continue;
        }
        if c != '\r' {
            out.push(c);
        }
    }
    out
}

fn has_non_default_bg_sgr(ansi: &str) -> bool {
    let bytes = ansi.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i + 2 < n {
        if bytes[i] == 0x1b && bytes[i + 1] == b'[' {
            let mut j = i + 2;
            while j < n && !(0x40..=0x7E).contains(&bytes[j]) {
                j += 1;
            }
            if j < n && bytes[j] == b'm' {
                let params = &ansi[i + 2..j];
                let codes: Vec<u16> = params
                    .split(';')
                    .filter_map(|p| p.parse::<u16>().ok())
                    .collect();
                let mut k = 0;
                while k < codes.len() {
                    match codes[k] {
                        40..=47 | 100..=107 => return true,
                        48 => return true,
                        38 => {
                            if codes.get(k + 1) == Some(&5) {
                                k += 2;
                            } else if codes.get(k + 1) == Some(&2) {
                                k += 4;
                            }
                        }
                        _ => {}
                    }
                    k += 1;
                }
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
    false
}

fn is_emoji_codepoint(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x1F000..=0x1FFFF
            | 0x2600..=0x27BF
            | 0x2300..=0x23FF
            | 0x2B00..=0x2BFF
            | 0x25B6
            | 0x25C0
            | 0x2139
            | 0xFE0F
            | 0x200D
    )
}

fn base_view<'a>(
    load_progress: &'a LoadProgressSnapshot,
    metrics: &'a ClientMetrics,
    streaming: &'a StreamingView,
) -> UiViewState<'a> {
    UiViewState {
        model_id: "qwen4-35b-a3b-compact",
        thinking_level: "medium",
        engine_loaded: true,
        load_progress,
        metrics,
        max_ctx: 32768,
        entries: &[],
        streaming,
        show_thinking: true,
        show_tool_output: false,
        input: "",
        cursor_chars: 0,
        input_scroll_row: 0,
        modal: None,
        tick: 0,
    }
}

#[test]
fn tui_renders_inline_status_bar_loading_tps_and_modals_across_widths() {
    let load_prog = LoadProgressSnapshot {
        state: "loading".into(),
        stage: "experts".into(),
        done_bytes: 8_589_934_592,
        total_bytes: 15_262_613_504,
        percent: 56.3,
        exact: true,
        elapsed_s: 4.1,
        bytes_per_sec: 2_095_000_000.0,
        error: None,
    };
    let idle_prog = LoadProgressSnapshot::default();
    let metrics = ClientMetrics {
        generating: true,
        phase: "decode".into(),
        used_tokens: 4200,
        max_ctx: 32768,
        cached_tokens: 3900,
        prefill_done: 300,
        prefill_total: 300,
        output_tokens: 42,
        prefill_tps: 785.0,
        decode_tps: 35.1,
        live_tps: 36.8,
    };
    let streaming = StreamingView {
        active: true,
        reasoning: "checking code".into(),
        text: "Hello!".into(),
        active_tool: None,
    };
    let idle_stream = StreamingView::default();

    // 1. Narrow (80 cols) and wide (140 cols): compact bottom status bar + loading progress + TPS
    for width in [80u16, 140u16] {
        let mut sink = BufferSink::new(width, 30);
        let mut renderer = InlineRenderer::new();
        let mut cache = ApprovalModalCache::default();
        let mut st = base_view(&load_prog, &metrics, &streaming);
        st.engine_loaded = false;
        st.tick = 5;
        let out = render_inline_frame(&mut renderer, &mut sink, &st, "s-load", false, &mut cache)
            .unwrap();
        assert!(out.viewport_height <= 29);
        let raw = sink.take_output();
        assert!(raw.starts_with(SYNC_START) && raw.ends_with(SYNC_END));
        // Never emit AlternateScreen or mouse capture sequences
        assert!(!raw.contains("\x1b[?1049h"));
        assert!(!raw.contains("\x1b[?1000h"));

        let plain = strip_ansi_plain(&raw);
        let status_row = plain.lines().last().unwrap_or("");
        assert!(
            status_row.contains("ctx 4.2k/32.8k (13%)") || status_row.contains("ctx 13%"),
            "missing ctx usage in status row at w={width}: {status_row:?}"
        );
        assert!(
            status_row.contains("36.8 tok/s"),
            "missing TPS in status row at w={width}: {status_row:?}"
        );
        assert!(
            plain.contains("Loading Qwen4 [experts]"),
            "missing loading bar at w={width}: {plain:?}"
        );
        if width >= 140 {
            assert!(status_row.contains("Ctrl+T think"));
            assert!(status_row.contains("Ctrl+O tools"));
        }
    }

    // 2. Low-RAM modal when unloaded (both model load and Vision encoder variants)
    let low_ram = ActiveModal::LowRam {
        check: MemoryCheck {
            mem_total_mib: 27699,
            mem_available_mib: 12000,
            swap_free_mib: 0,
            required_mib: 15155,
            headroom_mib: 512,
            threshold_mib: 15667,
            shortfall_mib: 3667,
            ok: false,
        },
        for_vision: false,
        selected: 0,
    };
    let mut sink = BufferSink::new(100, 30);
    let mut renderer = InlineRenderer::new();
    let mut cache = ApprovalModalCache::default();
    let mut st = base_view(&idle_prog, &metrics, &idle_stream);
    st.engine_loaded = false;
    st.modal = Some(&low_ram);
    render_inline_frame(&mut renderer, &mut sink, &st, "s-ram", false, &mut cache).unwrap();
    let ram_text = strip_ansi_plain(&sink.take_output());
    assert!(!ram_text.contains("Loading Qwen4 ["));
    assert!(ram_text.contains("unloaded"));
    assert!(ram_text.contains("Load anyway (ignore RAM check)"));

    let vision_low_ram = ActiveModal::LowRam {
        check: MemoryCheck {
            mem_total_mib: 27699,
            mem_available_mib: 922,
            swap_free_mib: 0,
            required_mib: 892,
            headroom_mib: 512,
            threshold_mib: 1404,
            shortfall_mib: 482,
            ok: false,
        },
        for_vision: true,
        selected: 1,
    };
    st.engine_loaded = true;
    st.modal = Some(&vision_low_ram);
    render_inline_frame(&mut renderer, &mut sink, &st, "s-ram", false, &mut cache).unwrap();
    let vis_text = strip_ansi_plain(&sink.take_output());
    assert!(vis_text.contains("Insufficient RAM to load Vision encoder"));
    assert!(vis_text.contains("Load Vision anyway"));

    // 3. Write-Approval modal
    let approve = ActiveModal::ApproveTool {
        prompt: describe_tool_call("bash", &json!({ "command": "cargo test" })),
    };
    st.modal = Some(&approve);
    render_inline_frame(&mut renderer, &mut sink, &st, "s-ram", false, &mut cache).unwrap();
    let app_text = strip_ansi_plain(&sink.take_output());
    assert!(app_text.contains("Approve bash command"));
    assert!(app_text.contains("$ cargo test"));
}

#[test]
fn tui_startup_uses_reset_bg_zero_emojis_and_renders_help() {
    let idle_prog = LoadProgressSnapshot::default();
    let idle_metrics = ClientMetrics {
        max_ctx: 32768,
        ..ClientMetrics::default()
    };
    let idle_stream = StreamingView::default();

    let mut sink = BufferSink::new(120, 30);
    let mut renderer = InlineRenderer::new();
    let mut cache = ApprovalModalCache::default();
    let st0 = base_view(&idle_prog, &idle_metrics, &idle_stream);
    render_inline_frame(&mut renderer, &mut sink, &st0, "s-start", false, &mut cache).unwrap();
    let startup_raw = sink.take_output();
    assert!(
        !has_non_default_bg_sgr(&startup_raw),
        "startup emitted non-Reset background SGR: {startup_raw:?}"
    );
    let startup_plain = strip_ansi_plain(&startup_raw);
    assert!(startup_plain.contains("ctx 0/32.8k (0%)"));
    for shade in ['░', '▒', '▓'] {
        assert!(!startup_plain.contains(shade));
    }

    let entries = vec![
        SessionEntry::User {
            text: "inspect project".into(),
        },
        SessionEntry::Assistant {
            response_id: Some("resp_1".into()),
            reasoning: "planning".into(),
            text: "Checking files.".into(),
            tool_calls: ["read", "edit", "write", "bash"]
                .iter()
                .enumerate()
                .map(|(i, name)| ClientToolCall {
                    fc_id: format!("fc_{i}"),
                    call_id: format!("call_{i}"),
                    name: (*name).to_string(),
                    arguments: r#"{"path":"src/main.rs"}"#.into(),
                })
                .collect(),
            stop_reason: "completed".into(),
        },
        SessionEntry::ToolResult {
            call_id: "call_0".into(),
            tool_name: "read".into(),
            output_value: json!("ok"),
            display_text: "ok".into(),
            is_error: false,
        },
        SessionEntry::tool_error("call_3", "bash", "err"),
        SessionEntry::Compaction {
            summary: "Goal: polish TUI".into(),
        },
        SessionEntry::Notice {
            text: HELP_TEXT.into(),
            level: NoticeLevel::Info,
        },
    ];

    let tool_stream = StreamingView {
        active: true,
        reasoning: String::new(),
        text: String::new(),
        active_tool: Some("bash".into()),
    };
    let mut st = base_view(&idle_prog, &idle_metrics, &tool_stream);
    st.entries = &entries;
    st.tick = 2;
    render_inline_frame(&mut renderer, &mut sink, &st, "s-start", false, &mut cache).unwrap();
    let raw = sink.take_output();
    assert!(!has_non_default_bg_sgr(&raw));
    let rendered = strip_ansi_plain(&raw);
    for ch in rendered.chars() {
        assert!(
            !is_emoji_codepoint(ch),
            "found emoji codepoint U+{:04X} ({ch:?}) in rendered TUI",
            ch as u32
        );
    }
    for expected in [
        "› read",
        "~ edit",
        "+ write",
        "$ bash",
        "$ running bash",
        "Keybindings:",
        "Shift+Enter / Alt+Enter",
        "Ctrl+T",
        "Ctrl+O",
        "/compact",
        "!<cmd>",
    ] {
        assert!(
            rendered.contains(expected),
            "missing expected rendered text {expected:?}"
        );
    }

    // Inline Ctrl+T toggle emits synchronized clear + scrollback re-render
    st.show_thinking = false;
    render_inline_frame(&mut renderer, &mut sink, &st, "s-start", false, &mut cache).unwrap();
    let toggled = sink.take_output();
    assert!(toggled.starts_with(SYNC_START) && toggled.ends_with(SYNC_END));
    assert!(toggled.contains(CLEAR_ALL_SCROLLBACK_HOME));
    let toggled_plain = strip_ansi_plain(&toggled);
    assert!(toggled_plain.contains("Thinking (1 line) · Ctrl+T"));
}

// ---------------------------------------------------------------------------
// bwrap sandbox & write-checking permission tests
// ---------------------------------------------------------------------------

static SANDBOX_ENV_LOCK: RwLock<()> = RwLock::new(());

struct EnvVarGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var(key).ok();
        // SAFETY: callers hold SANDBOX_ENV_LOCK.write() exclusively within this test binary.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: callers hold SANDBOX_ENV_LOCK.write() exclusively within this test binary.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn sandbox_test_env() -> SessionToolEnv {
    SessionToolEnv {
        session_id: "sb-sess-1".into(),
        provider: "qwen4".into(),
        model: "qwen4-35b-a3b-compact".into(),
        reasoning_level: "medium".into(),
    }
}

#[test]
fn unavailable_bwrap_fails_closed_headless_and_prompts_interactive() {
    let _write_guard = SANDBOX_ENV_LOCK.write().unwrap();
    let _bin_guard = EnvVarGuard::set("CHARDX_BWRAP_BIN", "/nonexistent/chardx-missing-bwrap");

    let dir = TempDir::new().unwrap();
    let env = sandbox_test_env();
    let marker = dir.path().join("must_not_exist.txt");
    let args = json!({ "command": format!("echo nope > {}", marker.display()) });

    match probe_bash(&args, dir.path(), &env, None) {
        SandboxProbe::Unavailable(msg) => {
            assert!(msg.contains("bwrap"), "unexpected unavailable msg: {msg}");
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }
    assert!(!marker.exists(), "probe must not touch host");

    // Headless mode MUST fail closed and NOT execute on host.
    let blocked = execute_tool_with_gate(
        "bash",
        &args,
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| panic!("approval callback must not run when has_ui=false"),
    );
    assert!(blocked.is_error);
    assert!(
        blocked
            .as_text()
            .contains("Blocked bash: sandbox unavailable"),
        "{}",
        blocked.as_text()
    );
    assert!(!marker.exists(), "headless fail-closed must not run command");

    // Interactive mode: denied leaves host untouched.
    let seen_prompt = Arc::new(Mutex::new(None));
    let sp = Arc::clone(&seen_prompt);
    let denied = execute_tool_with_gate(
        "bash",
        &args,
        dir.path(),
        &env,
        false,
        true,
        None,
        move |prompt| {
            *sp.lock().unwrap() = Some(prompt);
            false
        },
    );
    assert!(denied.is_error);
    assert_eq!(denied.as_text(), "User denied bash execution.");
    assert!(!marker.exists());
    let prompt = seen_prompt.lock().unwrap().clone().expect("modal requested");
    assert!(prompt.message.contains("Sandbox unavailable"), "{}", prompt.message);

    // Interactive mode: approved runs directly on host.
    let approved = execute_tool_with_gate(
        "bash",
        &args,
        dir.path(),
        &env,
        false,
        true,
        None,
        |_| true,
    );
    assert!(!approved.is_error, "{}", approved.as_text());
    assert_eq!(fs::read_to_string(&marker).unwrap().trim(), "nope");
}

#[test]
fn bwrap_failing_before_info_fd_and_sandbox_disabled_env() {
    let _write_guard = SANDBOX_ENV_LOCK.write().unwrap();
    let dir = TempDir::new().unwrap();
    let env = sandbox_test_env();

    // 1. Binary exiting without writing to --info-fd fails closed as Unavailable.
    {
        let fake_bin = if Path::new("/bin/false").exists() {
            "/bin/false"
        } else {
            "false"
        };
        let _bin_guard = EnvVarGuard::set("CHARDX_BWRAP_BIN", fake_bin);
        let args = json!({ "command": "echo should_not_run" });

        match probe_bash(&args, dir.path(), &env, None) {
            SandboxProbe::Unavailable(msg) => {
                assert!(
                    msg.contains("bwrap failed before launching command"),
                    "unexpected msg: {msg}"
                );
            }
            other => panic!("expected Unavailable when --info-fd gets EOF, got {other:?}"),
        }

        let blocked = execute_tool_with_gate(
            "bash",
            &args,
            dir.path(),
            &env,
            false,
            false,
            None,
            |_| false,
        );
        assert!(blocked.is_error);
        assert!(blocked.as_text().contains("Blocked bash: sandbox unavailable"));
    }

    // 2. CHARDX_SANDBOX=0 falls back to classic gate.
    {
        let _sb_guard = EnvVarGuard::set("CHARDX_SANDBOX", "0");
        let blocked = execute_tool_with_gate(
            "bash",
            &json!({ "command": "echo hi" }),
            dir.path(),
            &env,
            false,
            false,
            None,
            |_| false,
        );
        assert!(blocked.is_error);
        assert_eq!(
            blocked.as_text(),
            "Blocked bash: interactive confirmation required (no UI available)."
        );
    }
}

#[test]
fn readonly_bash_commands_pass_sandbox_and_auto_allow_headless() {
    let _read_guard = SANDBOX_ENV_LOCK.read().unwrap();
    if !bwrap_available() {
        return;
    }

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("hello.txt"), "alpha\nbeta\ngamma\n").unwrap();
    let env = sandbox_test_env();

    let git_ok = Command::new("git")
        .args(["init", "-q"])
        .current_dir(dir.path())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if git_ok {
        for git_args in [
            &["config", "user.email", "test@example.com"][..],
            &["config", "user.name", "Test"][..],
            &["add", "hello.txt"][..],
            &["commit", "-q", "-m", "init"][..],
        ] {
            let _ = Command::new("git").args(git_args).current_dir(dir.path()).status();
        }
    }

    // 1. ls, cat, PI_* env propagation
    let res = execute_tool_with_gate(
        "bash",
        &json!({ "command": "ls && cat hello.txt && echo model=$PI_MODEL" }),
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| panic!("read-only bash must not request approval"),
    );
    assert!(!res.is_error, "{}", res.as_text());
    let text = res.as_text();
    assert!(text.contains("hello.txt") && text.contains("beta") && text.contains("model=qwen4-35b-a3b-compact"));

    // 2. Heredoc (creates and unlinks a temp file in /tmp inside sandbox)
    match probe_bash(&json!({ "command": "cat <<EOF\nheredoc-ok\nEOF" }), dir.path(), &env, None) {
        SandboxProbe::Completed(obs) => {
            assert!(obs.is_read_only(), "unexpected writes: {:?}", obs.writes);
            assert!(!obs.result.is_error);
            assert_eq!(obs.result.as_text().trim(), "heredoc-ok");
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    // 3. git status in fresh repo AND in workspace repo
    if git_ok {
        match probe_bash(&json!({ "command": "git status --short" }), dir.path(), &env, None) {
            SandboxProbe::Completed(obs) => {
                assert!(obs.is_read_only(), "git status wrote: {:?}", obs.writes);
                assert!(!obs.result.is_error);
            }
            other => panic!("expected Completed for git status, got {other:?}"),
        }
    }
    let repo_cwd = std::env::current_dir().unwrap();
    if repo_cwd.join(".git").exists() {
        match probe_bash(&json!({ "command": "git status -sb" }), &repo_cwd, &env, None) {
            SandboxProbe::Completed(obs) => {
                assert!(obs.is_read_only(), "repo git status wrote: {:?}", obs.writes);
                assert!(!obs.result.is_error, "{}", obs.result.as_text());
            }
            other => panic!("expected Completed for repo git status, got {other:?}"),
        }
    }

    // 4. Read-only command with non-zero exit code (grep miss) auto-allows and preserves exit code.
    let grep_res = execute_tool_with_gate(
        "bash",
        &json!({ "command": "grep nonexistent_needle hello.txt" }),
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| panic!("read-only non-zero bash must not request approval"),
    );
    assert!(grep_res.is_error);
    assert!(grep_res.as_text().contains("Command exited with code 1"));
}

#[test]
fn writing_bash_commands_detect_exact_changes_and_leave_host_untouched() {
    let _read_guard = SANDBOX_ENV_LOCK.read().unwrap();
    if !bwrap_available() {
        return;
    }

    let dir = TempDir::new().unwrap();
    let canon_dir = fs::canonicalize(dir.path()).unwrap();
    let env = sandbox_test_env();

    let existing = canon_dir.join("existing.txt");
    let to_delete = canon_dir.join("delete_me.txt");
    let to_chmod = canon_dir.join("script.sh");
    let move_src = canon_dir.join("a.txt");
    let opaque_dir = canon_dir.join("rebuilt_dir");

    fs::write(&existing, "original\n").unwrap();
    fs::write(&to_delete, "bye\n").unwrap();
    fs::write(&to_chmod, "#!/bin/sh\necho hi\n").unwrap();
    fs::set_permissions(&to_chmod, fs::Permissions::from_mode(0o644)).unwrap();
    fs::write(&move_src, "move me\n").unwrap();
    fs::create_dir(&opaque_dir).unwrap();
    fs::write(opaque_dir.join("inside.txt"), "old\n").unwrap();

    let tmp_target = Path::new("/tmp").join(format!("chardx-sb-tmp-{}", chardx::util::rand_hex(8)));

    let cases: Vec<(String, Vec<FsChange>)> = vec![
        (
            "echo x > new.txt".into(),
            vec![FsChange { path: canon_dir.join("new.txt"), kind: FsChangeKind::Created }],
        ),
        (
            "echo extra >> existing.txt".into(),
            vec![FsChange { path: existing.clone(), kind: FsChangeKind::Modified }],
        ),
        (
            "rm delete_me.txt".into(),
            vec![FsChange { path: to_delete.clone(), kind: FsChangeKind::Deleted }],
        ),
        (
            "chmod +x script.sh".into(),
            vec![FsChange { path: to_chmod.clone(), kind: FsChangeKind::MetadataChanged }],
        ),
        (
            "mkdir sub".into(),
            vec![FsChange { path: canon_dir.join("sub"), kind: FsChangeKind::Created }],
        ),
        (
            "mv a.txt b.txt".into(),
            vec![
                FsChange { path: move_src.clone(), kind: FsChangeKind::Deleted },
                FsChange { path: canon_dir.join("b.txt"), kind: FsChangeKind::Created },
            ],
        ),
        (
            "rm -rf rebuilt_dir && mkdir rebuilt_dir".into(),
            vec![FsChange { path: opaque_dir.clone(), kind: FsChangeKind::Modified }],
        ),
        (
            format!("echo outside > {}", tmp_target.display()),
            vec![FsChange { path: tmp_target.clone(), kind: FsChangeKind::Created }],
        ),
        (
            "mkdir locked && echo secret > locked/f.txt && chmod 000 locked".into(),
            vec![
                FsChange { path: canon_dir.join("locked"), kind: FsChangeKind::Created },
                FsChange { path: canon_dir.join("locked/f.txt"), kind: FsChangeKind::Created },
            ],
        ),
    ];

    for (cmd, expected) in cases {
        match probe_bash(&json!({ "command": cmd }), dir.path(), &env, None) {
            SandboxProbe::Completed(obs) => {
                assert!(!obs.is_read_only(), "expected writes for {cmd:?}");
                assert_eq!(obs.writes, expected, "cmd={cmd:?}");
            }
            other => panic!("expected Completed for {cmd:?}, got {other:?}"),
        }
    }

    // Host must remain 100% untouched after all 9 write probes.
    assert!(!canon_dir.join("new.txt").exists());
    assert_eq!(fs::read_to_string(&existing).unwrap(), "original\n");
    assert!(to_delete.exists());
    assert_eq!(fs::metadata(&to_chmod).unwrap().permissions().mode() & 0o777, 0o644);
    assert!(!canon_dir.join("sub").exists());
    assert!(move_src.exists() && !canon_dir.join("b.txt").exists());
    assert!(opaque_dir.join("inside.txt").exists());
    assert!(!tmp_target.exists());
    assert!(!canon_dir.join("locked").exists());

    // Headless gate blocks writing command with exact path summary.
    let blocked = execute_tool_with_gate(
        "bash",
        &json!({ "command": "echo blocked > blocked.txt" }),
        dir.path(),
        &env,
        false,
        false,
        None,
        |_| panic!("must not prompt headless"),
    );
    assert!(blocked.is_error);
    assert!(blocked.as_text().contains("Blocked bash:"));
    assert!(blocked.as_text().contains("+ blocked.txt"));
    assert!(!canon_dir.join("blocked.txt").exists());
}

#[test]
fn sandbox_abort_ro_network_and_interactive_approval() {
    let _read_guard = SANDBOX_ENV_LOCK.read().unwrap();
    if !bwrap_available() {
        return;
    }

    let dir = TempDir::new().unwrap();
    let env = sandbox_test_env();

    // 1. RO system path write & network isolation detection
    match probe_bash(&json!({ "command": "touch /etc/chardx_ro_probe_should_fail" }), dir.path(), &env, None) {
        SandboxProbe::Completed(obs) => {
            assert!(obs.ro_write_blocked && !obs.is_read_only());
            assert!(obs.format_summary().contains("Read-only file system"));
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    match probe_bash(&json!({ "command": "exec 3<>/dev/tcp/1.1.1.1/80" }), dir.path(), &env, None) {
        SandboxProbe::Completed(obs) => {
            assert!(obs.network_blocked && !obs.is_read_only());
            assert!(obs.format_summary().contains("network access"));
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    // 2. Abort during probe returns aborted without prompting
    let abort = Arc::new(AtomicBool::new(false));
    let ab_bg = Arc::clone(&abort);
    let ab_thread = thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        ab_bg.store(true, Ordering::Release);
    });
    let aborted = execute_tool_with_gate(
        "bash",
        &json!({ "command": "sleep 10" }),
        dir.path(),
        &env,
        false,
        true,
        Some(&abort),
        |_| panic!("aborted probe must not trigger approval modal"),
    );
    ab_thread.join().unwrap();
    assert!(aborted.is_error && aborted.as_text().contains("Command aborted"));

    // 3. Interactive mode: read-only skips modal; deny leaves host untouched; approve executes on host
    let target = dir.path().join("approved.txt");
    let prompted = Arc::new(AtomicBool::new(false));
    let pf = Arc::clone(&prompted);
    let ro = execute_tool_with_gate(
        "bash",
        &json!({ "command": "echo no-modal-needed" }),
        dir.path(),
        &env,
        false,
        true,
        None,
        move |_| {
            pf.store(true, Ordering::SeqCst);
            true
        },
    );
    assert!(!ro.is_error && ro.as_text().trim() == "no-modal-needed" && !prompted.load(Ordering::SeqCst));

    let captured_prompt = Arc::new(Mutex::new(None));
    let cp = Arc::clone(&captured_prompt);
    let denied = execute_tool_with_gate(
        "bash",
        &json!({ "command": "echo hello > approved.txt" }),
        dir.path(),
        &env,
        false,
        true,
        None,
        move |prompt| {
            *cp.lock().unwrap() = Some(prompt);
            false
        },
    );
    assert!(denied.is_error && denied.as_text() == "User denied bash execution." && !target.exists());
    let prompt = captured_prompt.lock().unwrap().clone().expect("approval prompt");
    assert_eq!(prompt.title, "Approve bash command");
    assert!(prompt.message.contains("$ echo hello > approved.txt") && prompt.message.contains("+ approved.txt"));

    let approved = execute_tool_with_gate(
        "bash",
        &json!({ "command": "echo hello > approved.txt" }),
        dir.path(),
        &env,
        false,
        true,
        None,
        |_| true,
    );
    assert!(!approved.is_error, "{}", approved.as_text());
    assert_eq!(fs::read_to_string(&target).unwrap().trim(), "hello");
}

#[test]
fn headless_agent_loop_auto_allows_readonly_bash_and_blocks_writing_bash() {
    let _read_guard = SANDBOX_ENV_LOCK.read().unwrap();
    if !bwrap_available() {
        return;
    }

    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let forbidden_file =
        Path::new("/tmp").join(format!("chardx-headless-blocked-{}", chardx::util::rand_hex(8)));

    let mut t1 = tok.encode_data("checking via bash");
    t1.push(tok.id_think_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(tok.encode_data(
        "\n<function=bash>\n<parameter=command>\necho SANDBOX_RO_OK && head -n 1 Cargo.toml\n</parameter>\n</function>\n",
    ));
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(tok.encode_data(&format!(
        "\n<function=bash>\n<parameter=command>\necho boom > {}\n</parameter>\n</function>\n",
        forbidden_file.display()
    )));
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_im_end());

    let mut t2 = tok.encode_data("done");
    t2.push(tok.id_think_end());
    t2.extend(tok.encode_data("Sandbox check complete."));
    t2.push(tok.id_im_end());

    let eng = FakeEngine::new(tok.clone(), vec![t1, t2]);
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(eng.clone(), None, tok.clone(), store.clone(), HarnessConfig::default());
    let (http, srv) = spawn_test_server(svc);

    let args = ChatArgs {
        url: format!("http://{}/v1", http.addr),
        model: "qwen4-35b-a3b-compact".into(),
        context_window: 32768,
        max_tokens: 8192,
        thinking: "medium".into(),
        tools: "read,bash,edit,write".into(),
        allow_unconfirmed_writes: false,
        print: Some("run sandboxed bash".into()),
        append_system_prompt: None,
        lease_ttl_s: 60,
        heartbeat_ms: 20000,
    };

    run_headless_print(args, "run sandboxed bash".into()).expect("headless run succeeds");

    assert!(!forbidden_file.exists(), "writing bash leaked to host!");
    let full_decoded = tok.decode(&eng.tokens(), false);
    assert!(full_decoded.contains("SANDBOX_RO_OK"), "missing RO output");
    assert!(full_decoded.contains("[package]"), "missing Cargo.toml output");
    assert!(
        full_decoded.contains("Blocked bash: Sandbox detected 1 filesystem change(s):"),
        "missing blocked writing bash notice"
    );

    srv.stop();
    store.close();
}

// ---------------------------------------------------------------------------
// System-prompt/tools KV+GDN prefix cache & chardx resume tests
// ---------------------------------------------------------------------------

#[test]
fn prefix_cache_miss_hit_invalidation_warmup_and_turn2_resume() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let eng = FakeEngine::new_with_fingerprint(tok.clone(), "model_fp_v1", vec![]);
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(
        eng.clone(),
        None,
        tok.clone(),
        store.clone(),
        HarnessConfig {
            model_id: "qwen4-test".into(),
            ..HarnessConfig::default()
        },
    );
    let (http, srv) = spawn_test_server(svc);

    let tools = json!([
        {"type": "function", "name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
    ]);
    let sys_prompt = "You are a coding assistant in /workspace/project.";

    let mut temps = TempImageFiles::default();
    let (expected_prefix_ids, _) = encode_system_prefix(
        &tok,
        None,
        Some(&json!([{"role": "developer", "content": sys_prompt}])),
        tools.as_array().map(Vec::as_slice),
        "high",
        &mut temps,
    )
    .unwrap();
    let expected_hash = hash_prefix_tokens(&expected_prefix_ids);
    let expected_prefix_len = expected_prefix_ids.len();
    assert!(expected_prefix_len > 100);

    // 1. Fresh session 1 -> Turn 1 is prefix MISS (cached_tokens == 0), saves prefixes/<hash>.{kv,gdn}
    eng.clear_ops();
    let (st, s1_t1) = http.post_json(
        "/v1/responses",
        &json!({
            "model": "qwen4-test",
            "input": [
                {"role": "developer", "content": sys_prompt},
                {"role": "user", "content": "First question"}
            ],
            "tools": tools,
            "reasoning": {"effort": "high"}
        }),
    );
    assert_eq!(st, 200);
    assert_eq!(s1_t1["usage"]["input_tokens_details"]["cached_tokens"], 0);
    let prefix_kv = tmp.path().join("prefixes").join(format!("{expected_hash}.kv"));
    let prefix_gdn = tmp.path().join("prefixes").join(format!("{expected_hash}.gdn"));
    assert!(prefix_kv.exists() && prefix_gdn.exists());
    let prefix_kv_bytes_before = fs::read(&prefix_kv).unwrap();
    let prefix_gdn_bytes_before = fs::read(&prefix_gdn).unwrap();

    // 2. Fresh session 2 (same system prompt + tools + effort, different user message) -> prefix HIT!
    eng.clear_ops();
    let (st, s2_t1) = http.post_json(
        "/v1/responses",
        &json!({
            "model": "qwen4-test",
            "input": [
                {"role": "developer", "content": sys_prompt},
                {"role": "user", "content": "Short ping"}
            ],
            "tools": tools,
            "reasoning": {"effort": "high"}
        }),
    );
    assert_eq!(st, 200);
    let s2_t1_id = s2_t1["id"].as_str().unwrap().to_string();
    assert_eq!(
        s2_t1["usage"]["input_tokens_details"]["cached_tokens"].as_u64(),
        Some(expected_prefix_len as u64)
    );
    let ops = eng.ops();
    assert!(ops.iter().any(|op| matches!(op, FakeOp::KvLoad(n, _) if n.contains(&expected_hash))));
    assert!(ops.iter().any(|op| matches!(op, FakeOp::GdnLoad(n, _) if n.contains(&expected_hash))));
    let prefills: Vec<usize> = ops
        .iter()
        .filter_map(|op| match op {
            FakeOp::Prefill(n) => Some(*n),
            _ => None,
        })
        .collect();
    assert_eq!(prefills.len(), 1);
    assert!(prefills[0] < 40, "expected tiny suffix prefill, got {}", prefills[0]);
    let decoded_s2 = tok.decode(&eng.tokens(), false);
    assert!(decoded_s2.contains(sys_prompt) && decoded_s2.contains("Short ping"));

    // 3. Continuing Turn 2 (hot) + cold-resuming Turn 3 after unrelated session keeps shared prefix immutable.
    eng.clear_ops();
    let (st, s2_t2) = http.post_json(
        "/v1/responses",
        &json!({
            "model": "qwen4-test",
            "previous_response_id": s2_t1_id,
            "input": "Follow up turn 2"
        }),
    );
    assert_eq!(st, 200);
    let s2_t2_id = s2_t2["id"].as_str().unwrap().to_string();
    assert_eq!(s2_t2["usage"]["input_tokens_details"]["cached_tokens"], s2_t1["metadata"]["slot_pos"]);
    assert!(!eng.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));

    // Fresh session 3 with DIFFERENT effort ("low") -> prefix MISS
    eng.clear_ops();
    let (st, s3_t1) = http.post_json(
        "/v1/responses",
        &json!({
            "model": "qwen4-test",
            "input": [
                {"role": "developer", "content": sys_prompt},
                {"role": "user", "content": "Different effort"}
            ],
            "tools": tools,
            "reasoning": {"effort": "low"}
        }),
    );
    assert_eq!(st, 200);
    assert_eq!(s3_t1["usage"]["input_tokens_details"]["cached_tokens"], 0);

    // Cold-resume s2_t2 from disk after s3 overwrote slot 0
    eng.clear_ops();
    let (st, s2_t3) = http.post_json(
        "/v1/responses",
        &json!({
            "model": "qwen4-test",
            "previous_response_id": s2_t2_id,
            "input": "Cold resumed turn 3"
        }),
    );
    assert_eq!(st, 200);
    assert_eq!(s2_t3["usage"]["input_tokens_details"]["cached_tokens"], s2_t2["metadata"]["slot_pos"]);
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::KvLoad(_, _))));
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));
    assert_eq!(fs::read(&prefix_kv).unwrap(), prefix_kv_bytes_before);
    assert_eq!(fs::read(&prefix_gdn).unwrap(), prefix_gdn_bytes_before);

    // 4. POST /v1/responses/warmup -> first warms (cached: false), second is no-op (cached: true),
    //    subsequent Turn 1 hits Hot prefix with ZERO SlotReset/KvLoad/GdnLoad/prefix-prefill.
    let warm_prompt = "Brand new warm system prompt for zero-prefill turn 1.";
    let warm_body = json!({
        "model": "qwen4-test",
        "input": [{"role": "developer", "content": warm_prompt}],
        "tools": tools,
        "reasoning": {"effort": "high"}
    });
    let (st, w1) = http.post_json("/v1/responses/warmup", &warm_body);
    assert_eq!(st, 200);
    assert_eq!(w1["status"], "warm");
    assert_eq!(w1["cached"], false);
    let warm_prefix_tokens = w1["prefix_tokens"].as_u64().unwrap();
    assert!(warm_prefix_tokens > 100);

    eng.clear_ops();
    let (st, w2) = http.post_json("/v1/responses/warmup", &warm_body);
    assert_eq!(st, 200);
    assert_eq!(w2["cached"], true);
    assert!(eng.ops().is_empty());

    eng.clear_ops();
    let (st, hot_t1) = http.post_json(
        "/v1/responses",
        &json!({
            "model": "qwen4-test",
            "input": [
                {"role": "developer", "content": warm_prompt},
                {"role": "user", "content": "Hi"}
            ],
            "tools": tools,
            "reasoning": {"effort": "high"}
        }),
    );
    assert_eq!(st, 200);
    assert_eq!(hot_t1["usage"]["input_tokens_details"]["cached_tokens"].as_u64(), Some(warm_prefix_tokens));
    let hot_ops = eng.ops();
    assert!(!hot_ops.iter().any(|op| matches!(op, FakeOp::SlotReset(_) | FakeOp::KvLoad(_, _) | FakeOp::GdnLoad(_, _))));
    let hot_prefills: Vec<usize> = hot_ops
        .iter()
        .filter_map(|op| match op {
            FakeOp::Prefill(n) => Some(*n),
            _ => None,
        })
        .collect();
    assert_eq!(hot_prefills.len(), 1);
    assert!(hot_prefills[0] < 30);

    srv.stop();
    store.close();

    // 5. Changing model_fingerprint purges stale prefix files on StateStore open.
    let eng_v2 = FakeEngine::new_with_fingerprint(tok, "model_fp_v2", vec![]);
    let store_v2 = StateStore::new(tmp.path(), eng_v2, 1.0, 4096).unwrap();
    assert!(!prefix_kv.exists() && !prefix_gdn.exists());
    store_v2.close();
}

#[test]
fn warmup_skips_cleanly_when_engine_not_loaded() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let spawns = Arc::new(Mutex::new(0usize));
    let sp_c = Arc::clone(&spawns);
    let tok_c = tok.clone();

    let mut cfg = EngineLaunchConfig::new("mock", "/nonexistent/m.strata");
    cfg.max_ctx = Some(8192);
    let mgr = EngineManager::new(
        cfg,
        EngineManagerOptions {
            ram_headroom_mib: 1500,
            required_ram_mib: 17000,
            engine_factory: Some(Arc::new(move |_, _| {
                *sp_c.lock().unwrap() += 1;
                Ok(FakeEngine::new_with_fingerprint(tok_c.clone(), "fp", vec![]) as Arc<dyn EngineClient>)
            })),
            meminfo_reader: Some(Arc::new(|| {
                HashMap::from([
                    ("MemTotal".into(), 27698),
                    ("MemAvailable".into(), 1000),
                    ("SwapFree".into(), 0),
                ])
            })),
            ..EngineManagerOptions::default()
        },
    )
    .unwrap();

    let store = Arc::new(StateStore::new(tmp.path(), mgr.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(mgr.clone(), Some(mgr.clone()), tok, store.clone(), HarnessConfig::default());
    let (http, srv) = spawn_test_server(svc);

    let (st, body) = http.post_json(
        "/v1/responses/warmup",
        &json!({"input": [{"role": "developer", "content": "sys"}]}),
    );
    assert_eq!(st, 200);
    assert_eq!(body["status"], "skipped");
    assert_eq!(body["reason"], "engine_not_loaded");
    assert_eq!(*spawns.lock().unwrap(), 0);

    srv.stop();
    mgr.shutdown();
    store.close();
}

#[test]
fn session_persistence_and_resume_roundtrip_cached_and_evicted_replay() {
    let tmp = TempDir::new().unwrap();
    let sessions_dir = tmp.path().join("sessions");
    let cache_dir = tmp.path().join("cache");
    let cwd1 = tmp.path().join("workspace_one");
    let cwd2 = tmp.path().join("workspace_two");
    fs::create_dir_all(&cwd1).unwrap();
    fs::create_dir_all(&cwd2).unwrap();

    let tok = Qwen4Tokenizer::mini_byte();
    let tools = vec![json!({"type": "function", "name": "read", "parameters": {"type": "object"}})];
    let sys_prompt = "You are chardx working in workspace_one.";

    let eng1 = FakeEngine::new_with_fingerprint(tok.clone(), "resume_fp", vec![]);
    let store1 = Arc::new(StateStore::new(&cache_dir, eng1.clone(), 1.0, 4096).unwrap());
    let svc1 = ResponsesService::new(
        eng1.clone(),
        None,
        tok.clone(),
        store1.clone(),
        HarnessConfig {
            model_id: "qwen4-test".into(),
            ..HarnessConfig::default()
        },
    );
    let (http1, srv1) = spawn_test_server(svc1);
    let client1 = DaemonClient::new(&format!("http://{}/v1", http1.addr)).unwrap();

    let mut sess = SessionState::new(
        "qwen4-test".into(),
        8192,
        1024,
        "high".into(),
        sys_prompt.into(),
        tools.clone(),
    );
    let warm_res = client1.warmup_prefix(&sess.build_warmup_payload()).unwrap();
    assert_eq!(warm_res["status"], "warm");
    let warm_prefix_tokens = warm_res["prefix_tokens"].as_u64().unwrap();

    eng1.clear_ops();
    sess.entries.push(SessionEntry::User { text: "Explain state store".into() });
    let payload1 = sess.build_request_payload(None);
    let (tx, rx) = mpsc::channel();
    client1.stream_response(&payload1, tx, &CancelToken::new()).unwrap();
    let (mut r1_id, mut r1_cached, mut r1_text) = (None, 0u64, String::new());
    for ev in rx {
        match ev {
            ResponseStreamEvent::TextDelta(d) => r1_text.push_str(&d),
            ResponseStreamEvent::Completed(resp) => {
                r1_id = resp["id"].as_str().map(str::to_string);
                r1_cached = resp["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
            }
            _ => {}
        }
    }
    let r1_id = r1_id.expect("r1 response_id");
    assert_eq!(r1_cached, warm_prefix_tokens);
    assert!(!eng1.ops().iter().any(|op| matches!(op, FakeOp::KvLoad(_, _))));

    sess.entries.push(SessionEntry::Assistant {
        response_id: Some(r1_id.clone()),
        reasoning: "plan".into(),
        text: r1_text,
        tool_calls: vec![],
        stop_reason: "completed".into(),
    });

    let saved_main = sess.to_saved(&cwd1, &["read".into()], 1000);
    let mut saved_old = saved_main.clone();
    saved_old.session_id = "11111111-1111-4111-8111-111111111111".into();
    saved_old.updated_at = saved_main.updated_at.saturating_sub(500);
    saved_old.title = "Older cwd1 session".into();
    let mut saved_other = saved_main.clone();
    saved_other.session_id = "22222222-2222-4222-8222-222222222222".into();
    saved_other.cwd = cwd2.to_string_lossy().into_owned();
    saved_other.updated_at = saved_main.updated_at.saturating_add(100);
    saved_other.title = "Session in cwd2".into();

    save_session(&sessions_dir, &saved_old).unwrap();
    save_session(&sessions_dir, &saved_main).unwrap();
    save_session(&sessions_dir, &saved_other).unwrap();

    let cwd1_list = list_sessions(&sessions_dir, Some(&cwd1));
    assert_eq!(cwd1_list.len(), 2);
    assert_eq!(cwd1_list[0].session_id, saved_main.session_id);
    assert_eq!(list_sessions(&sessions_dir, None).len(), 3);
    let reloaded = load_session(&sessions_dir, &saved_main.session_id[..8]).unwrap();
    assert_eq!(reloaded.latest_response_id.as_deref(), Some(r1_id.as_str()));

    // Simulate daemon restart on same cache_dir -> HEAD returns true -> cold-loads KV+GDN!
    srv1.stop();
    store1.close();

    let eng2 = FakeEngine::new_with_fingerprint(tok.clone(), "resume_fp", vec![]);
    let store2 = Arc::new(StateStore::new(&cache_dir, eng2.clone(), 1.0, 4096).unwrap());
    let svc2 = ResponsesService::new(
        eng2.clone(),
        None,
        tok,
        store2.clone(),
        HarnessConfig {
            model_id: "qwen4-test".into(),
            ..HarnessConfig::default()
        },
    );
    let (http2, srv2) = spawn_test_server(svc2);
    let client2 = DaemonClient::new(&format!("http://{}/v1", http2.addr)).unwrap();

    let mut resumed = SessionState::from_saved(
        reloaded,
        "qwen4-test",
        8192,
        1024,
        sys_prompt.into(),
        tools,
    );
    assert_eq!(resumed.latest_response_id(), Some(r1_id.as_str()));
    assert!(client2.head_response_resumable(&r1_id));

    resumed.entries.push(SessionEntry::User { text: "Continue after restart".into() });
    let delta_payload = resumed.build_request_payload(Some(&r1_id));
    let (tx2, rx2) = mpsc::channel();
    client2.stream_response(&delta_payload, tx2, &CancelToken::new()).unwrap();
    let mut r2 = Value::Null;
    for ev in rx2 {
        if let ResponseStreamEvent::Completed(resp) = ev {
            r2 = resp;
        }
    }
    let r2_id = r2["id"].as_str().unwrap().to_string();
    assert!(r2["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap() > warm_prefix_tokens);
    assert!(eng2.ops().iter().any(|op| matches!(op, FakeOp::KvLoad(_, _))));
    assert!(eng2.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));

    // Delete responses -> HEAD returns false -> graceful full replay STILL hits system prefix cache!
    assert_eq!(http2.delete_json(&format!("/v1/responses/{r2_id}")).0, 200);
    assert_eq!(http2.delete_json(&format!("/v1/responses/{r1_id}")).0, 200);
    assert!(!client2.head_response_resumable(&r2_id));

    resumed.entries.push(SessionEntry::Assistant {
        response_id: Some(r2_id),
        reasoning: "plan".into(),
        text: "ok".into(),
        tool_calls: vec![],
        stop_reason: "completed".into(),
    });
    resumed.entries.push(SessionEntry::User { text: "After eviction".into() });

    eng2.clear_ops();
    let replay_payload = resumed.build_request_payload(None);
    let (tx3, rx3) = mpsc::channel();
    client2.stream_response(&replay_payload, tx3, &CancelToken::new()).unwrap();
    let mut r3 = Value::Null;
    for ev in rx3 {
        if let ResponseStreamEvent::Completed(resp) = ev {
            r3 = resp;
        }
    }
    assert_eq!(r3["usage"]["input_tokens_details"]["cached_tokens"].as_u64(), Some(warm_prefix_tokens));
    assert!(eng2.ops().iter().any(|op| matches!(op, FakeOp::KvLoad(_, _))));
    assert!(eng2.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));

    srv2.stop();
    store2.close();
}

#[test]
fn prefix_cache_respects_lru_disk_quota_and_cli_parses_resume() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let eng = FakeEngine::new_with_fingerprint(tok, "quota_fp", vec![]);
    let store = StateStore::new(tmp.path(), eng.clone(), 0.0001, 4096).unwrap();
    store.set_max_cache_bytes_for_test(6_000);

    let h1 = hash_prefix_tokens(&[1, 2, 3, 4]);
    let h2 = hash_prefix_tokens(&[5, 6, 7, 8]);

    assert_eq!(store.warmup_prefix_slot(&h1).unwrap(), None);
    eng.prefill(0, &[1, 2, 3, 4], &[], None, None).unwrap();
    store.save_prefix_checkpoint(&h1, 4, false).unwrap();
    assert!(tmp.path().join("prefixes").join(format!("{h1}.kv")).exists());

    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(store.warmup_prefix_slot(&h2).unwrap(), None);
    eng.prefill(0, &[5, 6, 7, 8], &[], None, None).unwrap();
    store.save_prefix_checkpoint(&h2, 4, true).unwrap();

    assert!(store.disk_usage_bytes() <= 6_000);
    assert!(!tmp.path().join("prefixes").join(format!("{h1}.kv")).exists());
    assert!(tmp.path().join("prefixes").join(format!("{h2}.kv")).exists());
    store.close();

    // CLI parsing for `chardx resume`
    let cli = Cli::try_parse_from(["chardx", "resume", "--all", "--last", "--thinking", "high"]).unwrap();
    match cli.command {
        Some(Commands::Resume(r)) => {
            assert!(r.all && r.last && r.session.is_none() && r.chat.thinking == "high");
        }
        other => panic!("expected Commands::Resume, got {other:?}"),
    }
    let cli_id = Cli::try_parse_from(["chardx", "resume", "a1b2c3d4"]).unwrap();
    assert!(matches!(cli_id.command, Some(Commands::Resume(r)) if r.session.as_deref() == Some("a1b2c3d4")));

    // Daemon CLI omits engine-dictated defaults unless overridden and rejects legacy static MTP flags
    let d_cli = Cli::try_parse_from([
        "chardx",
        "daemon",
        "--model",
        "/m.strata",
        "--tokenizer",
        "/tok.json",
        "--mtp",
        "/mtp.strata",
    ])
    .unwrap();
    match d_cli.command {
        Some(Commands::Daemon(d)) => {
            assert!(d.ple_io.is_none() && d.embed_io.is_none() && d.pool_mib.is_none());
            assert!(d.kv.is_none() && d.max_ctx.is_none() && d.chunk.is_none());
            assert!(d.lookup.is_none() && d.mtp_tree_override().is_none() && d.mtp_max_n.is_none());
            assert!(d.mtp_expert_model.is_none() && d.mtp_screen_override().is_none());
        }
        other => panic!("expected Commands::Daemon, got {other:?}"),
    }
    for legacy in [
        ["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--spec", "3"],
        ["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--mtp-conf", "0.50"],
        ["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--lookup-max-t", "8"],
    ] {
        assert!(Cli::try_parse_from(legacy).is_err(), "legacy flag should be rejected: {legacy:?}");
    }
}

#[test]
fn phase_dependent_sampling_defaults_overrides_and_think_detection() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let eng = FakeEngine::new(tok.clone(), vec![]);
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(
        eng.clone(),
        None,
        tok.clone(),
        store,
        HarnessConfig::default(),
    );
    let (http, srv_handle) = spawn_test_server(svc);

    // 1. Thinking ON (default effort=high, no explicit temperature):
    //    temp=1.0, top_p=0.95, top_k=20, post_temp=0.3, dynamic think IDs, in_think=true
    let (st, _) = http.post_json(
        "/v1/responses",
        &json!({ "input": "plan this", "stream": false }),
    );
    assert_eq!(st, 200);

    // 2. Thinking OFF via reasoning.effort="off": temp=0.7, top_p=0.80, top_k=20, no post_temp
    let (st, _) = http.post_json(
        "/v1/responses",
        &json!({
            "input": "quick answer",
            "reasoning": { "effort": "off" },
            "stream": false
        }),
    );
    assert_eq!(st, 200);

    // 3. Thinking OFF via thinking=false: temp=0.7, top_p=0.80, top_k=20, no post_temp
    let (st, _) = http.post_json(
        "/v1/responses",
        &json!({
            "input": "quick answer 2",
            "thinking": false,
            "stream": false
        }),
    );
    assert_eq!(st, 200);

    // 4. Explicit caller temperature override (thinking ON): forward untouched & disable post_temp
    let (st, _) = http.post_json(
        "/v1/responses",
        &json!({
            "input": "deterministic",
            "temperature": 0.4,
            "stream": false
        }),
    );
    assert_eq!(st, 200);

    // 5. Explicit caller top_p with thinking OFF preserves temp=0.7 default and uses caller top_p
    let (st, _) = http.post_json(
        "/v1/responses",
        &json!({
            "input": "custom top_p",
            "reasoning": { "effort": "none" },
            "top_p": 0.9,
            "stream": false
        }),
    );
    assert_eq!(st, 200);

    srv_handle.stop();

    let opts = eng.decode_opts();
    assert_eq!(opts.len(), 5);

    // Case 1: Thinking ON phase switching
    assert!((opts[0].temperature - 1.0).abs() < 1e-9);
    assert!((opts[0].top_p - 0.95).abs() < 1e-9);
    assert_eq!(opts[0].top_k, 20);
    assert_eq!(opts[0].post_temp, Some(0.3));
    assert_eq!(opts[0].think_start_id, Some(tok.id_think_start()));
    assert_eq!(opts[0].think_end_id, Some(tok.id_think_end()));
    assert!(opts[0].in_think);
    let wire_on = format_decode_cmd(0, 64, &opts[0]);
    assert!(wire_on.contains("post_temp=0.300000"));
    assert!(wire_on.contains(&format!("think_start_id={}", tok.id_think_start())));
    assert!(wire_on.contains(&format!("think_end_id={}", tok.id_think_end())));
    assert!(wire_on.contains("in_think=1"));

    // Case 2 & 3: Thinking OFF (effort=off & thinking=false)
    for o in [&opts[1], &opts[2]] {
        assert!((o.temperature - 0.7).abs() < 1e-9);
        assert!((o.top_p - 0.80).abs() < 1e-9);
        assert_eq!(o.top_k, 20);
        assert_eq!(o.post_temp, None);
        assert_eq!(o.think_start_id, None);
        assert_eq!(o.think_end_id, None);
        assert!(!o.in_think);
        let wire_off = format_decode_cmd(0, 64, o);
        assert!(!wire_off.contains("post_temp="));
    }

    // Case 4: Explicit caller temperature override disables phase switching
    assert!((opts[3].temperature - 0.4).abs() < 1e-9);
    assert!((opts[3].top_p - 0.95).abs() < 1e-9);
    assert_eq!(opts[3].post_temp, None);
    assert!(!opts[3].in_think);
    assert!(!format_decode_cmd(0, 64, &opts[3]).contains("post_temp="));

    // Case 5: Thinking OFF + caller top_p override
    assert!((opts[4].temperature - 0.7).abs() < 1e-9);
    assert!((opts[4].top_p - 0.9).abs() < 1e-9);
    assert_eq!(opts[4].post_temp, None);

    // 6. Open-<think> prompt detection & absent-token tokenizer fallback
    let (ts, te) = (tok.id_think_start(), tok.id_think_end());
    assert!(prompt_ends_in_think(&[1, 2, ts], ts, te));
    assert!(prompt_ends_in_think(&[1, ts, 10, te, 20, ts, 11], ts, te));
    assert!(!prompt_ends_in_think(&[1, ts, 10, te], ts, te));
    assert!(!prompt_ends_in_think(&[1, ts, 10, te, 20], ts, te));
    assert!(!prompt_ends_in_think(&[1, 2, 3], ts, te));

    let cfg = HarnessConfig::default();
    let req_default = SamplingRequestParams::default();
    let no_open = resolve_decode_options(&cfg, "high", &req_default, Some((ts, te)), &[1, 2, 3]);
    assert_eq!(no_open.post_temp, Some(0.3));
    assert!(!no_open.in_think);
    assert!(format_decode_cmd(0, 64, &no_open).contains("in_think=0"));

    let missing_toks = resolve_decode_options(&cfg, "high", &req_default, None, &[1, 2, ts]);
    assert!((missing_toks.temperature - 1.0).abs() < 1e-9);
    assert_eq!(missing_toks.post_temp, None);
    assert_eq!(missing_toks.think_start_id, None);
    assert!(!missing_toks.in_think);
}

#[test]
fn cancelled_turn_is_not_committed_and_writes_no_gdn() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let mut script = tok.encode_data("partial thought");
    script.push(tok.id_think_end());
    script.extend(tok.encode_data("partial reply"));
    script.push(tok.id_im_end());

    let eng = FakeEngine::new(tok.clone(), vec![script]);
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(eng.clone(), None, tok, store.clone(), HarnessConfig::default());

    let abort = Arc::new(AtomicBool::new(false));
    let abort_cb = Arc::clone(&abort);
    let mut on_sse = move |ev: &str, _data: Value| {
        if ev == "response.reasoning_summary_text.delta" {
            // Cancel mid-decode after first streamed reasoning token.
            abort_cb.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let res = svc
        .create_response(
            &json!({"model": "qwen4-test", "input": "hello", "store": true}),
            Some(&mut on_sse),
            Some(&abort),
        )
        .unwrap();
    let rid = res["id"].as_str().unwrap();
    assert_eq!(res["status"], "incomplete");
    assert_eq!(res["incomplete_details"]["reason"], "cancelled");
    assert!(!store.is_resumable(rid));
    assert!(store.hot_response_id().is_none());
    assert!(!eng.ops().iter().any(|op| matches!(op, FakeOp::GdnSave(n, _) if n.contains(rid))));
    store.close();
}

#[test]
fn vision_ram_gate_returns_507_on_images_and_allows_force_vision_override() {
    struct ImageTrackingEngine {
        inner: Arc<FakeEngine>,
        prefill_images: Mutex<Vec<Vec<String>>>,
    }

    impl EngineClient for ImageTrackingEngine {
        fn info(&self) -> EngineInfo {
            self.inner.info()
        }
        fn model_fingerprint(&self) -> &str {
            self.inner.model_fingerprint()
        }
        fn prefill(
            &self,
            slot: usize,
            ids: &[u32],
            images: &[String],
            on_progress: Option<&mut dyn FnMut(PrefillProgress)>,
            abort: Option<&Arc<AtomicBool>>,
        ) -> Result<PrefillResult, EngineError> {
            self.prefill_images.lock().unwrap().push(images.to_vec());
            self.inner.prefill(slot, ids, images, on_progress, abort)
        }
        fn decode(
            &self,
            slot: usize,
            max_new: usize,
            opts: &DecodeOptions,
            on_token: Option<&mut dyn FnMut(u32)>,
            abort: Option<&Arc<AtomicBool>>,
        ) -> Result<DecodeResult, EngineError> {
            self.inner.decode(slot, max_new, opts, on_token, abort)
        }
        fn slot_reset(&self, slot: usize) -> Result<(), EngineError> {
            self.inner.slot_reset(slot)
        }
        fn gdn_save(&self, slot: usize, path: &Path) -> Result<(), EngineError> {
            self.inner.gdn_save(slot, path)
        }
        fn gdn_load(&self, slot: usize, path: &Path) -> Result<(), EngineError> {
            self.inner.gdn_load(slot, path)
        }
        fn kv_save(&self, slot: usize, path: &Path, from_page: usize) -> Result<usize, EngineError> {
            self.inner.kv_save(slot, path, from_page)
        }
        fn kv_load(&self, slot: usize, path: &Path, pages: isize) -> Result<(), EngineError> {
            self.inner.kv_load(slot, path, pages)
        }
        fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
            self.inner.mem_stats()
        }
        fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
            self.inner.vision_status()
        }
        fn close(&self) {
            self.inner.close();
        }
    }

    let tmp = TempDir::new().unwrap();
    let vision_file = tmp.path().join("Qwen4-35B-A3B-Vision.strata");
    fs::File::create(&vision_file)
        .unwrap()
        .set_len(893_190_144)
        .unwrap();

    let tok = Qwen4Tokenizer::mini_byte();
    let tracker = Arc::new(ImageTrackingEngine {
        inner: FakeEngine::new(tok.clone(), vec![]),
        prefill_images: Mutex::new(Vec::new()),
    });
    let tracker_f = Arc::clone(&tracker);
    let avail_mib = Arc::new(Mutex::new(20_000u64));
    let avail_r = Arc::clone(&avail_mib);

    let mut cfg = EngineLaunchConfig::new("fake", "/nonexistent/model.strata");
    cfg.vision_path = Some(vision_file);

    // Default ram_headroom_mib == 512 -> Vision threshold = 851 + 41 + 512 = 1404 MiB
    let mgr = EngineManager::new(
        cfg,
        EngineManagerOptions {
            required_ram_mib: 15_155,
            engine_factory: Some(Arc::new(move |_, _| {
                Ok(Arc::clone(&tracker_f) as Arc<dyn EngineClient>)
            })),
            meminfo_reader: Some(Arc::new(move || {
                HashMap::from([
                    ("MemTotal".to_string(), 27_698u64),
                    ("MemAvailable".to_string(), *avail_r.lock().unwrap()),
                    ("SwapFree".to_string(), 0u64),
                ])
            })),
            ..EngineManagerOptions::default()
        },
    )
    .unwrap();
    assert_eq!(mgr.ram_headroom_mib, 512);
    mgr.ensure_loaded(false, "test_init").unwrap();

    let store = Arc::new(StateStore::new(tmp.path(), mgr.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(
        mgr.clone(),
        Some(mgr.clone()),
        tok,
        store.clone(),
        HarnessConfig {
            model_id: "qwen4-test".into(),
            ..HarnessConfig::default()
        },
    );
    let (http, srv) = spawn_test_server(svc);
    let client = DaemonClient::new(&format!("http://{}/v1", http.addr)).unwrap();

    // Drop available RAM below Vision threshold (1404 MiB): 900 MiB free -> 504 MiB shortfall
    *avail_mib.lock().unwrap() = 900;

    // 1. Text-only request still succeeds (no images -> Vision gate bypassed)
    let (st, text_resp) = http.post_json(
        "/v1/responses",
        &json!({ "model": "qwen4-test", "input": "hello text only", "stream": false }),
    );
    assert_eq!(st, 200);
    let prev_id = text_resp["id"].as_str().unwrap().to_string();
    let prefills_after_text = tracker.prefill_images.lock().unwrap().len();

    // Minimal valid 1x1 PNG data URL
    let png_b64 = chardx::util::base64_encode(b"\x89PNG\r\n\x1a\nFAKEPNG");
    let img_url = format!("data:image/png;base64,{png_b64}");

    // 2. Non-streaming user image request -> HTTP 507 insufficient_memory (scope: vision)
    let (st, err_body) = http.post_json(
        "/v1/responses",
        &json!({
            "model": "qwen4-test",
            "input": [{
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "describe" },
                    { "type": "input_image", "image_url": img_url }
                ]
            }],
            "stream": false
        }),
    );
    assert_eq!(st, 507);
    assert_eq!(err_body["error"]["code"], "insufficient_memory");
    assert_eq!(err_body["error"]["scope"], "vision");
    assert_eq!(err_body["error"]["memory"]["required_mib"], 892);
    assert_eq!(err_body["error"]["memory"]["headroom_mib"], 512);
    assert_eq!(err_body["error"]["memory"]["threshold_mib"], 1404);
    assert_eq!(err_body["error"]["memory"]["shortfall_mib"], 504);
    assert_eq!(
        tracker.prefill_images.lock().unwrap().len(),
        prefills_after_text,
        "engine.prefill must not be invoked when Vision RAM gate fails"
    );

    // 3. Streaming continuation turn with `read` tool `input_image` -> 507 plumbed via DaemonClient
    let tool_img_payload = json!({
        "model": "qwen4-test",
        "previous_response_id": prev_id,
        "input": [{
            "type": "function_call_output",
            "call_id": "call_read_img",
            "output": [
                { "type": "input_text", "text": "Read image file [image/png]" },
                { "type": "input_image", "image_url": img_url }
            ]
        }],
        "stream": true
    });
    let (tx, _rx) = mpsc::channel();
    match client.stream_response(&tool_img_payload, tx, &CancelToken::new()) {
        Err(LeaseError::InsufficientMemory {
            check,
            for_vision: true,
            ..
        }) => {
            assert_eq!(check.shortfall_mib, 504);
            assert_eq!(check.threshold_mib, 1404);
        }
        other => panic!("expected InsufficientMemory(for_vision=true), got {other:?}"),
    }
    assert_eq!(
        tracker.prefill_images.lock().unwrap().len(),
        prefills_after_text,
        "engine.prefill must not be invoked on streaming Vision 507"
    );

    // 4. Retrying that exact request with `force_vision: true` succeeds and passes image to prefill!
    let mut forced_payload = tool_img_payload.clone();
    forced_payload
        .as_object_mut()
        .unwrap()
        .insert("force_vision".into(), json!(true));
    let (tx2, rx2) = mpsc::channel();
    client
        .stream_response(&forced_payload, tx2, &CancelToken::new())
        .expect("force_vision: true must override Vision RAM gate");
    let mut saw_completed = false;
    for ev in rx2 {
        if matches!(ev, ResponseStreamEvent::Completed(_)) {
            saw_completed = true;
        }
    }
    assert!(saw_completed);
    let recorded = tracker.prefill_images.lock().unwrap();
    assert_eq!(recorded.len(), prefills_after_text + 1);
    assert_eq!(recorded.last().unwrap().len(), 1);

    srv.stop();
    mgr.shutdown();
    store.close();
}

#[test]
fn http_server_edge_cases_chunked_100_continue_percent_ids_and_sse_disconnect_cancel() {
    struct SlowCancelEngine {
        tok: Qwen4Tokenizer,
        cancelled: Arc<AtomicBool>,
    }

    impl EngineClient for SlowCancelEngine {
        fn info(&self) -> EngineInfo {
            EngineInfo {
                max_ctx: 4096,
                kv_pages: 64,
                spec: "off".into(),
                images: false,
                model: "slow".into(),
            }
        }
        fn model_fingerprint(&self) -> &str {
            "slowfp"
        }
        fn prefill(
            &self,
            _slot: usize,
            ids: &[u32],
            _images: &[String],
            _on_progress: Option<&mut dyn FnMut(PrefillProgress)>,
            _abort: Option<&Arc<AtomicBool>>,
        ) -> Result<PrefillResult, EngineError> {
            Ok(PrefillResult {
                pos: ids.len(),
                ms: 1.0,
                tps: 1000.0,
            })
        }
        fn decode(
            &self,
            _slot: usize,
            _max_new: usize,
            _opts: &DecodeOptions,
            on_token: Option<&mut dyn FnMut(u32)>,
            abort: Option<&Arc<AtomicBool>>,
        ) -> Result<DecodeResult, EngineError> {
            let mut toks = Vec::new();
            let first = self.tok.encode_data("h")[0];
            toks.push(first);
            if let Some(cb) = on_token {
                cb(first);
            }
            // Wait idly (simulating slow decode / long reasoning) until client disconnects & server sets abort
            let dl = Instant::now() + Duration::from_secs(5);
            while Instant::now() < dl {
                if abort.is_some_and(|a| a.load(Ordering::Acquire)) {
                    self.cancelled.store(true, Ordering::Release);
                    return Ok(DecodeResult {
                        tokens: toks,
                        finish_reason: "cancel".into(),
                        decode_ms: 10.0,
                        tps: 10.0,
                    });
                }
                thread::sleep(Duration::from_millis(10));
            }
            toks.push(self.tok.id_im_end());
            Ok(DecodeResult {
                tokens: toks,
                finish_reason: "stop".into(),
                decode_ms: 5000.0,
                tps: 1.0,
            })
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
            Ok(1)
        }
        fn kv_load(&self, _: usize, _: &Path, _: isize) -> Result<(), EngineError> {
            Ok(())
        }
        fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
            Ok(HashMap::new())
        }
        fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
            Ok(HashMap::new())
        }
        fn close(&self) {}
    }

    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let eng = FakeEngine::new(tok.clone(), vec![]);
    let mut cfg = EngineLaunchConfig::new("fake", "/nonexistent/m.strata");
    cfg.max_ctx = Some(4096);
    let eng_f = eng.clone();
    let mgr = EngineManager::new(
        cfg,
        EngineManagerOptions {
            required_ram_mib: 100,
            ram_headroom_mib: 512,
            engine_factory: Some(Arc::new(move |_, _| {
                Ok(eng_f.clone() as Arc<dyn EngineClient>)
            })),
            meminfo_reader: Some(Arc::new(|| {
                HashMap::from([("MemTotal".into(), 16384), ("MemAvailable".into(), 16384)])
            })),
            ..EngineManagerOptions::default()
        },
    )
    .unwrap();
    let store = Arc::new(StateStore::new(tmp.path(), mgr.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(
        mgr.clone(),
        Some(mgr.clone()),
        tok.clone(),
        store.clone(),
        HarnessConfig::default(),
    );
    let (http, srv) = spawn_test_server(svc);
    let addr = http.addr.clone();

    // 1. Chunked POST /v1/responses with extension + trailer
    let json_payload = r#"{"input":"chunked ok","stream":false}"#;
    let raw_chunked = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x};ext=1\r\n{}\r\n0\r\nX-End: yes\r\n\r\n",
        json_payload.len(),
        json_payload
    );
    let mut s = TcpStream::connect(&addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s.write_all(raw_chunked.as_bytes()).unwrap();
    let mut resp_bytes = Vec::new();
    let _ = s.read_to_end(&mut resp_bytes);
    let resp_str = String::from_utf8_lossy(&resp_bytes);
    assert!(resp_str.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp_str}");
    assert!(resp_str.contains("\"status\":\"completed\""), "got: {resp_str}");

    // 2. Percent-encoded lease client_id with `/` and space (`client/a b`)
    let client_id = "client/a b";
    let (st, lease_st) = http.post_json(
        "/v1/engine/leases",
        &json!({ "client_id": client_id, "ttl_s": 60, "load": true }),
    );
    assert_eq!(st, 200);
    assert_eq!(lease_st["active_leases"], 1);
    let enc_id = chardx::util::percent_encode_segment(client_id);
    let (st, rel_st) = http.delete_json(&format!("/v1/engine/leases/{enc_id}?immediate=1"));
    assert_eq!(st, 200);
    assert_eq!(rel_st["active_leases"], 0);
    assert_eq!(rel_st["loaded"], false);

    // 3. HEAD /health has non-zero Content-Length header and empty body
    let mut hs = TcpStream::connect(&addr).unwrap();
    hs.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    hs.write_all(format!("HEAD /health HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes())
        .unwrap();
    let mut hbuf = Vec::new();
    let _ = hs.read_to_end(&mut hbuf);
    let hstr = String::from_utf8_lossy(&hbuf);
    let (head_hdr, head_body) = hstr.split_once("\r\n\r\n").unwrap();
    assert!(head_hdr.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(head_hdr.contains("Content-Length: "));
    assert!(head_body.is_empty());

    srv.stop();
    mgr.shutdown();
    store.close();

    // 4. End-to-end SSE instant CancelToken abort + idle server cancel detection on SlowCancelEngine
    let tmp2 = TempDir::new().unwrap();
    let engine_cancelled = Arc::new(AtomicBool::new(false));
    let slow_eng: Arc<dyn EngineClient> = Arc::new(SlowCancelEngine {
        tok: tok.clone(),
        cancelled: Arc::clone(&engine_cancelled),
    });
    let store2 = Arc::new(StateStore::new(tmp2.path(), slow_eng.clone(), 1.0, 4096).unwrap());
    let svc2 = ResponsesService::new(slow_eng, None, tok, store2.clone(), HarnessConfig::default());
    let (http2, srv2) = spawn_test_server(svc2);
    let client2 = DaemonClient::new(&format!("http://{}/v1", http2.addr)).unwrap();

    let cancel = CancelToken::new();
    let cancel_cb = cancel.clone();
    let t0 = Instant::now();
    let saw_created = Arc::new(AtomicBool::new(false));
    let saw_created_cb = Arc::clone(&saw_created);
    client2
        .stream_response_with(
            &json!({ "input": "hang until aborted", "stream": true }),
            &cancel,
            move |ev| {
                if matches!(ev, ResponseStreamEvent::Created(_)) {
                    saw_created_cb.store(true, Ordering::Release);
                }
                if matches!(ev, ResponseStreamEvent::ReasoningDelta(_)) {
                    // Abort stream via CancelToken from another thread while reader is idle!
                    let c = cancel_cb.clone();
                    thread::spawn(move || {
                        thread::sleep(Duration::from_millis(20));
                        c.cancel();
                    });
                }
                true
            },
        )
        .expect("cancelled stream must return Ok(()) cleanly");
    assert!(saw_created.load(Ordering::Acquire));
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "CancelToken abort took {:?}",
        t0.elapsed()
    );

    let wait_dl = Instant::now() + Duration::from_secs(2);
    while !engine_cancelled.load(Ordering::Acquire) && Instant::now() < wait_dl {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        engine_cancelled.load(Ordering::Acquire),
        "server did not cancel slow decode after client disconnected"
    );

    srv2.stop();
    store2.close();
}

#[test]
fn bash_timeout_and_abort_kill_entire_process_group() {
    let dir = TempDir::new().unwrap();
    let env = sandbox_test_env();

    let check_pid_dead = |pid: i32| {
        let dl = Instant::now() + Duration::from_secs(1);
        while Instant::now() < dl {
            let rc = unsafe { libc::kill(pid, 0) };
            if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                return true;
            }
            thread::sleep(Duration::from_millis(15));
        }
        false
    };

    // 1. Timeout kills both shell and spawned child process group
    let pid_file1 = dir.path().join("child1.pid");
    let cmd1 = format!("sleep 30 & echo $! > {} && wait", pid_file1.display());
    let t0 = Instant::now();
    let res1 = execute_tool(
        "bash",
        &json!({ "command": cmd1, "timeout": 0.2 }),
        dir.path(),
        &env,
        None,
    );
    assert!(res1.is_error && res1.as_text().contains("timed out"), "{}", res1.as_text());
    assert!(t0.elapsed() < Duration::from_secs(2));
    if let Ok(raw) = fs::read_to_string(&pid_file1)
        && let Ok(pid) = raw.trim().parse::<i32>()
    {
        assert!(check_pid_dead(pid), "timed-out grandchild pid {pid} survived SIGKILL!");
    }

    // 2. Abort kills both shell and spawned child process group
    let pid_file2 = dir.path().join("child2.pid");
    let cmd2 = format!("sleep 30 & echo $! > {} && wait", pid_file2.display());
    let abort = Arc::new(AtomicBool::new(false));
    let ab_bg = Arc::clone(&abort);
    let ab_t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(150));
        ab_bg.store(true, Ordering::Release);
    });
    let t1 = Instant::now();
    let res2 = execute_tool(
        "bash",
        &json!({ "command": cmd2 }),
        dir.path(),
        &env,
        Some(&abort),
    );
    ab_t.join().unwrap();
    assert!(res2.is_error && res2.as_text().contains("Command aborted"), "{}", res2.as_text());
    assert!(t1.elapsed() < Duration::from_secs(2));
    if let Ok(raw) = fs::read_to_string(&pid_file2)
        && let Ok(pid) = raw.trim().parse::<i32>()
    {
        assert!(check_pid_dead(pid), "aborted grandchild pid {pid} survived SIGKILL!");
    }
}
