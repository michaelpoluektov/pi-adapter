use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;

use chardx::engine::{
    DecodeOptions, DecodeResult, EngineClient, EngineError, EngineInfo, EngineLaunchConfig,
    LoadProgressUpdate, LoadResult, PrefillProgress, PrefillResult, SaveResult,
};
use chardx::manager::{EngineManager, EngineManagerOptions};
use chardx::responses_api::{HarnessConfig, ResponsesService};
use chardx::server::build_router;
use chardx::state_store::{CommitParams, StateStore, StoreError};
use chardx::tokenizer::Qwen4Tokenizer;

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
}

struct FakeEngine {
    tok: Qwen4Tokenizer,
    info: EngineInfo,
    fingerprint: String,
    state: Mutex<FakeState>,
}

impl FakeEngine {
    fn new(tok: Qwen4Tokenizer, scripts: Vec<Vec<u32>>) -> Arc<Self> {
        Arc::new(Self {
            tok,
            info: EngineInfo {
                max_ctx: 8192,
                kv_pages: 128,
                chunk: 1024,
                vocab: 248320,
                spec: "mtp".to_string(),
                images: true,
                model: "fake".to_string(),
                raw_info: HashMap::new(),
            },
            fingerprint: "fakehash01234567".to_string(),
            state: Mutex::new(FakeState {
                pos: 0,
                tokens: Vec::new(),
                reply_scripts: scripts.into_iter().collect(),
                ops: Vec::new(),
            }),
        })
    }

    fn ops(&self) -> Vec<FakeOp> {
        self.state.lock().unwrap().ops.clone()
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
                ms: 1.0,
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
        _opts: &DecodeOptions,
        mut on_token: Option<&mut dyn FnMut(u32)>,
        _abort: Option<&Arc<AtomicBool>>,
    ) -> Result<DecodeResult, EngineError> {
        let mut st = self.state.lock().unwrap();
        let script = st.reply_scripts.pop_front().unwrap_or_else(|| {
            let mut v = self.tok.encode_data("plan");
            v.push(self.tok.id_think_end());
            v.extend(self.tok.encode_data("ok"));
            v.push(self.tok.id_im_end());
            v
        });
        let emitted: Vec<u32> = script.into_iter().take(max_new).collect();
        st.ops.push(FakeOp::Decode(emitted.len()));
        for &tid in &emitted {
            st.tokens.push(tid);
            if let Some(cb) = on_token.as_deref_mut() {
                cb(tid);
            }
        }
        st.pos = st.tokens.len();
        let reason = if emitted.last().copied() == Some(self.tok.id_im_end()) {
            "stop"
        } else {
            "length"
        };
        Ok(DecodeResult {
            made: emitted.len(),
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

    fn slot_truncate(&self, _slot: usize, new_pos: usize) -> Result<usize, EngineError> {
        let mut st = self.state.lock().unwrap();
        st.tokens.truncate(new_pos);
        st.pos = st.tokens.len();
        Ok(0)
    }

    fn gdn_save(&self, _slot: usize, path: &Path) -> Result<SaveResult, EngineError> {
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
        Ok(SaveResult {
            bytes_written: payload.len() as u64,
            ms: 1.0,
            pages_written: 0,
            total_pages: 0,
        })
    }

    fn gdn_load(&self, _slot: usize, path: &Path) -> Result<LoadResult, EngineError> {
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
        Ok(LoadResult {
            pos,
            ms: 1.0,
            pages_loaded: 0,
        })
    }

    fn kv_save(&self, _slot: usize, path: &Path, from_page: usize) -> Result<SaveResult, EngineError> {
        let mut st = self.state.lock().unwrap();
        let total_pages = st.pos.div_ceil(64).max(1);
        let written = total_pages.saturating_sub(from_page);
        let buf = vec![b'K'; total_pages * 4096];
        std::fs::write(path, &buf).map_err(|e| EngineError::generic(e.to_string()))?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        st.ops.push(FakeOp::KvSave(name, from_page, total_pages));
        Ok(SaveResult {
            bytes_written: (written * 4096) as u64,
            ms: 1.0,
            pages_written: written,
            total_pages,
        })
    }

    fn kv_load(&self, _slot: usize, path: &Path, pages: isize) -> Result<LoadResult, EngineError> {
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
        Ok(LoadResult {
            pos: loaded * 64,
            ms: 1.0,
            pages_loaded: loaded,
        })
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

async fn spawn_test_server(svc: Arc<ResponsesService>) -> (String, tokio::task::JoinHandle<()>) {
    let app = build_router(svc);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

fn parse_sse(raw: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut cur_ev = String::new();
    for line in raw.lines() {
        if let Some(ev) = line.strip_prefix("event: ") {
            cur_ev = ev.trim().to_string();
        } else if let Some(data) = line.strip_prefix("data: ")
            && let Ok(v) = serde_json::from_str::<Value>(data) {
                out.push((cur_ev.clone(), v));
            }
    }
    out
}

#[tokio::test]
async fn stateful_tool_loop_rewind_fork_and_metrics() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();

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
        tok,
        store.clone(),
        HarnessConfig {
            model_id: "qwen4-test".to_string(),
            ..HarnessConfig::default()
        },
    );
    let (base, srv_handle) = spawn_test_server(svc).await;
    let client = reqwest::Client::new();

    // Chat completions must be rejected (404)
    let r = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 404);

    // Turn 1 (SSE): reasoning + tool_call + chardx.metrics -> stays hot (no GDN_SAVE)
    let r = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "qwen4-test",
            "instructions": "You are pi.",
            "input": "list files",
            "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let body_txt = r.text().await.unwrap();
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
    assert!(!eng.ops().iter().any(|op| matches!(op, FakeOp::GdnSave(_, _))));

    // Turn 2 (hot continuation with function_call_output): zero GDN_LOAD, flushes on user end_turn
    let call_id = r1["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|it| it["type"] == "function_call")
        .unwrap()["call_id"]
        .as_str()
        .unwrap();
    let r2: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "qwen4-test",
            "previous_response_id": r1_id,
            "input": [{"type": "function_call_output", "call_id": call_id, "output": "README.md\n"}],
            "stream": false
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let r2_id = r2["id"].as_str().unwrap().to_string();
    assert!(r2["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0);
    assert!(!eng.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::GdnSave(n, _) if n.contains(&r2_id))));

    // Turn 3 (start unrelated session to reset slot 0, then cold-resume r2 from disk)
    let r_other = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "qwen4-test", "input": "unrelated"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_other.status(), 200);

    eng.clear_ops();
    let r3: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "qwen4-test", "previous_response_id": r2_id, "input": "now explain"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        r3["usage"]["input_tokens_details"]["cached_tokens"],
        r2["metadata"]["slot_pos"]
    );
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::KvLoad(_, _))));
    assert!(eng.ops().iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));

    // HEAD /v1/responses/{id} -> 200 for resumable, 404 for unknown
    let st_ok = client
        .head(format!("{base}/v1/responses/{r2_id}"))
        .send()
        .await
        .unwrap()
        .status();
    let st_miss = client
        .head(format!("{base}/v1/responses/resp_does_not_exist"))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(st_ok, 200);
    assert_eq!(st_miss, 404);

    srv_handle.abort();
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
    store.close();
}

#[tokio::test]
async fn engine_leases_ram_preflight_load_progress_and_unload_resume() {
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

    let cfg = EngineLaunchConfig {
        engine_bin: "fake".to_string(),
        model_path: PathBuf::from("/nonexistent/model.strata"),
        ple_path: None,
        ple_io: "direct".to_string(),
        embed_io: "disk".to_string(),
        mtp_path: None,
        vision_path: None,
        pool_mib: 18432,
        kv_format: "int8".to_string(),
        max_ctx: 8192,
        chunk: 1024,
        spec: 3,
        mtp_conf: 0.50,
        lookup: 4,
        lookup_max_t: 8,
        extra_args: vec![],
        env: HashMap::new(),
    };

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
    let (base, srv_handle) = spawn_test_server(svc).await;
    let client = reqwest::Client::new();

    // 1. Lazy start: not loaded yet, /health works with 0 spawns
    let h: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(h["engine_loaded"], false);
    assert_eq!(spawned.lock().unwrap().len(), 0);

    // 2. Low RAM -> HTTP 507 with exact shortfall
    let resp = client
        .post(format!("{base}/v1/engine/leases"))
        .json(&json!({"client_id": "pi-1", "ttl_s": 60, "load": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 507);
    let err: Value = resp.json().await.unwrap();
    assert_eq!(err["error"]["code"], "insufficient_memory");
    assert_eq!(err["error"]["details"]["shortfall_mib"], 6500);
    assert_eq!(spawned.lock().unwrap().len(), 0);

    // 3. Free RAM -> Retry succeeds & spawns engine once with load_progress == 100%
    *avail_mib.lock().unwrap() = 20000;
    let body: Value = client
        .post(format!("{base}/v1/engine/leases"))
        .json(&json!({"client_id": "pi-1", "ttl_s": 60, "load": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["loaded"], true);
    assert_eq!(body["active_leases"], 1);
    assert_eq!(body["load_progress"]["state"], "ready");
    assert_eq!(body["load_progress"]["percent"], 100.0);
    assert_eq!(spawned.lock().unwrap().len(), 1);

    // Second client shares loaded engine (refcount = 2)
    let body: Value = client
        .post(format!("{base}/v1/engine/leases"))
        .json(&json!({"client_id": "pi-2", "ttl_s": 60, "load": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["active_leases"], 2);
    assert_eq!(spawned.lock().unwrap().len(), 1);

    // Run a turn so there is saved state on disk
    let r1: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "qwen4-test", "input": "hello"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let r1_id = r1["id"].as_str().unwrap().to_string();

    // Release pi-1 -> still loaded
    let body: Value = client
        .delete(format!("{base}/v1/engine/leases/pi-1"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["active_leases"], 1);
    assert_eq!(body["loaded"], true);

    // Release pi-2 -> watchdog unloads after 0.15s grace
    let _ = client
        .delete(format!("{base}/v1/engine/leases/pi-2"))
        .send()
        .await
        .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while mgr.is_loaded() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    assert!(!mgr.is_loaded());

    // Heartbeat-only renewal (`load: false`) after unload must NOT reload
    let body: Value = client
        .post(format!("{base}/v1/engine/leases"))
        .json(&json!({"client_id": "pi-1", "ttl_s": 60, "load": false}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["loaded"], false);
    assert_eq!(spawned.lock().unwrap().len(), 1);

    // Force load under low RAM succeeds
    *avail_mib.lock().unwrap() = 12000;
    let body: Value = client
        .post(format!("{base}/v1/engine/leases"))
        .json(&json!({"client_id": "pi-3", "ttl_s": 60, "load": true, "force": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["loaded"], true);
    assert_eq!(spawned.lock().unwrap().len(), 2);

    // Resume r1 from disk into the new engine instance!
    let r2: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "qwen4-test", "previous_response_id": r1_id, "input": "follow up"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(r2["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0);
    let last_ops = spawned.lock().unwrap().last().unwrap().ops();
    assert!(last_ops.iter().any(|op| matches!(op, FakeOp::GdnLoad(_, _))));

    // Manual POST /v1/engine/unload unloads immediately and clears leases
    let body: Value = client
        .post(format!("{base}/v1/engine/unload"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["unloaded"], true);
    assert_eq!(body["status"]["loaded"], false);
    assert_eq!(body["status"]["active_leases"], 0);

    srv_handle.abort();
    mgr.shutdown();
    store.close();
}

#[test]
fn subprocess_engine_parses_load_progress_and_stdio_ipc() {
    use std::os::unix::fs::PermissionsExt;
    use chardx::engine::SubprocessEngine;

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

    let cfg = EngineLaunchConfig {
        engine_bin: script_path.to_string_lossy().into_owned(),
        model_path: tmp.path().join("dummy.strata"),
        ple_path: None,
        ple_io: "direct".into(),
        embed_io: "disk".into(),
        mtp_path: None,
        vision_path: None,
        pool_mib: 18432,
        kv_format: "int8".into(),
        max_ctx: 4096,
        chunk: 512,
        spec: 3,
        mtp_conf: 0.50,
        lookup: 4,
        lookup_max_t: 8,
        extra_args: vec![],
        env: HashMap::new(),
    };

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
    assert!(recorded.iter().any(|(s, d, t, e)| s == "experts" && *d == 900 && *t == 1000 && *e));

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

#[tokio::test]
async fn daemon_enforces_max_tool_output_tokens_on_delta_turns() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();

    let mut t1 = tok.encode_data("reading");
    t1.push(tok.id_think_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(tok.encode_data("\n<function=bash>\n<parameter=command>\ncat big.log\n</parameter>\n</function>\n"));
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_im_end());

    let mut t2 = tok.encode_data("summarizing");
    t2.push(tok.id_think_end());
    t2.extend(tok.encode_data("Saw capped output."));
    t2.push(tok.id_im_end());

    let eng = FakeEngine::new(tok.clone(), vec![t1, t2]);
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let cap = 320usize;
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
    let (base, srv_handle) = spawn_test_server(svc).await;
    let client = reqwest::Client::new();

    // /health advertises configured max_tool_output_tokens
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["max_tool_output_tokens"].as_u64(), Some(cap as u64));

    // Turn 1: triggers tool call
    let r1: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "qwen4-test",
            "input": "dump big.log",
            "stream": false
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let r1_id = r1["id"].as_str().unwrap().to_string();
    let call_id = r1["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|it| it["type"] == "function_call")
        .unwrap()["call_id"]
        .as_str()
        .unwrap()
        .to_string();
    eng.clear_ops();

    // Turn 2: feed a 4,000-byte (4,000 mini_byte token) tool output -> daemon caps <= 320 tokens
    let mut big_out = String::new();
    for i in 1..=100 {
        big_out.push_str(&format!("ROW_{i:03}: 0123456789abcdef0123456789abcdef\n"));
    }
    big_out.push_str("EXIT_CODE=1");

    let r2: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "qwen4-test",
            "previous_response_id": r1_id,
            "input": [{ "type": "function_call_output", "call_id": call_id, "output": big_out }],
            "stream": false
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r2["status"], "completed");

    // Delta prefill must be capped strictly near `cap` (not 4,000+)!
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

    srv_handle.abort();
    store.close();
}
