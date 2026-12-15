use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use clap::Parser;
use http::{Method, Request, header};
use http_body_util::{BodyExt, Full};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::{TcpListener, TcpStream};

use chardx::client::{DaemonClient, ResponseStreamEvent};
use chardx::config::{Cli, Commands};
use chardx::engine::{
    DecodeOptions, DecodeResult, EngineClient, EngineError, EngineInfo, EngineLaunchConfig,
    PrefillProgress, PrefillResult,
};
use chardx::manager::{EngineManager, EngineManagerOptions};
use chardx::qwen4_format::{
    DEFAULT_MAX_TOOL_OUTPUT_TOKENS, TempImageFiles, encode_full_prompt, encode_full_prompt_split,
    encode_system_prefix,
};
use chardx::responses_api::{HarnessConfig, ResponsesService};
use chardx::server::build_router;
use chardx::state_store::{StateStore, hash_prefix_tokens};
use chardx::tokenizer::Qwen4Tokenizer;
use chardx::tui::session::{SessionEntry, SessionState};
use chardx::tui::session_store::{list_sessions, load_session, save_session};

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum MockOp {
    Prefill(usize),
    Decode(usize),
    SlotReset(usize),
    GdnSave(String, usize),
    GdnLoad(String, usize),
    KvSave(String, usize, usize),
    KvLoad(String, usize),
}

struct MockState {
    pos: usize,
    tokens: Vec<u32>,
    reply_scripts: VecDeque<Vec<u32>>,
    ops: Vec<MockOp>,
}

struct MockEngine {
    tok: Qwen4Tokenizer,
    info: EngineInfo,
    fingerprint: String,
    state: Mutex<MockState>,
}

impl MockEngine {
    fn new(tok: Qwen4Tokenizer, fingerprint: &str, scripts: Vec<Vec<u32>>) -> Arc<Self> {
        Arc::new(Self {
            tok,
            info: EngineInfo {
                max_ctx: 8192,
                kv_pages: 128,
                spec: "mtp".to_string(),
                images: true,
                model: "mock".to_string(),
            },
            fingerprint: fingerprint.to_string(),
            state: Mutex::new(MockState {
                pos: 0,
                tokens: Vec::new(),
                reply_scripts: scripts.into_iter().collect(),
                ops: Vec::new(),
            }),
        })
    }

    fn ops(&self) -> Vec<MockOp> {
        self.state.lock().unwrap().ops.clone()
    }

    fn clear_ops(&self) {
        self.state.lock().unwrap().ops.clear();
    }

    fn tokens(&self) -> Vec<u32> {
        self.state.lock().unwrap().tokens.clone()
    }
}

impl EngineClient for MockEngine {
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
        st.ops.push(MockOp::Prefill(ids.len()));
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
        st.ops.push(MockOp::Decode(emitted.len()));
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
            tokens: emitted,
            finish_reason: reason.to_string(),
            decode_ms: 10.0,
            tps: 50.0,
        })
    }

    fn slot_reset(&self, slot: usize) -> Result<(), EngineError> {
        let mut st = self.state.lock().unwrap();
        st.ops.push(MockOp::SlotReset(slot));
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
        st.ops.push(MockOp::GdnSave(name, pos));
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
        st.ops.push(MockOp::GdnLoad(name, pos));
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
        st.ops.push(MockOp::KvSave(name, from_page, total_pages));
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
        self.state.lock().unwrap().ops.push(MockOp::KvLoad(name, loaded));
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

struct TestHttp {
    addr: String,
}

impl TestHttp {
    async fn send(&self, method: Method, path: &str, body: Option<&Value>) -> (u16, String) {
        let stream = TcpStream::connect(&self.addr).await.unwrap();
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .unwrap();
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let mut b = Request::builder()
            .method(&method)
            .uri(path)
            .header(header::HOST, &self.addr)
            .header(header::CONNECTION, "close");
        let bytes = if let Some(val) = body {
            b = b.header(header::CONTENT_TYPE, "application/json");
            Bytes::from(serde_json::to_vec(val).unwrap())
        } else {
            Bytes::new()
        };
        let resp = sender.send_request(b.body(Full::new(bytes)).unwrap()).await.unwrap();
        let status = resp.status().as_u16();
        if method == Method::HEAD {
            return (status, String::new());
        }
        let raw = resp.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&raw).into_owned())
    }

    async fn post_json(&self, path: &str, body: &Value) -> (u16, Value) {
        let (st, txt) = self.send(Method::POST, path, Some(body)).await;
        (st, serde_json::from_str(&txt).unwrap_or(Value::Null))
    }

    async fn delete_json(&self, path: &str) -> (u16, Value) {
        let (st, txt) = self.send(Method::DELETE, path, None).await;
        (st, serde_json::from_str(&txt).unwrap_or(Value::Null))
    }
}

async fn spawn_test_server(svc: Arc<ResponsesService>) -> (TestHttp, tokio::task::JoinHandle<()>) {
    let app = build_router(svc);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (TestHttp { addr }, handle)
}

#[test]
fn prompt_split_matches_full_encoding_byte_identically() {
    let tok = Qwen4Tokenizer::mini_byte();
    let tools = vec![
        json!({"type": "function", "name": "read", "parameters": {"type": "object"}}),
        json!({"type": "function", "name": "bash", "parameters": {"type": "object"}}),
    ];
    let input = json!([
        {"role": "developer", "content": "System prompt A"},
        {"role": "user", "content": "User prompt B"}
    ]);
    let mut t1 = TempImageFiles::default();
    let mut t2 = TempImageFiles::default();
    let mut t3 = TempImageFiles::default();

    let full = encode_full_prompt(
        &tok,
        Some("Extra instructions"),
        Some(&input),
        Some(&tools),
        "high",
        &mut t1,
        DEFAULT_MAX_TOOL_OUTPUT_TOKENS,
    )
    .unwrap();
    let split = encode_full_prompt_split(
        &tok,
        Some("Extra instructions"),
        Some(&input),
        Some(&tools),
        "high",
        &mut t2,
        DEFAULT_MAX_TOOL_OUTPUT_TOKENS,
    )
    .unwrap();
    let (sys_ids, _) = encode_system_prefix(
        &tok,
        Some("Extra instructions"),
        Some(&input),
        Some(&tools),
        "high",
        &mut t3,
    )
    .unwrap();

    let mut rejoined = split.prefix_token_ids.clone();
    rejoined.extend_from_slice(&split.suffix_token_ids);
    assert_eq!(rejoined, full.token_ids);
    assert_eq!(sys_ids, split.prefix_token_ids);
}

#[tokio::test]
async fn prefix_cache_miss_hit_invalidation_warmup_and_turn2_resume() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let eng = MockEngine::new(tok.clone(), "model_fp_v1", vec![]);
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
    let (http, srv) = spawn_test_server(svc).await;

    let tools = json!([
        {"type": "function", "name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
    ]);
    let sys_prompt = "You are a coding assistant in /workspace/project.";

    // Expected prefix length and hash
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
    let (st, s1_t1) = http
        .post_json(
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
        )
        .await;
    assert_eq!(st, 200);
    assert_eq!(s1_t1["usage"]["input_tokens_details"]["cached_tokens"], 0);
    let prefix_kv = tmp.path().join("prefixes").join(format!("{expected_hash}.kv"));
    let prefix_gdn = tmp.path().join("prefixes").join(format!("{expected_hash}.gdn"));
    assert!(prefix_kv.exists(), "missing cached prefix kv file");
    assert!(prefix_gdn.exists(), "missing cached prefix gdn file");
    let prefix_kv_bytes_before = std::fs::read(&prefix_kv).unwrap();
    let prefix_gdn_bytes_before = std::fs::read(&prefix_gdn).unwrap();

    // 2. Fresh session 2 (same system prompt + tools + effort, different user message) -> prefix HIT!
    eng.clear_ops();
    let (st, s2_t1) = http
        .post_json(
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
        )
        .await;
    assert_eq!(st, 200);
    let s2_t1_id = s2_t1["id"].as_str().unwrap().to_string();
    assert_eq!(
        s2_t1["usage"]["input_tokens_details"]["cached_tokens"].as_u64(),
        Some(expected_prefix_len as u64)
    );
    let ops = eng.ops();
    assert!(ops.iter().any(|op| matches!(op, MockOp::KvLoad(n, _) if n.contains(&expected_hash))));
    assert!(ops.iter().any(|op| matches!(op, MockOp::GdnLoad(n, _) if n.contains(&expected_hash))));
    let prefills: Vec<usize> = ops
        .iter()
        .filter_map(|op| match op {
            MockOp::Prefill(n) => Some(*n),
            _ => None,
        })
        .collect();
    assert_eq!(prefills.len(), 1, "expected single suffix-only prefill: {ops:?}");
    assert!(
        prefills[0] < 40,
        "expected tiny suffix prefill (<40 tokens), got {}",
        prefills[0]
    );
    // Verify engine slot contains the exact full token stream (prefix + suffix + decode)
    let decoded_s2 = tok.decode(&eng.tokens(), false);
    assert!(decoded_s2.contains(sys_prompt));
    assert!(decoded_s2.contains("Short ping"));

    // 3. Continuing Turn 2 with previous_response_id (hot) AND cold-resuming after unrelated turn
    //    must work cleanly without mutating prefixes/<hash>.{kv,gdn}!
    eng.clear_ops();
    let (st, s2_t2) = http
        .post_json(
            "/v1/responses",
            &json!({
                "model": "qwen4-test",
                "previous_response_id": s2_t1_id,
                "input": "Follow up turn 2"
            }),
        )
        .await;
    assert_eq!(st, 200);
    let s2_t2_id = s2_t2["id"].as_str().unwrap().to_string();
    assert_eq!(
        s2_t2["usage"]["input_tokens_details"]["cached_tokens"],
        s2_t1["metadata"]["slot_pos"]
    );
    assert!(!eng.ops().iter().any(|op| matches!(op, MockOp::GdnLoad(_, _))));

    // Fresh session 3 with DIFFERENT effort ("low") -> prefix MISS, creates a second prefix entry
    eng.clear_ops();
    let (st, s3_t1) = http
        .post_json(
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
        )
        .await;
    assert_eq!(st, 200);
    assert_eq!(s3_t1["usage"]["input_tokens_details"]["cached_tokens"], 0);

    // Cold-resume s2_t2 from disk after s3 overwrote slot 0
    eng.clear_ops();
    let (st, s2_t3) = http
        .post_json(
            "/v1/responses",
            &json!({
                "model": "qwen4-test",
                "previous_response_id": s2_t2_id,
                "input": "Cold resumed turn 3"
            }),
        )
        .await;
    assert_eq!(st, 200);
    assert_eq!(
        s2_t3["usage"]["input_tokens_details"]["cached_tokens"],
        s2_t2["metadata"]["slot_pos"]
    );
    assert!(eng.ops().iter().any(|op| matches!(op, MockOp::KvLoad(_, _))));
    assert!(eng.ops().iter().any(|op| matches!(op, MockOp::GdnLoad(_, _))));

    // Shared prefix files MUST be completely untouched!
    assert_eq!(std::fs::read(&prefix_kv).unwrap(), prefix_kv_bytes_before);
    assert_eq!(std::fs::read(&prefix_gdn).unwrap(), prefix_gdn_bytes_before);

    // 4. POST /v1/responses/warmup -> first call warms new prefix (cached: false),
    //    second call sees it already hot (cached: true), and subsequent Turn 1 hits Hot
    //    with ZERO KvLoad, ZERO GdnLoad, ZERO SlotReset, and ZERO prefix prefill!
    let warm_prompt = "Brand new warm system prompt for zero-prefill turn 1.";
    let warm_body = json!({
        "model": "qwen4-test",
        "input": [{"role": "developer", "content": warm_prompt}],
        "tools": tools,
        "reasoning": {"effort": "high"}
    });

    let (st, w1) = http.post_json("/v1/responses/warmup", &warm_body).await;
    assert_eq!(st, 200);
    assert_eq!(w1["status"], "warm");
    assert_eq!(w1["cached"], false);
    let warm_prefix_tokens = w1["prefix_tokens"].as_u64().unwrap();
    assert!(warm_prefix_tokens > 100);

    eng.clear_ops();
    let (st, w2) = http.post_json("/v1/responses/warmup", &warm_body).await;
    assert_eq!(st, 200);
    assert_eq!(w2["status"], "warm");
    assert_eq!(w2["cached"], true);
    assert_eq!(w2["prefix_tokens"].as_u64(), Some(warm_prefix_tokens));
    assert!(eng.ops().is_empty(), "second warmup should do zero engine ops: {:?}", eng.ops());

    eng.clear_ops();
    let (st, hot_t1) = http
        .post_json(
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
        )
        .await;
    assert_eq!(st, 200);
    assert_eq!(
        hot_t1["usage"]["input_tokens_details"]["cached_tokens"].as_u64(),
        Some(warm_prefix_tokens)
    );
    let hot_ops = eng.ops();
    assert!(!hot_ops.iter().any(|op| matches!(op, MockOp::SlotReset(_))), "unexpected SlotReset: {hot_ops:?}");
    assert!(!hot_ops.iter().any(|op| matches!(op, MockOp::KvLoad(_, _))), "unexpected KvLoad: {hot_ops:?}");
    assert!(!hot_ops.iter().any(|op| matches!(op, MockOp::GdnLoad(_, _))), "unexpected GdnLoad: {hot_ops:?}");
    let hot_prefills: Vec<usize> = hot_ops
        .iter()
        .filter_map(|op| match op {
            MockOp::Prefill(n) => Some(*n),
            _ => None,
        })
        .collect();
    assert_eq!(hot_prefills.len(), 1);
    assert!(hot_prefills[0] < 30, "expected tiny suffix prefill, got {}", hot_prefills[0]);

    srv.abort();
    store.close();

    // 5. Re-opening StateStore with a DIFFERENT model_fingerprint purges stale prefix files!
    let eng_v2 = MockEngine::new(tok, "model_fp_v2", vec![]);
    let store_v2 = StateStore::new(tmp.path(), eng_v2, 1.0, 4096).unwrap();
    assert!(!prefix_kv.exists(), "stale prefix kv should be purged on model change");
    assert!(!prefix_gdn.exists(), "stale prefix gdn should be purged on model change");
    store_v2.close();
}

#[tokio::test]
async fn warmup_skips_cleanly_when_engine_not_loaded() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let spawns = Arc::new(Mutex::new(0usize));
    let sp_c = Arc::clone(&spawns);
    let tok_c = tok.clone();

    let cfg = EngineLaunchConfig {
        engine_bin: "mock".into(),
        model_path: PathBuf::from("/nonexistent/m.strata"),
        ple_path: None,
        ple_io: "direct".into(),
        embed_io: "disk".into(),
        mtp_path: None,
        vision_path: None,
        pool_mib: 18432,
        kv_format: "int8".into(),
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
            engine_factory: Some(Arc::new(move |_, _| {
                *sp_c.lock().unwrap() += 1;
                Ok(MockEngine::new(tok_c.clone(), "fp", vec![]) as Arc<dyn EngineClient>)
            })),
            meminfo_reader: Some(Arc::new(|| {
                HashMap::from([
                    ("MemTotal".into(), 27698),
                    ("MemAvailable".into(), 1000), // intentionally too low!
                    ("SwapFree".into(), 0),
                ])
            })),
            ..EngineManagerOptions::default()
        },
    )
    .unwrap();

    let store = Arc::new(StateStore::new(tmp.path(), mgr.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(mgr.clone(), Some(mgr.clone()), tok, store.clone(), HarnessConfig::default());
    let (http, srv) = spawn_test_server(svc).await;

    let (st, body) = http
        .post_json(
            "/v1/responses/warmup",
            &json!({"input": [{"role": "developer", "content": "sys"}]}),
        )
        .await;
    assert_eq!(st, 200);
    assert_eq!(body["status"], "skipped");
    assert_eq!(body["reason"], "engine_not_loaded");
    assert_eq!(*spawns.lock().unwrap(), 0, "warmup must never trigger model load");

    srv.abort();
    mgr.shutdown();
    store.close();
}

#[tokio::test]
async fn session_persistence_and_resume_roundtrip_cached_and_evicted_replay() {
    let tmp = TempDir::new().unwrap();
    let sessions_dir = tmp.path().join("sessions");
    let cache_dir = tmp.path().join("cache");
    let cwd1 = tmp.path().join("workspace_one");
    let cwd2 = tmp.path().join("workspace_two");
    std::fs::create_dir_all(&cwd1).unwrap();
    std::fs::create_dir_all(&cwd2).unwrap();

    let tok = Qwen4Tokenizer::mini_byte();
    let tools = vec![json!({"type": "function", "name": "read", "parameters": {"type": "object"}})];
    let sys_prompt = "You are chardx working in workspace_one.";

    // Start daemon instance 1
    let eng1 = MockEngine::new(tok.clone(), "resume_fp", vec![]);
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
    let (http1, srv1) = spawn_test_server(svc1).await;
    let client1 = DaemonClient::new(&format!("http://{}/v1", http1.addr)).unwrap();

    // Client warmup via SessionState::build_warmup_payload -> warms prefix in slot 0
    let mut sess = SessionState::new(
        "qwen4-test".into(),
        8192,
        1024,
        "high".into(),
        sys_prompt.into(),
        tools.clone(),
    );
    let warm_res = client1
        .warmup_prefix(&sess.build_warmup_payload())
        .await
        .expect("warmup succeeds");
    assert_eq!(warm_res["status"], "warm");
    assert_eq!(warm_res["cached"], false);
    let warm_prefix_tokens = warm_res["prefix_tokens"].as_u64().unwrap();

    // Send Turn 1 through DaemonClient (must hit HOT warmed prefix!)
    eng1.clear_ops();
    sess.entries.push(SessionEntry::User {
        text: "Explain state store".into(),
    });
    let payload1 = sess.build_request_payload(None);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    client1
        .stream_response(&payload1, tx, Arc::new(AtomicBool::new(false)))
        .await
        .unwrap();
    let mut r1_id = None;
    let mut r1_cached = 0u64;
    let mut r1_text = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            ResponseStreamEvent::TextDelta(d) => r1_text.push_str(&d),
            ResponseStreamEvent::Completed(resp) => {
                r1_id = resp["id"].as_str().map(str::to_string);
                r1_cached = resp["usage"]["input_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or(0);
            }
            _ => {}
        }
    }
    let r1_id = r1_id.expect("r1 response_id");
    assert_eq!(r1_cached, warm_prefix_tokens, "Turn 1 should hit warmed hot prefix");
    assert!(!eng1.ops().iter().any(|op| matches!(op, MockOp::KvLoad(_, _))));

    sess.entries.push(SessionEntry::Assistant {
        response_id: Some(r1_id.clone()),
        reasoning: "plan".into(),
        text: r1_text,
        tool_calls: vec![],
        stop_reason: "completed".into(),
    });

    // Persist session 1 in cwd1, plus an older session in cwd1 and another in cwd2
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

    // Verify list_sessions filtering & newest-first sorting + prefix lookup
    let cwd1_list = list_sessions(&sessions_dir, Some(&cwd1));
    assert_eq!(cwd1_list.len(), 2);
    assert_eq!(cwd1_list[0].session_id, saved_main.session_id);
    assert_eq!(cwd1_list[1].session_id, saved_old.session_id);

    let all_list = list_sessions(&sessions_dir, None);
    assert_eq!(all_list.len(), 3);
    assert_eq!(all_list[0].session_id, saved_other.session_id);

    let prefix = &saved_main.session_id[..8];
    let reloaded = load_session(&sessions_dir, prefix).unwrap();
    assert_eq!(reloaded.session_id, saved_main.session_id);
    assert_eq!(reloaded.latest_response_id.as_deref(), Some(r1_id.as_str()));

    // Simulate daemon restart / engine unload + reload (brand-new engine + StateStore on same cache_dir!)
    srv1.abort();
    store1.close();

    let eng2 = MockEngine::new(tok.clone(), "resume_fp", vec![]);
    let store2 = Arc::new(StateStore::new(&cache_dir, eng2.clone(), 1.0, 4096).unwrap());
    let svc2 = ResponsesService::new(
        eng2.clone(),
        None,
        tok.clone(),
        store2.clone(),
        HarnessConfig {
            model_id: "qwen4-test".into(),
            ..HarnessConfig::default()
        },
    );
    let (http2, srv2) = spawn_test_server(svc2).await;
    let client2 = DaemonClient::new(&format!("http://{}/v1", http2.addr)).unwrap();

    // Resume from disk via SessionState::from_saved -> HEAD probe returns true -> cold-loads KV+GDN!
    let mut resumed = SessionState::from_saved(
        reloaded.clone(),
        "qwen4-test",
        8192,
        1024,
        sys_prompt.into(),
        tools.clone(),
    );
    assert_eq!(resumed.latest_response_id(), Some(r1_id.as_str()));
    assert!(client2.head_response_resumable(&r1_id).await);

    resumed.entries.push(SessionEntry::User {
        text: "Continue after restart".into(),
    });
    let delta_payload = resumed.build_request_payload(Some(&r1_id));
    assert_eq!(delta_payload["previous_response_id"], r1_id);
    assert_eq!(delta_payload["input"].as_array().unwrap().len(), 1);

    let (tx2, mut rx2) = tokio::sync::mpsc::unbounded_channel();
    client2
        .stream_response(&delta_payload, tx2, Arc::new(AtomicBool::new(false)))
        .await
        .unwrap();
    let mut r2 = Value::Null;
    while let Some(ev) = rx2.recv().await {
        if let ResponseStreamEvent::Completed(resp) = ev {
            r2 = resp;
        }
    }
    let r2_id = r2["id"].as_str().expect("r2 response_id").to_string();
    assert!(
        r2["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            > warm_prefix_tokens
    );
    assert!(eng2.ops().iter().any(|op| matches!(op, MockOp::KvLoad(_, _))));
    assert!(eng2.ops().iter().any(|op| matches!(op, MockOp::GdnLoad(_, _))));

    // Now delete both r2 and its ancestor r1 from daemon -> HEAD returns false -> graceful fallback
    // to full replay + prefix cache!
    let (st, _) = http2.delete_json(&format!("/v1/responses/{r2_id}")).await;
    assert_eq!(st, 200);
    let (st, _) = http2.delete_json(&format!("/v1/responses/{r1_id}")).await;
    assert_eq!(st, 200);
    assert!(!client2.head_response_resumable(&r2_id).await);

    resumed.entries.push(SessionEntry::Assistant {
        response_id: Some(r2_id.clone()),
        reasoning: "plan".into(),
        text: "ok".into(),
        tool_calls: vec![],
        stop_reason: "completed".into(),
    });
    resumed.entries.push(SessionEntry::User {
        text: "After eviction".into(),
    });

    eng2.clear_ops();
    let replay_payload = resumed.build_request_payload(None);
    assert!(replay_payload.get("previous_response_id").is_none());
    let (tx3, mut rx3) = tokio::sync::mpsc::unbounded_channel();
    client2
        .stream_response(&replay_payload, tx3, Arc::new(AtomicBool::new(false)))
        .await
        .unwrap();
    let mut r3 = Value::Null;
    while let Some(ev) = rx3.recv().await {
        if let ResponseStreamEvent::Completed(resp) = ev {
            r3 = resp;
        }
    }
    // Even on full replay after response eviction, the system prefix cache STILL hits!
    assert_eq!(
        r3["usage"]["input_tokens_details"]["cached_tokens"].as_u64(),
        Some(warm_prefix_tokens)
    );
    assert!(eng2.ops().iter().any(|op| matches!(op, MockOp::KvLoad(_, _))));
    assert!(eng2.ops().iter().any(|op| matches!(op, MockOp::GdnLoad(_, _))));

    srv2.abort();
    store2.close();
}

#[test]
fn prefix_cache_respects_lru_disk_quota() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();
    let eng = MockEngine::new(tok, "quota_fp", vec![]);
    let store = StateStore::new(tmp.path(), eng.clone(), 0.0001, 4096).unwrap();
    // Each prefix checkpoint writes ~4096 bytes KV + small GDN; allow ~6 KB so only 1 prefix fits.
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

    assert!(
        store.disk_usage_bytes() <= 6_000,
        "prefix quota exceeded: {}",
        store.disk_usage_bytes()
    );
    assert!(!tmp.path().join("prefixes").join(format!("{h1}.kv")).exists());
    assert!(tmp.path().join("prefixes").join(format!("{h2}.kv")).exists());
    store.close();
}

#[test]
fn cli_parses_resume_subcommand_flags() {
    let cli = Cli::try_parse_from(["chardx", "resume", "--all", "--last", "--thinking", "high"])
        .expect("parse resume --all --last");
    match cli.command {
        Some(Commands::Resume(r)) => {
            assert!(r.all);
            assert!(r.last);
            assert!(r.session.is_none());
            assert_eq!(r.chat.thinking, "high");
        }
        other => panic!("expected Commands::Resume, got {other:?}"),
    }

    let cli_id = Cli::try_parse_from(["chardx", "resume", "a1b2c3d4"]).expect("parse resume <id>");
    match cli_id.command {
        Some(Commands::Resume(r)) => {
            assert!(!r.all);
            assert!(!r.last);
            assert_eq!(r.session.as_deref(), Some("a1b2c3d4"));
        }
        other => panic!("expected Commands::Resume, got {other:?}"),
    }
}
