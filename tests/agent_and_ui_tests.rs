use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use serde_json::json;
use tempfile::TempDir;
use tokio::net::TcpListener;

use chardx::client::{ClientMetrics, DaemonClient};
use chardx::config::ChatArgs;
use chardx::engine::{
    DecodeOptions, DecodeResult, EngineClient, EngineError, EngineInfo, LoadResult,
    PrefillProgress, PrefillResult, SaveResult,
};
use chardx::manager::{LoadProgressSnapshot, MemoryCheck};
use chardx::responses_api::{HarnessConfig, ResponsesService};
use chardx::server::build_router;
use chardx::state_store::StateStore;
use chardx::tokenizer::Qwen4Tokenizer;
use chardx::tools::gate::describe_tool_call;
use chardx::tools::{SessionToolEnv, execute_tool};
use chardx::tui::run_headless_print;
use chardx::tui::ui::{ActiveModal, StreamingView, UiViewState, render_ui};

struct ScriptedEngine {
    tok: Qwen4Tokenizer,
    scripts: Mutex<VecDeque<Vec<u32>>>,
    pos: Mutex<usize>,
}

impl ScriptedEngine {
    fn new(tok: Qwen4Tokenizer, scripts: Vec<Vec<u32>>) -> Arc<Self> {
        Arc::new(Self {
            tok,
            scripts: Mutex::new(scripts.into_iter().collect()),
            pos: Mutex::new(0),
        })
    }
}

impl EngineClient for ScriptedEngine {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            max_ctx: 32768,
            kv_pages: 512,
            chunk: 1024,
            vocab: 248320,
            spec: "mtp".into(),
            images: true,
            model: "scripted".into(),
            raw_info: HashMap::new(),
        }
    }
    fn model_fingerprint(&self) -> &str {
        "scripted01234567"
    }
    fn prefill(
        &self,
        _slot: usize,
        ids: &[u32],
        _images: &[String],
        _on_progress: Option<&mut dyn FnMut(PrefillProgress)>,
        _abort: Option<&Arc<AtomicBool>>,
    ) -> Result<PrefillResult, EngineError> {
        let mut p = self.pos.lock().unwrap();
        *p += ids.len();
        Ok(PrefillResult {
            pos: *p,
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
        let script = self
            .scripts
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| vec![self.tok.id_think_end(), self.tok.id_im_end()]);
        let emitted: Vec<u32> = script.into_iter().take(max_new).collect();
        for &t in &emitted {
            if let Some(cb) = on_token.as_deref_mut() {
                cb(t);
            }
        }
        *self.pos.lock().unwrap() += emitted.len();
        Ok(DecodeResult {
            made: emitted.len(),
            tokens: emitted,
            finish_reason: "stop".into(),
            decode_ms: 10.0,
            tps: 40.0,
        })
    }
    fn slot_reset(&self, _slot: usize) -> Result<(), EngineError> {
        *self.pos.lock().unwrap() = 0;
        Ok(())
    }
    fn slot_truncate(&self, _slot: usize, new_pos: usize) -> Result<usize, EngineError> {
        *self.pos.lock().unwrap() = new_pos;
        Ok(0)
    }
    fn gdn_save(&self, _slot: usize, path: &Path) -> Result<SaveResult, EngineError> {
        let _ = std::fs::write(path, b"gdn");
        Ok(SaveResult {
            bytes_written: 3,
            ms: 1.0,
            pages_written: 0,
            total_pages: 0,
        })
    }
    fn gdn_load(&self, _slot: usize, _path: &Path) -> Result<LoadResult, EngineError> {
        Ok(LoadResult {
            pos: 0,
            ms: 1.0,
            pages_loaded: 0,
        })
    }
    fn kv_save(&self, _slot: usize, path: &Path, _from_page: usize) -> Result<SaveResult, EngineError> {
        let _ = std::fs::write(path, b"kv");
        Ok(SaveResult {
            bytes_written: 2,
            ms: 1.0,
            pages_written: 1,
            total_pages: 1,
        })
    }
    fn kv_load(&self, _slot: usize, _path: &Path, _pages: isize) -> Result<LoadResult, EngineError> {
        Ok(LoadResult {
            pos: 0,
            ms: 1.0,
            pages_loaded: 1,
        })
    }
    fn mem_stats(&self) -> Result<HashMap<String, String>, EngineError> {
        Ok(HashMap::new())
    }
    fn vision_status(&self) -> Result<HashMap<String, String>, EngineError> {
        Ok(HashMap::new())
    }
    fn close(&self) {}
}

#[tokio::test]
async fn all_seven_tools_work_per_pi_spec() {
    let dir = TempDir::new().unwrap();
    let env = SessionToolEnv {
        session_id: "sess-1".into(),
        provider: "qwen4".into(),
        model: "qwen4-35b-a3b-compact".into(),
        reasoning_level: "medium".into(),
    };

    // write
    let w = execute_tool(
        "write",
        &json!({ "path": "sub/hello.txt", "content": "line1\nline2\nneedle here\nline4\n" }),
        dir.path(),
        &env,
        None,
    )
    .await;
    assert!(!w.is_error);
    assert_eq!(w.as_text(), "Successfully wrote to sub/hello.txt");

    // read with offset + limit
    let r = execute_tool(
        "read",
        &json!({ "path": "sub/hello.txt", "offset": 2, "limit": 2 }),
        dir.path(),
        &env,
        None,
    )
    .await;
    assert!(!r.is_error);
    assert!(r.as_text().starts_with("line2\nneedle here"));
    assert!(r.as_text().contains("[2 more lines in file. Use offset=4 to continue.]"));

    // edit
    let e = execute_tool(
        "edit",
        &json!({
            "path": "sub/hello.txt",
            "edits": [{ "oldText": "line2", "newText": "LINE_TWO" }]
        }),
        dir.path(),
        &env,
        None,
    )
    .await;
    assert!(!e.is_error);
    assert_eq!(e.as_text(), "Successfully replaced 1 block(s) in sub/hello.txt.");

    // grep
    let g = execute_tool(
        "grep",
        &json!({ "pattern": "needle", "context": 1 }),
        dir.path(),
        &env,
        None,
    )
    .await;
    assert!(!g.is_error);
    assert!(g.as_text().contains("sub/hello.txt:3: needle here"));
    assert!(g.as_text().contains("sub/hello.txt-2- LINE_TWO"));

    // find
    let f = execute_tool("find", &json!({ "pattern": "*.txt" }), dir.path(), &env, None).await;
    assert!(!f.is_error);
    assert_eq!(f.as_text(), "sub/hello.txt");

    // ls
    let l = execute_tool("ls", &json!({}), dir.path(), &env, None).await;
    assert!(!l.is_error);
    assert_eq!(l.as_text(), "sub/");

    // bash with PI_* env vars and non-zero exit
    let b = execute_tool(
        "bash",
        &json!({ "command": "echo $PI_MODEL && exit 7" }),
        dir.path(),
        &env,
        None,
    )
    .await;
    assert!(b.is_error);
    assert!(b.as_text().contains("qwen4-35b-a3b-compact"));
    assert!(b.as_text().contains("Command exited with code 7"));
}

#[tokio::test]
async fn headless_agent_loop_enforces_gate_and_uses_stateful_delta() {
    let tmp = TempDir::new().unwrap();
    let tok = Qwen4Tokenizer::mini_byte();

    // Turn 1: calls read (auto-approved) AND write (must be blocked in headless mode!)
    let mut t1 = tok.encode_data("inspecting");
    t1.push(tok.id_think_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(tok.encode_data("\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n"));
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_tool_call_start());
    t1.extend(tok.encode_data("\n<function=write>\n<parameter=path>\n/tmp/should_not_exist_chardx_test\n</parameter>\n<parameter=content>\nboom\n</parameter>\n</function>\n"));
    t1.push(tok.id_tool_call_end());
    t1.push(tok.id_im_end());

    // Turn 2: final answer
    let mut t2 = tok.encode_data("done");
    t2.push(tok.id_think_end());
    t2.extend(tok.encode_data("Finished inspection safely."));
    t2.push(tok.id_im_end());

    let eng = ScriptedEngine::new(tok.clone(), vec![t1, t2]);
    let store = Arc::new(StateStore::new(tmp.path(), eng.clone(), 1.0, 4096).unwrap());
    let svc = ResponsesService::new(eng, None, tok, store.clone(), HarnessConfig::default());

    let app = build_router(svc);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Verify /v1/engine/progress SSE endpoint streams immediately
    let client = DaemonClient::new(&format!("http://{addr}/v1")).unwrap();
    let (ptx, mut prx) = tokio::sync::mpsc::unbounded_channel();
    let ph = client.spawn_progress_subscriber(ptx);
    let first_prog = tokio::time::timeout(std::time::Duration::from_secs(2), prx.recv())
        .await
        .expect("progress sse recv")
        .expect("progress event");
    assert_eq!(first_prog.progress.state, "ready");
    ph.abort();

    let args = ChatArgs {
        url: format!("http://{addr}/v1"),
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

    run_headless_print(args, "check repo".into())
        .await
        .expect("headless run succeeds");

    // Verify write was blocked fail-closed!
    assert!(!Path::new("/tmp/should_not_exist_chardx_test").exists());

    srv.abort();
    store.close();
}

#[test]
fn tui_renders_all_three_indicators_and_both_modals() {
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();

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
    let metrics = ClientMetrics {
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

    // 1. Render main view with all 3 live indicators visible
    terminal
        .draw(|f| {
            let st = UiViewState {
                model_id: "qwen4-35b-a3b-compact",
                thinking_level: "medium",
                engine_loaded: false,
                lease_held: false,
                load_progress: &load_prog,
                metrics: &metrics,
                max_ctx: 32768,
                entries: &[],
                streaming: &streaming,
                show_thinking: true,
                scroll_from_bottom: 0,
                input: "",
                cursor_chars: 0,
                modal: None,
                tick: 5,
            };
            render_ui(f, &st);
        })
        .unwrap();
    let buf_text: String = terminal
        .backend()
        .buffer()
        .content
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(buf_text.contains("Loading Qwen4 [experts]"), "missing loading bar");
    assert!(buf_text.contains("36.8 tok/s"), "missing live TPS indicator");
    assert!(buf_text.contains("ctx: 4.2k / 32.8k (13%)"), "missing ctx gauge");

    // 2. Render 507 Low-RAM modal
    let low_ram = ActiveModal::LowRam {
        check: MemoryCheck {
            mem_total_mib: 27699,
            mem_available_mib: 12000,
            swap_free_mib: 0,
            required_mib: 16896,
            headroom_mib: 1536,
            threshold_mib: 18432,
            shortfall_mib: 6432,
            ok: false,
        },
        selected: 0,
    };
    terminal
        .draw(|f| {
            let st = UiViewState {
                model_id: "qwen4-35b-a3b-compact",
                thinking_level: "medium",
                engine_loaded: false,
                lease_held: false,
                load_progress: &LoadProgressSnapshot::default(),
                metrics: &metrics,
                max_ctx: 32768,
                entries: &[],
                streaming: &StreamingView::default(),
                show_thinking: true,
                scroll_from_bottom: 0,
                input: "",
                cursor_chars: 0,
                modal: Some(&low_ram),
                tick: 0,
            };
            render_ui(f, &st);
        })
        .unwrap();
    let buf_ram: String = terminal
        .backend()
        .buffer()
        .content
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(buf_ram.contains("Load anyway (ignore RAM check)"));

    // 3. Render Write-Approval modal
    let approve = ActiveModal::ApproveTool {
        prompt: describe_tool_call("bash", &json!({ "command": "cargo test" })),
    };
    terminal
        .draw(|f| {
            let st = UiViewState {
                model_id: "qwen4-35b-a3b-compact",
                thinking_level: "medium",
                engine_loaded: true,
                lease_held: true,
                load_progress: &LoadProgressSnapshot::default(),
                metrics: &metrics,
                max_ctx: 32768,
                entries: &[],
                streaming: &StreamingView::default(),
                show_thinking: true,
                scroll_from_bottom: 0,
                input: "",
                cursor_chars: 0,
                modal: Some(&approve),
                tick: 0,
            };
            render_ui(f, &st);
        })
        .unwrap();
    let buf_app: String = terminal
        .backend()
        .buffer()
        .content
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(buf_app.contains("Approve bash command"));
    assert!(buf_app.contains("$ cargo test"));
}
