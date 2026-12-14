use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::style::Color;
use serde_json::json;
use tempfile::TempDir;
use tokio::net::TcpListener;

use chardx::client::{ClientMetrics, ClientToolCall, DaemonClient};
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
use chardx::tui::session::{NoticeLevel, SessionEntry};
use chardx::tui::ui::{ActiveModal, StreamingView, UiViewState, render_ui};
use chardx::tui::{HELP_TEXT, run_headless_print};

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

fn buffer_row_text(buf: &ratatui::buffer::Buffer, y: u16) -> String {
    (0..buf.area.width)
        .map(|x| buf[(x, y)].symbol())
        .collect()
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

#[test]
fn tui_renders_top_context_bar_loading_tps_and_modals_across_widths() {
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

    // 1. Verify narrow (80 cols) and wide (140 cols) layout: context bar + TPS in top row,
    //    weight-loading banner below it, zero footer clutter.
    for width in [80u16, 140u16] {
        let backend = TestBackend::new(width, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal
            .draw(|f| {
                let st = UiViewState {
                    model_id: "qwen4-35b-a3b-compact",
                    thinking_level: "medium",
                    engine_loaded: false,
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
        let buf = terminal.backend().buffer();
        let top_row = buffer_row_text(buf, 0);
        let think_pos = top_row
            .find("think:medium")
            .unwrap_or_else(|| panic!("missing think:medium in top row at w={width}: {top_row:?}"));
        let ctx_pos = top_row
            .find("ctx 4.2k/32.8k (13%)")
            .unwrap_or_else(|| panic!("missing top ctx gauge at w={width}: {top_row:?}"));
        let tps_pos = top_row
            .find("36.8 tok/s")
            .unwrap_or_else(|| panic!("missing top TPS at w={width}: {top_row:?}"));
        assert!(
            think_pos < ctx_pos && ctx_pos < tps_pos,
            "expected think < ctx < tps at w={width}: {top_row:?}"
        );

        let full_text: String = buf.content.iter().map(|c| c.symbol()).collect();
        assert!(
            full_text.contains("Loading Qwen4 [experts]"),
            "missing loading bar at w={width}"
        );
        // Context bar is on top ONLY, and no always-visible footer / daemon status clutter.
        let bottom_rows: String = (24..30).map(|y| buffer_row_text(buf, y)).collect();
        assert!(!bottom_rows.contains("ctx "), "ctx bar leaked into bottom rows");
        for forbidden in ["Enter:send", "Esc:abort", "Ctrl+T:think", "lease:on", "lease:off"] {
            assert!(
                !full_text.contains(forbidden),
                "unexpected UI clutter {forbidden:?} at w={width}"
            );
        }
    }

    // 2. Once ready (not loading), loading bar disappears cleanly and modals render properly.
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();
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
    let buf_ram = terminal.backend().buffer();
    let ram_text: String = buf_ram.content.iter().map(|c| c.symbol()).collect();
    assert!(!ram_text.contains("Model Weight Loading"));
    assert!(buffer_row_text(buf_ram, 0).contains("unloaded"));
    assert!(ram_text.contains("Load anyway (ignore RAM check)"));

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
    let buf_app = terminal.backend().buffer();
    let app_text: String = buf_app.content.iter().map(|c| c.symbol()).collect();
    assert!(app_text.contains("Approve bash command"));
    assert!(app_text.contains("$ cargo test"));
}

#[test]
fn tui_startup_uses_reset_bg_zero_emojis_and_renders_help() {
    // 1. Startup empty transcript cells MUST have bg == Color::Reset (never Color::Black / dark RGB).
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    let idle_metrics = ClientMetrics {
        max_ctx: 32768,
        ..ClientMetrics::default()
    };
    terminal
        .draw(|f| {
            let st = UiViewState {
                model_id: "qwen4-35b-a3b-compact",
                thinking_level: "medium",
                engine_loaded: true,
                load_progress: &LoadProgressSnapshot::default(),
                metrics: &idle_metrics,
                max_ctx: 32768,
                entries: &[],
                streaming: &StreamingView::default(),
                show_thinking: true,
                scroll_from_bottom: 0,
                input: "",
                cursor_chars: 0,
                modal: None,
                tick: 0,
            };
            render_ui(f, &st);
        })
        .unwrap();
    let startup_buf = terminal.backend().buffer();
    let startup_top_row = buffer_row_text(startup_buf, 0);
    assert!(
        startup_top_row.contains("ctx 0/32.8k (0%)"),
        "expected empty ctx label on top row: {startup_top_row:?}"
    );
    for shade in ['░', '▒', '▓'] {
        assert!(
            !startup_top_row.contains(shade),
            "empty ctx bar must not use shade block {shade:?} (causes bg tint mismatch in Ghostty): {startup_top_row:?}"
        );
    }
    for y in 0..startup_buf.area.height {
        for x in 0..startup_buf.area.width {
            let cell = &startup_buf[(x, y)];
            assert_eq!(
                cell.bg,
                Color::Reset,
                "startup cell ({x},{y}) {:?} has non-Reset bg {:?}",
                cell.symbol(),
                cell.bg
            );
        }
    }

    // 2. Render all 7 tool types, results, notices, compaction, and /help; assert zero emojis.
    let entries = vec![
        SessionEntry::User {
            text: "inspect project".into(),
        },
        SessionEntry::Assistant {
            response_id: Some("resp_1".into()),
            reasoning: "planning".into(),
            text: "Checking files.".into(),
            tool_calls: ["read", "edit", "write", "bash", "grep", "find", "ls"]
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
        SessionEntry::ToolResult {
            call_id: "call_3".into(),
            tool_name: "bash".into(),
            output_value: json!("err"),
            display_text: "err".into(),
            is_error: true,
        },
        SessionEntry::Compaction {
            summary: "Goal: polish TUI".into(),
        },
        SessionEntry::Notice {
            text: HELP_TEXT.into(),
            level: NoticeLevel::Info,
        },
    ];

    let tall_backend = TestBackend::new(110, 60);
    let mut tall_term = Terminal::new(tall_backend).unwrap();
    tall_term
        .draw(|f| {
            let st = UiViewState {
                model_id: "qwen4-35b-a3b-compact",
                thinking_level: "medium",
                engine_loaded: true,
                load_progress: &LoadProgressSnapshot::default(),
                metrics: &idle_metrics,
                max_ctx: 32768,
                entries: &entries,
                streaming: &StreamingView {
                    active: true,
                    reasoning: String::new(),
                    text: String::new(),
                    active_tool: Some("bash".into()),
                },
                show_thinking: true,
                scroll_from_bottom: 0,
                input: "",
                cursor_chars: 0,
                modal: None,
                tick: 2,
            };
            render_ui(f, &st);
        })
        .unwrap();

    let rendered: String = tall_term
        .backend()
        .buffer()
        .content
        .iter()
        .map(|c| c.symbol())
        .collect();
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
        "/ grep",
        "? find",
        "≡ ls",
        "$ running bash",
        "Keybindings:",
        "Shift+Enter / Alt+Enter",
        "/compact",
        "!<cmd>",
    ] {
        assert!(
            rendered.contains(expected),
            "missing expected rendered text {expected:?}"
        );
    }
}
