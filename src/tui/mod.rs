pub mod render;
pub mod session;
pub mod session_store;
pub mod style;
pub mod term;
pub mod ui;

use std::collections::VecDeque;
use std::io::{self, BufRead, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use serde_json::Value;

use crate::client::{
    ClientMetrics, ClientToolCall, DaemonClient, LeaseError, ProgressUpdateEvent,
    ResponseStreamEvent,
};
use crate::config::{ChatArgs, ResumeArgs, default_sessions_dir};
use crate::http_lite::CancelToken;
use crate::manager::{EngineStatusPayload, LoadProgressSnapshot};
use crate::prompt::{SystemPromptOptions, build_system_prompt};
use crate::tools::bash::run_user_bang_command;
use crate::tools::gate::{ApprovalPrompt, execute_tool_with_gate, is_read_only_tool};
use crate::tools::{
    SessionToolEnv, is_known_tool, prepare_tool_arguments, tool_definitions_for,
};
use crate::tui::session::{NoticeLevel, SessionEntry, SessionState, clamp_thinking_level};
use crate::tui::session_store::{
    SavedSession, count_turns, format_relative_age, format_timestamp_short,
    has_persistable_entries, list_sessions, load_session, now_unix_secs, save_session_opts,
    short_session_id,
};
use crate::tui::term::{InlineRenderer, InlineTerminalGuard, StdoutSink};
use crate::tui::ui::{
    ActiveModal, ApprovalModalCache, StreamingView, UiRenderOutcome, UiViewState, layout_input,
    move_cursor_row, render_inline_frame,
};

pub const HELP_TEXT: &str = "\
Keybindings:
  Enter                    Send prompt
  Shift+Enter / Alt+Enter  Insert newline
  Up / Down                Move cursor in multiline input or browse prompt history
  Ctrl+T                   Toggle thinking traces (inline scrollback re-render)
  Ctrl+O                   Toggle tool outputs (inline scrollback re-render)
  Esc                      Abort active generation / close modal
  Ctrl+C                   Abort generation, clear input, or quit
  Ctrl+U                   Clear prompt input
  Ctrl+D                   Release lease and exit

Slash commands:
  /help                    Show this help (keybindings & commands)
  /load                    Load local Qwen4 weights (with RAM check & progress bar)
  /unload                  Unload Qwen4 weights immediately to free RAM
  /compact [focus]         Compact conversation history into a summary checkpoint
  /thinking [level]        Set reasoning level (off|minimal|low|medium|high|xhigh)
  /new | /clear            Start a new session and clear scrollback
  /resume [id]             List or resume a saved session for this directory
  /session                 Show session, engine, and context stats
  /tools                   Show active tools
  /quit                    Release lease and exit
  !<cmd>                   Run shell command (output included in context)
  !!<cmd>                  Run shell command (output excluded from context)";

struct FinishedToolResult {
    call_id: String,
    tool_name: String,
    output_value: Value,
    display_text: String,
    is_error: bool,
}

enum AppEvent {
    Terminal(Event),
    TerminalClosed,
    SignalQuit,
    Progress(ProgressUpdateEvent),
    LeaseFinished {
        result: Box<Result<EngineStatusPayload, LeaseError>>,
        from_command: bool,
    },
    HeartbeatStatus(bool),
    UnloadFinished(Result<bool, String>),
    HeadProbeDone {
        rid: String,
        resumable: bool,
    },
    TurnStream(ResponseStreamEvent),
    TurnStreamFailed(LeaseError),
    TurnStreamEnded,
    ToolBatchFinished(Vec<FinishedToolResult>),
    ApprovalRequested {
        prompt: ApprovalPrompt,
        reply: mpsc::SyncSender<bool>,
    },
    CompactionFinished(Result<(String, String), String>),
    BangFinished {
        command: String,
        output: String,
        include_in_context: bool,
        is_error: bool,
    },
    ResumeListReady {
        text: String,
        ids: Vec<String>,
    },
    ResumeLoaded {
        saved: Box<SavedSession>,
        cached: bool,
    },
    ResumeLoadError(String),
}

fn is_throttlable_app_event(ev: &AppEvent) -> bool {
    matches!(
        ev,
        AppEvent::TurnStream(
            ResponseStreamEvent::TextDelta(_)
                | ResponseStreamEvent::ReasoningDelta(_)
                | ResponseStreamEvent::Metrics(_)
        ) | AppEvent::Progress(_)
    )
}

fn parse_selected_tools(spec: &str) -> Vec<String> {
    spec.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn lease_enabled() -> bool {
    std::env::var("QWEN4_LEASE_ENABLED").as_deref() != Ok("0")
}

fn validate_tool_call(
    tc: &ClientToolCall,
    stop_reason: &str,
    selected_tools: &[String],
) -> Result<Value, String> {
    if stop_reason != "completed" {
        return Err(format!(
            "Tool call \"{}\" was not executed: the response did not complete cleanly (reason: {stop_reason}), so its arguments may be truncated. Re-issue the tool call with complete arguments.",
            tc.name
        ));
    }
    if !is_known_tool(&tc.name) {
        return Err(format!("Tool {} not found", tc.name));
    }
    if !selected_tools.iter().any(|t| t == &tc.name) {
        let active = if selected_tools.is_empty() {
            "(none)".to_string()
        } else {
            selected_tools.join(", ")
        };
        return Err(format!(
            "Tool \"{}\" is disabled for this session (active tools: {active}).",
            tc.name
        ));
    }
    let raw_args: Value = serde_json::from_str(&tc.arguments)
        .map_err(|e| format!("Invalid arguments for tool \"{}\": {e}", tc.name))?;
    Ok(prepare_tool_arguments(&tc.name, &raw_args))
}

fn tool_error_entry(call_id: String, tool_name: String, msg: String) -> SessionEntry {
    SessionEntry::tool_error(call_id, tool_name, msg)
}

#[allow(clippy::too_many_arguments)]
fn execute_read_only_batch(
    calls: &[ClientToolCall],
    stop_reason: &str,
    selected_tools: &[String],
    cwd: &Path,
    env: &SessionToolEnv,
    allow_unconfirmed_writes: bool,
    interactive: bool,
    abort: Option<&Arc<AtomicBool>>,
) -> Vec<FinishedToolResult> {
    enum BatchSlot<'a> {
        Invalid(FinishedToolResult),
        Pending {
            call_id: String,
            tool_name: String,
            handle: thread::ScopedJoinHandle<'a, crate::tools::ToolExecResult>,
        },
    }

    thread::scope(|scope| {
        let mut slots = Vec::with_capacity(calls.len());
        for tc in calls {
            match validate_tool_call(tc, stop_reason, selected_tools) {
                Err(msg) => slots.push(BatchSlot::Invalid(FinishedToolResult {
                    call_id: tc.call_id.clone(),
                    tool_name: tc.name.clone(),
                    output_value: Value::String(msg.clone()),
                    display_text: msg,
                    is_error: true,
                })),
                Ok(parsed_args) => {
                    let name = tc.name.as_str();
                    let handle = scope.spawn(move || {
                        execute_tool_with_gate(
                            name,
                            &parsed_args,
                            cwd,
                            env,
                            allow_unconfirmed_writes,
                            interactive,
                            abort,
                            |_| false,
                        )
                    });
                    slots.push(BatchSlot::Pending {
                        call_id: tc.call_id.clone(),
                        tool_name: tc.name.clone(),
                        handle,
                    });
                }
            }
        }

        let mut out = Vec::with_capacity(slots.len());
        for slot in slots {
            match slot {
                BatchSlot::Invalid(err) => out.push(err),
                BatchSlot::Pending {
                    call_id,
                    tool_name,
                    handle,
                } => match handle.join() {
                    Ok(res) => out.push(FinishedToolResult {
                        call_id,
                        tool_name,
                        output_value: res.to_responses_output_value(),
                        display_text: res.as_text(),
                        is_error: res.is_error,
                    }),
                    Err(_) => {
                        let msg = format!("Tool \"{tool_name}\" worker panicked");
                        out.push(FinishedToolResult {
                            call_id,
                            tool_name,
                            output_value: Value::String(msg.clone()),
                            display_text: msg,
                            is_error: true,
                        });
                    }
                },
            }
        }
        out
    })
}

/// Headless one-shot print mode (`chardx -p "..."`).
/// Acquires lease (with background heartbeat), runs the agentic tool loop (parallelizing
/// contiguous read-only tool batches while serializing mutating tools), prints final assistant
/// response text to stdout, cleans up ephemeral daemon state, and releases lease cleanly.
pub fn run_headless_print(args: ChatArgs, prompt_text: String) -> Result<(), String> {
    let cwd = std::env::current_dir().map_err(|e| format!("Failed to get cwd: {e}"))?;
    let selected_tools = parse_selected_tools(&args.tools);
    let mut prompt_opts = SystemPromptOptions::for_cwd(cwd.clone(), selected_tools.clone());
    prompt_opts.append_system_prompt = args.append_system_prompt.clone();
    let system_prompt = build_system_prompt(&prompt_opts);
    let tool_defs = tool_definitions_for(&selected_tools);

    let client = DaemonClient::new(&args.url)?;
    let client_id = format!("chardx-{}", crate::util::new_uuid_v4());
    let mut lease_held = false;

    if lease_enabled() {
        client
            .acquire_lease(
                &client_id,
                args.lease_ttl_s,
                true,
                false,
                Duration::from_secs(180),
            )
            .map_err(|e| e.to_string())?;
        lease_held = true;
    }

    let hb_stop = Arc::new((Mutex::new(false), Condvar::new()));
    let hb_handle = if lease_held {
        let c = client.clone();
        let cid = client_id.clone();
        let ttl = args.lease_ttl_s;
        let hb_ms = args.heartbeat_ms.max(2000);
        let stop_ref = Arc::clone(&hb_stop);
        thread::Builder::new()
            .name("chardx-headless-hb".to_string())
            .spawn(move || {
                let interval = Duration::from_millis(hb_ms);
                let (lock, cv) = &*stop_ref;
                loop {
                    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                    let (guard, _) = cv
                        .wait_timeout(guard, interval)
                        .unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                    drop(guard);
                    let _ = c.acquire_lease(&cid, ttl, false, false, Duration::from_secs(3));
                }
            })
            .ok()
    } else {
        None
    };

    let mut session = SessionState::new(
        args.model.clone(),
        args.context_window,
        args.max_tokens,
        args.thinking.clone(),
        system_prompt,
        tool_defs,
    );
    session.entries.push(SessionEntry::User { text: prompt_text });

    let mut last_assistant_text = String::new();
    let mut ephemeral_rids: Vec<String> = Vec::new();
    let result: Result<(), String> = (|| {
        for _step in 0..64 {
            let resumable_prev = match session.latest_response_id() {
                Some(rid) if client.head_response_resumable(rid) => Some(rid.to_string()),
                _ => None,
            };
            let payload = session.build_request_payload(resumable_prev.as_deref());
            let cancel = CancelToken::new();

            let mut resp_id: Option<String> = None;
            let mut reasoning = String::new();
            let mut text = String::new();
            let mut tool_calls: Vec<ClientToolCall> = Vec::new();
            let mut stop_reason = "completed".to_string();
            let mut stream_err: Option<String> = None;

            client
                .stream_response_with(&payload, &cancel, |ev| {
                    match ev {
                        ResponseStreamEvent::Created(id) => resp_id = Some(id),
                        ResponseStreamEvent::ReasoningDelta(d) => reasoning.push_str(&d),
                        ResponseStreamEvent::TextDelta(d) => text.push_str(&d),
                        ResponseStreamEvent::ToolCallDone(tc) => tool_calls.push(tc),
                        ResponseStreamEvent::Completed(resp) => {
                            if let Some(id) = resp.get("id").and_then(|v| v.as_str()) {
                                resp_id = Some(id.to_string());
                            }
                            stop_reason = "completed".to_string();
                        }
                        ResponseStreamEvent::Incomplete(resp) => {
                            if let Some(id) = resp.get("id").and_then(|v| v.as_str()) {
                                resp_id = Some(id.to_string());
                            }
                            stop_reason = resp
                                .get("incomplete_details")
                                .and_then(|d| d.get("reason"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("incomplete")
                                .to_string();
                        }
                        ResponseStreamEvent::InsufficientVisionMemory(mc) => {
                            stream_err = Some(format!(
                                "Insufficient RAM to load Vision encoder (need {} MiB, {} MiB available).",
                                mc.threshold_mib, mc.mem_available_mib
                            ));
                            return false;
                        }
                        ResponseStreamEvent::Error(e) => {
                            stream_err = Some(e);
                            return false;
                        }
                        ResponseStreamEvent::Metrics(_) => {}
                    }
                    true
                })
                .map_err(|e| e.to_string())?;

            if let Some(err) = stream_err {
                return Err(err);
            }

            if let Some(ref id) = resp_id
                && !ephemeral_rids.iter().any(|existing| existing == id)
            {
                ephemeral_rids.push(id.clone());
            }

            if !text.is_empty() {
                last_assistant_text = text.clone();
            }
            session.entries.push(SessionEntry::Assistant {
                response_id: resp_id,
                reasoning,
                text,
                tool_calls: tool_calls.clone(),
                stop_reason: stop_reason.clone(),
            });

            if stop_reason == "oom_kv_pages" {
                return Err("Context ran out of KV cache pages (oom_kv_pages).".to_string());
            }
            if stop_reason == "cancelled" || tool_calls.is_empty() {
                break;
            }

            let env = SessionToolEnv {
                session_id: session.session_id.clone(),
                provider: "qwen4".to_string(),
                model: session.model_id.clone(),
                reasoning_level: session.thinking_level.clone(),
            };

            let mut idx = 0usize;
            while idx < tool_calls.len() {
                if is_read_only_tool(&tool_calls[idx].name) {
                    let start = idx;
                    while idx < tool_calls.len() && is_read_only_tool(&tool_calls[idx].name) {
                        idx += 1;
                    }
                    let results = execute_read_only_batch(
                        &tool_calls[start..idx],
                        &stop_reason,
                        &selected_tools,
                        &cwd,
                        &env,
                        args.allow_unconfirmed_writes,
                        false,
                        None,
                    );
                    for r in results {
                        session.entries.push(SessionEntry::ToolResult {
                            call_id: r.call_id,
                            tool_name: r.tool_name,
                            output_value: r.output_value,
                            display_text: r.display_text,
                            is_error: r.is_error,
                        });
                    }
                } else {
                    let tc = &tool_calls[idx];
                    idx += 1;
                    let parsed_args = match validate_tool_call(tc, &stop_reason, &selected_tools) {
                        Ok(v) => v,
                        Err(msg) => {
                            session
                                .entries
                                .push(tool_error_entry(tc.call_id.clone(), tc.name.clone(), msg));
                            continue;
                        }
                    };
                    let res = execute_tool_with_gate(
                        &tc.name,
                        &parsed_args,
                        &cwd,
                        &env,
                        args.allow_unconfirmed_writes,
                        false,
                        None,
                        |_| false,
                    );
                    session.entries.push(SessionEntry::ToolResult {
                        call_id: tc.call_id.clone(),
                        tool_name: tc.name.clone(),
                        output_value: res.to_responses_output_value(),
                        display_text: res.as_text(),
                        is_error: res.is_error,
                    });
                }
            }
        }
        Ok(())
    })();

    {
        let (lock, cv) = &*hb_stop;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
    }
    if let Some(hb) = hb_handle {
        let _ = hb.join();
    }
    for rid in ephemeral_rids.into_iter().rev() {
        let _ = client.delete_response(&rid);
    }
    if lease_held {
        client.release_lease(&client_id);
    }

    result?;
    if !last_assistant_text.is_empty() {
        println!("{last_assistant_text}");
    }
    Ok(())
}

struct TuiRuntime {
    args: ChatArgs,
    cwd: PathBuf,
    selected_tools: Vec<String>,
    sessions_dir: PathBuf,
    created_at: u64,
    last_resume_list: Vec<String>,
    client: DaemonClient,
    client_id: String,
    session: SessionState,
    tx: mpsc::Sender<AppEvent>,
    background_workers: bool,

    engine_loaded: bool,
    lease_held: bool,
    lease_in_flight: bool,
    pending_prompt_after_load: bool,
    pending_turn_payload: Option<Value>,
    load_progress: LoadProgressSnapshot,
    metrics: ClientMetrics,

    streaming: StreamingView,
    cur_resp_id: Option<String>,
    cur_tool_calls: Vec<ClientToolCall>,
    cur_stop_reason: String,
    active_abort: Option<CancelToken>,
    pending_tools_queue: VecDeque<ClientToolCall>,
    pending_tools_stop_reason: String,
    tool_running: bool,
    pending_approval_reply: Option<mpsc::SyncSender<bool>>,

    session_dirty: bool,
    unsynced_writes: bool,
    save_gen: Arc<AtomicU64>,
    saved_gen: Arc<AtomicU64>,
    save_lock: Arc<Mutex<()>>,
    modal_cache: ApprovalModalCache,
    force_full_rebuild: bool,

    show_thinking: bool,
    show_tool_output: bool,
    prompt_history: Vec<String>,
    history_idx: Option<usize>,
    history_draft: String,
    input: String,
    cursor_chars: usize,
    input_scroll_row: usize,
    last_input_inner_w: usize,
    modal: Option<ActiveModal>,
    tick: u64,
    should_quit: bool,
}

impl TuiRuntime {
    fn new(
        args: ChatArgs,
        cwd: PathBuf,
        client: DaemonClient,
        tx: mpsc::Sender<AppEvent>,
        sessions_dir: PathBuf,
        initial_session: Option<(SavedSession, Option<bool>)>,
        background_workers: bool,
    ) -> Self {
        let selected_tools = parse_selected_tools(&args.tools);
        let mut prompt_opts = SystemPromptOptions::for_cwd(cwd.clone(), selected_tools.clone());
        prompt_opts.append_system_prompt = args.append_system_prompt.clone();
        let system_prompt = build_system_prompt(&prompt_opts);
        let tool_defs = tool_definitions_for(&selected_tools);

        let (mut session, created_at) = match initial_session {
            Some((saved, cached_opt)) => {
                let created = if saved.created_at > 0 {
                    saved.created_at
                } else {
                    now_unix_secs()
                };
                let short_id = short_session_id(&saved.session_id).to_string();
                let mut s = SessionState::from_saved(
                    saved,
                    &args.model,
                    args.context_window,
                    args.max_tokens,
                    system_prompt,
                    tool_defs,
                );
                let badge = match cached_opt {
                    Some(true) => " ([cached] - instant KV/GDN resume)",
                    Some(false) => " ([replay] - will replay history using prefix cache)",
                    None => "",
                };
                s.entries.push(SessionEntry::Notice {
                    text: format!("Resumed session {short_id}{badge}."),
                    level: NoticeLevel::Info,
                });
                (s, created)
            }
            None => (
                SessionState::new(
                    args.model.clone(),
                    args.context_window,
                    args.max_tokens,
                    args.thinking.clone(),
                    system_prompt,
                    tool_defs,
                ),
                now_unix_secs(),
            ),
        };
        session.max_tool_output_tokens = crate::qwen4_format::DEFAULT_MAX_TOOL_OUTPUT_TOKENS;
        let metrics = ClientMetrics {
            max_ctx: args.context_window,
            ..ClientMetrics::default()
        };

        Self {
            args,
            cwd,
            selected_tools,
            sessions_dir,
            created_at,
            last_resume_list: Vec::new(),
            client,
            client_id: format!("chardx-{}", crate::util::new_uuid_v4()),
            session,
            tx,
            background_workers,
            engine_loaded: false,
            lease_held: false,
            lease_in_flight: false,
            pending_prompt_after_load: false,
            pending_turn_payload: None,
            load_progress: LoadProgressSnapshot::default(),
            metrics,
            streaming: StreamingView::default(),
            cur_resp_id: None,
            cur_tool_calls: Vec::new(),
            cur_stop_reason: "completed".to_string(),
            active_abort: None,
            pending_tools_queue: VecDeque::new(),
            pending_tools_stop_reason: "completed".to_string(),
            tool_running: false,
            pending_approval_reply: None,
            session_dirty: false,
            unsynced_writes: false,
            save_gen: Arc::new(AtomicU64::new(0)),
            saved_gen: Arc::new(AtomicU64::new(0)),
            save_lock: Arc::new(Mutex::new(())),
            modal_cache: ApprovalModalCache::default(),
            force_full_rebuild: false,
            show_thinking: true,
            show_tool_output: false,
            prompt_history: Vec::new(),
            history_idx: None,
            history_draft: String::new(),
            input: String::new(),
            cursor_chars: 0,
            input_scroll_row: 0,
            last_input_inner_w: 80,
            modal: None,
            tick: 0,
            should_quit: false,
        }
    }

    fn persist_session_async(&mut self) {
        if !self.session_dirty || !has_persistable_entries(&self.session.entries) {
            return;
        }
        let saved = self
            .session
            .to_saved(&self.cwd, &self.selected_tools, self.created_at);
        self.session_dirty = false;
        self.unsynced_writes = true;
        let generation = self.save_gen.fetch_add(1, Ordering::SeqCst) + 1;
        if !self.background_workers {
            let _guard = self.save_lock.lock().unwrap_or_else(|e| e.into_inner());
            match save_session_opts(&self.sessions_dir, &saved, false) {
                Ok(_) => {
                    self.saved_gen.store(generation, Ordering::SeqCst);
                }
                Err(e) => {
                    log::warn!("Failed to persist session {}: {e}", saved.session_id);
                }
            }
            return;
        }
        let sessions_dir = self.sessions_dir.clone();
        let save_gen = Arc::clone(&self.save_gen);
        let saved_gen = Arc::clone(&self.saved_gen);
        let save_lock = Arc::clone(&self.save_lock);
        let _ = thread::Builder::new()
            .name("chardx-session-save".to_string())
            .spawn(move || {
                let _guard = save_lock.lock().unwrap_or_else(|e| e.into_inner());
                if generation < save_gen.load(Ordering::SeqCst) {
                    return;
                }
                match save_session_opts(&sessions_dir, &saved, false) {
                    Ok(_) => {
                        saved_gen.store(generation, Ordering::SeqCst);
                    }
                    Err(e) => {
                        log::warn!("Failed to persist session {}: {e}", saved.session_id);
                    }
                }
            });
    }

    fn persist_session_sync(&mut self, fsync: bool) {
        let _guard = self.save_lock.lock().unwrap_or_else(|e| e.into_inner());
        let pending_async =
            self.saved_gen.load(Ordering::SeqCst) < self.save_gen.load(Ordering::SeqCst);
        let needs_write = self.session_dirty || pending_async || (fsync && self.unsynced_writes);
        if !needs_write || !has_persistable_entries(&self.session.entries) {
            return;
        }
        let saved = self
            .session
            .to_saved(&self.cwd, &self.selected_tools, self.created_at);
        let generation = self.save_gen.fetch_add(1, Ordering::SeqCst) + 1;
        match save_session_opts(&self.sessions_dir, &saved, fsync) {
            Ok(_) => {
                self.session_dirty = false;
                self.saved_gen.store(generation, Ordering::SeqCst);
                self.unsynced_writes = !fsync;
            }
            Err(e) => {
                log::warn!("Failed to persist session {}: {e}", saved.session_id);
            }
        }
    }

    fn trigger_prefix_warmup(&self) {
        if !self.engine_loaded
            || has_persistable_entries(&self.session.entries)
            || self.pending_prompt_after_load
            || self.streaming.active
            || !self.background_workers
        {
            return;
        }
        let c = self.client.clone();
        let payload = self.session.build_warmup_payload();
        let _ = thread::Builder::new()
            .name("chardx-warmup".to_string())
            .spawn(move || {
                let _ = c.warmup_prefix(&payload);
            });
    }

    fn apply_render_outcome(&mut self, out: UiRenderOutcome) {
        self.input_scroll_row = out.input_scroll_row;
        self.last_input_inner_w = out.input_inner_w;
    }

    fn notice(&mut self, level: NoticeLevel, msg: impl Into<String>) {
        self.session.entries.push(SessionEntry::Notice {
            text: msg.into(),
            level,
        });
    }

    fn trigger_lease_acquire(&mut self, force: bool, from_command: bool) {
        if !lease_enabled() {
            self.lease_held = true;
            self.engine_loaded = true;
            self.trigger_prefix_warmup();
            return;
        }
        if self.lease_in_flight {
            return;
        }
        self.lease_in_flight = true;
        if !self.engine_loaded {
            self.load_progress.state = "loading".to_string();
            if self.load_progress.stage == "idle" {
                self.load_progress.stage = "init".to_string();
            }
        }
        let c = self.client.clone();
        let cid = self.client_id.clone();
        let ttl = self.args.lease_ttl_s;
        let tx = self.tx.clone();
        if !self.background_workers {
            return;
        }
        let _ = thread::Builder::new()
            .name("chardx-lease".to_string())
            .spawn(move || {
                let res = c.acquire_lease(&cid, ttl, true, force, Duration::from_secs(180));
                let _ = tx.send(AppEvent::LeaseFinished {
                    result: Box::new(res),
                    from_command,
                });
            });
    }

    fn spawn_turn_stream(&mut self, payload: Value, cancel: CancelToken) {
        self.pending_turn_payload = Some(payload.clone());
        if !self.background_workers {
            return;
        }
        let c = self.client.clone();
        let tx = self.tx.clone();
        let _ = thread::Builder::new()
            .name("chardx-turn-stream".to_string())
            .spawn(move || {
                let tx_ev = tx.clone();
                match c.stream_response_with(&payload, &cancel, move |ev| {
                    tx_ev.send(AppEvent::TurnStream(ev)).is_ok()
                }) {
                    Err(err) => {
                        let _ = tx.send(AppEvent::TurnStreamFailed(err));
                    }
                    Ok(()) => {
                        let _ = tx.send(AppEvent::TurnStreamEnded);
                    }
                }
            });
    }

    fn retry_pending_vision_turn(&mut self, force_vision: bool) {
        let Some(mut payload) = self.pending_turn_payload.clone() else {
            self.start_model_turn();
            return;
        };
        if let Some(obj) = payload.as_object_mut() {
            if force_vision {
                obj.insert("force_vision".to_string(), Value::Bool(true));
            } else {
                obj.remove("force_vision");
            }
        }
        self.streaming = StreamingView {
            active: true,
            reasoning: String::new(),
            text: String::new(),
            active_tool: None,
        };
        self.cur_resp_id = None;
        self.cur_tool_calls.clear();
        self.cur_stop_reason = "completed".to_string();
        let cancel = CancelToken::new();
        self.active_abort = Some(cancel.clone());
        self.spawn_turn_stream(payload, cancel);
    }

    fn start_model_turn(&mut self) {
        if self.streaming.active || self.tool_running {
            return;
        }
        if !self.lease_held && lease_enabled() {
            self.pending_prompt_after_load = true;
            self.trigger_lease_acquire(false, false);
            return;
        }

        self.streaming = StreamingView {
            active: true,
            reasoning: String::new(),
            text: String::new(),
            active_tool: None,
        };
        self.cur_resp_id = None;
        self.cur_tool_calls.clear();
        self.cur_stop_reason = "completed".to_string();

        let cancel = CancelToken::new();
        self.active_abort = Some(cancel.clone());

        if let Some(rid) = self.session.latest_response_id().map(str::to_string) {
            if !self.background_workers {
                let payload = self.session.build_request_payload(Some(&rid));
                self.spawn_turn_stream(payload, cancel);
                return;
            }
            let c = self.client.clone();
            let tx = self.tx.clone();
            let _ = thread::Builder::new()
                .name("chardx-head-probe".to_string())
                .spawn(move || {
                    let resumable = if cancel.is_cancelled() {
                        false
                    } else {
                        c.head_response_resumable(&rid)
                    };
                    let _ = tx.send(AppEvent::HeadProbeDone { rid, resumable });
                });
        } else {
            let payload = self.session.build_request_payload(None);
            self.spawn_turn_stream(payload, cancel);
        }
    }

    fn kick_next_tool(&mut self) {
        if self.tool_running {
            return;
        }
        while let Some(tc) = self.pending_tools_queue.pop_front() {
            if is_read_only_tool(&tc.name) {
                let mut batch = vec![tc];
                while self
                    .pending_tools_queue
                    .front()
                    .is_some_and(|next| is_read_only_tool(&next.name))
                {
                    if let Some(next) = self.pending_tools_queue.pop_front() {
                        batch.push(next);
                    }
                }

                let mut ready_count = 0usize;
                let mut invalid_only: Vec<SessionEntry> = Vec::new();
                for call in &batch {
                    match validate_tool_call(
                        call,
                        &self.pending_tools_stop_reason,
                        &self.selected_tools,
                    ) {
                        Ok(_) => ready_count += 1,
                        Err(msg) => {
                            invalid_only.push(tool_error_entry(
                                call.call_id.clone(),
                                call.name.clone(),
                                msg,
                            ));
                        }
                    }
                }
                if ready_count == 0 {
                    self.session.entries.extend(invalid_only);
                    self.session_dirty = true;
                    continue;
                }

                let first_name = batch[0].name.clone();
                let label = if ready_count > 1 {
                    format!("{first_name} (x{ready_count})")
                } else {
                    first_name
                };
                self.tool_running = true;
                self.streaming = StreamingView {
                    active: true,
                    reasoning: String::new(),
                    text: String::new(),
                    active_tool: Some(label),
                };

                let stop_reason = self.pending_tools_stop_reason.clone();
                let selected_tools = self.selected_tools.clone();
                let cwd = self.cwd.clone();
                let allow_unconfirmed = self.args.allow_unconfirmed_writes;
                let tx = self.tx.clone();
                let cancel = CancelToken::new();
                self.active_abort = Some(cancel.clone());
                let abort = cancel.aborted_flag();
                let env = SessionToolEnv {
                    session_id: self.session.session_id.clone(),
                    provider: "qwen4".to_string(),
                    model: self.session.model_id.clone(),
                    reasoning_level: self.session.thinking_level.clone(),
                };

                let _ = thread::Builder::new()
                    .name("chardx-tool-batch".to_string())
                    .spawn(move || {
                        let results = execute_read_only_batch(
                            &batch,
                            &stop_reason,
                            &selected_tools,
                            &cwd,
                            &env,
                            allow_unconfirmed,
                            true,
                            Some(&abort),
                        );
                        let _ = tx.send(AppEvent::ToolBatchFinished(results));
                    });
                return;
            }

            let parsed_args = match validate_tool_call(
                &tc,
                &self.pending_tools_stop_reason,
                &self.selected_tools,
            ) {
                Ok(v) => v,
                Err(msg) => {
                    self.session
                        .entries
                        .push(tool_error_entry(tc.call_id, tc.name, msg));
                    self.session_dirty = true;
                    continue;
                }
            };

            self.tool_running = true;
            self.streaming = StreamingView {
                active: true,
                reasoning: String::new(),
                text: String::new(),
                active_tool: Some(tc.name.clone()),
            };

            let cwd = self.cwd.clone();
            let allow_unconfirmed = self.args.allow_unconfirmed_writes;
            let tx = self.tx.clone();
            let cancel = CancelToken::new();
            self.active_abort = Some(cancel.clone());
            let abort = cancel.aborted_flag();
            let env = SessionToolEnv {
                session_id: self.session.session_id.clone(),
                provider: "qwen4".to_string(),
                model: self.session.model_id.clone(),
                reasoning_level: self.session.thinking_level.clone(),
            };

            let _ = thread::Builder::new()
                .name("chardx-tool-exec".to_string())
                .spawn(move || {
                    let tx_approve = tx.clone();
                    let res = execute_tool_with_gate(
                        &tc.name,
                        &parsed_args,
                        &cwd,
                        &env,
                        allow_unconfirmed,
                        true,
                        Some(&abort),
                        move |prompt| {
                            let (rtx, rrx) = mpsc::sync_channel(1);
                            if tx_approve
                                .send(AppEvent::ApprovalRequested { prompt, reply: rtx })
                                .is_err()
                            {
                                return false;
                            }
                            rrx.recv().unwrap_or(false)
                        },
                    );

                    let _ = tx.send(AppEvent::ToolBatchFinished(vec![FinishedToolResult {
                        call_id: tc.call_id,
                        tool_name: tc.name,
                        output_value: res.to_responses_output_value(),
                        display_text: res.as_text(),
                        is_error: res.is_error,
                    }]));
                });
            return;
        }

        // All queued tool calls done -> send all tool results back to model in ONE prefill!
        self.start_model_turn();
    }

    fn push_prompt_history(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.prompt_history.last().map(String::as_str) != Some(text) {
            self.prompt_history.push(text.to_string());
            if self.prompt_history.len() > 200 {
                self.prompt_history.remove(0);
            }
        }
        self.history_idx = None;
        self.history_draft.clear();
    }

    fn handle_submit(&mut self) {
        let text = self.input.trim().to_string();
        self.input.clear();
        self.cursor_chars = 0;
        self.input_scroll_row = 0;
        self.history_idx = None;
        self.history_draft.clear();
        if text.is_empty() {
            return;
        }
        self.push_prompt_history(&text);
        if self.streaming.active || self.tool_running {
            self.notice(
                NoticeLevel::Warning,
                "Wait for current generation to finish (or press Esc to abort).",
            );
            return;
        }

        // Handle !!cmd (excluded from context) and !cmd (included in context)
        if let Some(cmd) = text.strip_prefix("!!") {
            self.run_bang(cmd.trim().to_string(), false);
            return;
        }
        if let Some(cmd) = text.strip_prefix('!') {
            self.run_bang(cmd.trim().to_string(), true);
            return;
        }

        // Slash commands
        if let Some(rest) = text.strip_prefix('/') {
            self.handle_slash_command(rest.trim());
            return;
        }

        self.session.entries.push(SessionEntry::User { text });
        self.session_dirty = true;
        self.start_model_turn();
    }

    fn run_bang(&mut self, command: String, include_in_context: bool) {
        if command.is_empty() {
            return;
        }
        self.tool_running = true;
        self.streaming = StreamingView {
            active: true,
            reasoning: String::new(),
            text: String::new(),
            active_tool: Some(format!("!{command}")),
        };
        let cwd = self.cwd.clone();
        let env = SessionToolEnv {
            session_id: self.session.session_id.clone(),
            provider: "qwen4".to_string(),
            model: self.session.model_id.clone(),
            reasoning_level: self.session.thinking_level.clone(),
        };
        let cancel = CancelToken::new();
        self.active_abort = Some(cancel.clone());
        let abort = cancel.aborted_flag();
        let tx = self.tx.clone();
        let _ = thread::Builder::new()
            .name("chardx-bang".to_string())
            .spawn(move || {
                let (output, _code, is_error) =
                    run_user_bang_command(&command, &cwd, &env, Some(&abort));
                let _ = tx.send(AppEvent::BangFinished {
                    command,
                    output,
                    include_in_context,
                    is_error,
                });
            });
    }

    fn handle_slash_command(&mut self, raw: &str) {
        let mut parts = raw.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
        let arg = parts.next().map(str::trim).unwrap_or("");

        match cmd.as_str() {
            "quit" | "exit" | "q" => {
                self.should_quit = true;
            }
            "load" => {
                self.trigger_lease_acquire(false, true);
            }
            "unload" => {
                self.lease_held = false;
                self.engine_loaded = false;
                let c = self.client.clone();
                let tx = self.tx.clone();
                let _ = thread::Builder::new()
                    .name("chardx-unload".to_string())
                    .spawn(move || {
                        let res = c.unload_engine();
                        let _ = tx.send(AppEvent::UnloadFinished(res));
                    });
            }
            "new" | "clear" => {
                self.persist_session_sync(false);
                self.session.reset();
                self.session_dirty = false;
                self.unsynced_writes = false;
                self.modal_cache.clear();
                self.force_full_rebuild = true;
                self.created_at = now_unix_secs();
                self.metrics.used_tokens = 0;
                self.metrics.cached_tokens = 0;
                self.metrics.output_tokens = 0;
                let msg = if cmd == "clear" {
                    "Session cleared."
                } else {
                    "New session started."
                };
                self.notice(NoticeLevel::Info, msg);
                self.trigger_prefix_warmup();
            }
            "resume" => {
                self.handle_resume_command(arg);
            }
            "thinking" => {
                if arg.is_empty() {
                    self.notice(
                        NoticeLevel::Info,
                        format!("Thinking level: {}", self.session.thinking_level),
                    );
                } else {
                    let low = arg.to_ascii_lowercase();
                    if matches!(
                        low.as_str(),
                        "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
                    ) {
                        self.session.thinking_level = clamp_thinking_level(&low).to_string();
                        if has_persistable_entries(&self.session.entries) {
                            self.session_dirty = true;
                        }
                        self.notice(
                            NoticeLevel::Info,
                            format!("Thinking level: {}", self.session.thinking_level),
                        );
                    } else {
                        self.notice(
                            NoticeLevel::Error,
                            format!(
                                "Unknown thinking level \"{arg}\". Available levels: off, minimal, low, medium, high, xhigh, max"
                            ),
                        );
                    }
                }
            }
            "compact" => {
                let custom = if arg.is_empty() { None } else { Some(arg) };
                let Some((req, file_tags)) = self.session.build_compaction_request(custom) else {
                    self.notice(NoticeLevel::Warning, "Nothing to compact yet.");
                    return;
                };
                self.streaming = StreamingView {
                    active: true,
                    reasoning: String::new(),
                    text: String::new(),
                    active_tool: Some("compact".to_string()),
                };
                let c = self.client.clone();
                let tx = self.tx.clone();
                let cancel = CancelToken::new();
                self.active_abort = Some(cancel.clone());
                let _ = thread::Builder::new()
                    .name("chardx-compact".to_string())
                    .spawn(move || {
                        let mut summary = String::new();
                        let mut stream_err: Option<String> = None;
                        let res = c.stream_response_with(&req, &cancel, |ev| match ev {
                            ResponseStreamEvent::TextDelta(d) => {
                                summary.push_str(&d);
                                true
                            }
                            ResponseStreamEvent::Error(e) => {
                                stream_err = Some(e);
                                false
                            }
                            _ => true,
                        });
                        if let Some(e) = stream_err {
                            let _ = tx.send(AppEvent::CompactionFinished(Err(e)));
                        } else if let Err(e) = res {
                            let _ = tx.send(AppEvent::CompactionFinished(Err(e.to_string())));
                        } else {
                            let _ = tx.send(AppEvent::CompactionFinished(Ok((summary, file_tags))));
                        }
                    });
            }
            "session" => {
                let rid = self
                    .session
                    .latest_response_id()
                    .unwrap_or("(none)");
                let max_ctx = if self.metrics.max_ctx > 0 {
                    self.metrics.max_ctx
                } else {
                    self.session.context_window
                };
                self.notice(
                    NoticeLevel::Info,
                    format!(
                        "Session: {}\nModel: {} (think={})\nDaemon: {}\nEngine loaded: {} (lease={})\nLast response_id: {}\nContext: {} / {} tokens ({:.1}%)",
                        self.session.session_id,
                        self.session.model_id,
                        self.session.thinking_level,
                        self.client.base_url(),
                        self.engine_loaded,
                        self.lease_held,
                        rid,
                        self.metrics.used_tokens,
                        max_ctx,
                        (self.metrics.used_tokens as f64) / (max_ctx.max(1) as f64) * 100.0,
                    ),
                );
            }
            "tools" => {
                self.notice(NoticeLevel::Info, format!("Active tools: {}", self.args.tools));
            }
            "help" | "h" | "?" => {
                self.notice(NoticeLevel::Info, HELP_TEXT);
            }
            other => {
                self.notice(
                    NoticeLevel::Warning,
                    format!("Unknown command '/{other}'. Run /help for available commands."),
                );
            }
        }
    }

    fn handle_resume_command(&mut self, arg: &str) {
        if arg.is_empty() {
            let sessions_dir = self.sessions_dir.clone();
            let cwd = self.cwd.clone();
            let client = self.client.clone();
            let tx = self.tx.clone();
            if !self.background_workers {
                let sessions = list_sessions(&sessions_dir, Some(&cwd));
                let ids = sessions.iter().take(15).map(|s| s.session_id.clone()).collect();
                let text = format_resume_notice(
                    &sessions[..sessions.len().min(15)],
                    &vec![false; sessions.len().min(15)],
                    &cwd,
                );
                self.last_resume_list = ids;
                self.notice(NoticeLevel::Info, text);
                return;
            }
            let _ = thread::Builder::new()
                .name("chardx-resume-list".to_string())
                .spawn(move || {
                    let sessions: Vec<SavedSession> = list_sessions(&sessions_dir, Some(&cwd))
                        .into_iter()
                        .take(15)
                        .collect();
                    let cached_flags = probe_sessions_cached(&client, &sessions);
                    let ids = sessions.iter().map(|s| s.session_id.clone()).collect();
                    let text = format_resume_notice(&sessions, &cached_flags, &cwd);
                    let _ = tx.send(AppEvent::ResumeListReady { text, ids });
                });
            return;
        }

        if !self.background_workers {
            let target_id = if let Ok(num) = arg.parse::<usize>()
                && num >= 1
            {
                if let Some(id) = self.last_resume_list.get(num - 1) {
                    id.clone()
                } else {
                    let sessions = list_sessions(&self.sessions_dir, Some(&self.cwd));
                    match sessions.get(num - 1) {
                        Some(s) => s.session_id.clone(),
                        None => {
                            self.notice(
                                NoticeLevel::Error,
                                format!(
                                    "Session #{num} not found ({} saved sessions for this directory).",
                                    sessions.len()
                                ),
                            );
                            return;
                        }
                    }
                }
            } else {
                arg.to_string()
            };

            let saved = match load_session(&self.sessions_dir, &target_id) {
                Ok(s) => s,
                Err(e) => {
                    self.notice(NoticeLevel::Error, e);
                    return;
                }
            };
            self.apply_resumed_session(saved, false);
            return;
        }

        let sessions_dir = self.sessions_dir.clone();
        let cwd = self.cwd.clone();
        let arg_owned = arg.to_string();
        let cached_list = self.last_resume_list.clone();
        let client = self.client.clone();
        let tx = self.tx.clone();
        let _ = thread::Builder::new()
            .name("chardx-resume-load".to_string())
            .spawn(move || {
                let target_id = if let Ok(num) = arg_owned.parse::<usize>()
                    && num >= 1
                {
                    if let Some(id) = cached_list.get(num - 1) {
                        id.clone()
                    } else {
                        let sessions = list_sessions(&sessions_dir, Some(&cwd));
                        match sessions.get(num - 1) {
                            Some(s) => s.session_id.clone(),
                            None => {
                                let _ = tx.send(AppEvent::ResumeLoadError(format!(
                                    "Session #{num} not found ({} saved sessions for this directory).",
                                    sessions.len()
                                )));
                                return;
                            }
                        }
                    }
                } else {
                    arg_owned
                };

                match load_session(&sessions_dir, &target_id) {
                    Ok(saved) => {
                        let cached = probe_session_cached(&client, &saved);
                        let _ = tx.send(AppEvent::ResumeLoaded {
                            saved: Box::new(saved),
                            cached,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(AppEvent::ResumeLoadError(e));
                    }
                }
            });
    }

    fn apply_resumed_session(&mut self, saved: SavedSession, cached: bool) {
        self.persist_session_sync(false);
        let short_id = short_session_id(&saved.session_id).to_string();
        let created = if saved.created_at > 0 {
            saved.created_at
        } else {
            now_unix_secs()
        };
        let system_prompt = self.session.system_prompt.clone();
        let tools = self.session.tools.clone();
        let context_window = self.session.context_window;
        let max_tokens = self.session.max_tokens;
        self.session = SessionState::from_saved(
            saved,
            &self.args.model,
            context_window,
            max_tokens,
            system_prompt,
            tools,
        );
        self.session_dirty = false;
        self.unsynced_writes = false;
        self.modal_cache.clear();
        self.force_full_rebuild = true;
        self.created_at = created;
        self.metrics.used_tokens = 0;
        self.metrics.cached_tokens = 0;
        self.metrics.output_tokens = 0;
        let badge = if cached {
            "[cached] - instant KV/GDN resume"
        } else {
            "[replay] - will replay history using prefix cache"
        };
        self.notice(
            NoticeLevel::Info,
            format!("Resumed session {short_id} ({badge})."),
        );
    }

    fn handle_key(&mut self, key: KeyEvent) {
        if key.kind == KeyEventKind::Release {
            return;
        }

        // Modal intercepts all keys
        if let Some(modal) = self.modal.clone() {
            match modal {
                ActiveModal::LowRam {
                    check,
                    for_vision,
                    mut selected,
                } => match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        selected = selected.saturating_sub(1);
                        self.modal = Some(ActiveModal::LowRam {
                            check,
                            for_vision,
                            selected,
                        });
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        selected = (selected + 1).min(2);
                        self.modal = Some(ActiveModal::LowRam {
                            check,
                            for_vision,
                            selected,
                        });
                    }
                    KeyCode::Char('1') => {
                        self.modal = None;
                        if for_vision {
                            self.retry_pending_vision_turn(false);
                        } else {
                            self.trigger_lease_acquire(false, false);
                        }
                    }
                    KeyCode::Char('2') => {
                        self.modal = None;
                        if for_vision {
                            self.retry_pending_vision_turn(true);
                        } else {
                            self.trigger_lease_acquire(true, false);
                        }
                    }
                    KeyCode::Char('3') | KeyCode::Esc => {
                        self.modal = None;
                        if for_vision {
                            self.pending_turn_payload = None;
                            self.notice(
                                NoticeLevel::Warning,
                                "Vision load cancelled. Free RAM and resend to process images.",
                            );
                        } else {
                            self.pending_prompt_after_load = false;
                            self.notice(
                                NoticeLevel::Warning,
                                "Qwen4 not loaded. Free RAM and run /load or send a message to retry.",
                            );
                        }
                    }
                    KeyCode::Enter => {
                        self.modal = None;
                        match (for_vision, selected) {
                            (true, 0) => self.retry_pending_vision_turn(false),
                            (true, 1) => self.retry_pending_vision_turn(true),
                            (true, _) => {
                                self.pending_turn_payload = None;
                                self.notice(
                                    NoticeLevel::Warning,
                                    "Vision load cancelled. Free RAM and resend to process images.",
                                );
                            }
                            (false, 0) => self.trigger_lease_acquire(false, false),
                            (false, 1) => self.trigger_lease_acquire(true, false),
                            (false, _) => {
                                self.pending_prompt_after_load = false;
                                self.notice(
                                    NoticeLevel::Warning,
                                    "Qwen4 not loaded. Free RAM and run /load or send a message to retry.",
                                );
                            }
                        }
                    }
                    _ => {}
                },
                ActiveModal::ApproveTool { .. } => match key.code {
                    KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                        self.modal = None;
                        if let Some(tx) = self.pending_approval_reply.take() {
                            let _ = tx.send(true);
                        }
                    }
                    KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                        self.modal = None;
                        if let Some(tx) = self.pending_approval_reply.take() {
                            let _ = tx.send(false);
                        }
                    }
                    _ => {}
                },
            }
            return;
        }

        // Global shortcuts
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c') => {
                    if self.streaming.active || self.tool_running {
                        if let Some(ab) = &self.active_abort {
                            ab.cancel();
                        }
                    } else if !self.input.is_empty() {
                        self.input.clear();
                        self.cursor_chars = 0;
                        self.input_scroll_row = 0;
                        self.history_idx = None;
                    } else {
                        self.should_quit = true;
                    }
                    return;
                }
                KeyCode::Char('d') => {
                    self.should_quit = true;
                    return;
                }
                KeyCode::Char('t') => {
                    self.show_thinking = !self.show_thinking;
                    return;
                }
                KeyCode::Char('o') => {
                    self.show_tool_output = !self.show_tool_output;
                    return;
                }
                KeyCode::Char('u') => {
                    self.input.clear();
                    self.cursor_chars = 0;
                    self.input_scroll_row = 0;
                    self.history_idx = None;
                    return;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Esc => {
                if (self.streaming.active || self.tool_running)
                    && let Some(ab) = &self.active_abort
                {
                    ab.cancel();
                }
            }
            KeyCode::PageUp | KeyCode::PageDown => {
                // Terminal emulator natively owns scrollback in normal buffer mode.
            }
            KeyCode::Up => {
                if !self.input.is_empty() {
                    let w = self.last_input_inner_w.max(1);
                    if layout_input(&self.input, self.cursor_chars, w).rows.len() > 1
                        && let Some(next_cursor) =
                            move_cursor_row(&self.input, self.cursor_chars, w, -1)
                    {
                        self.cursor_chars = next_cursor;
                        return;
                    }
                }
                if !self.prompt_history.is_empty() {
                    let next_idx = match self.history_idx {
                        None => {
                            self.history_draft = self.input.clone();
                            self.prompt_history.len() - 1
                        }
                        Some(0) => 0,
                        Some(i) => i - 1,
                    };
                    self.history_idx = Some(next_idx);
                    self.input = self.prompt_history[next_idx].clone();
                    self.cursor_chars = self.input.chars().count();
                    self.input_scroll_row = 0;
                }
            }
            KeyCode::Down => {
                if !self.input.is_empty() {
                    let w = self.last_input_inner_w.max(1);
                    if layout_input(&self.input, self.cursor_chars, w).rows.len() > 1
                        && let Some(next_cursor) =
                            move_cursor_row(&self.input, self.cursor_chars, w, 1)
                    {
                        self.cursor_chars = next_cursor;
                        return;
                    }
                }
                if let Some(i) = self.history_idx {
                    if i + 1 < self.prompt_history.len() {
                        let next_idx = i + 1;
                        self.history_idx = Some(next_idx);
                        self.input = self.prompt_history[next_idx].clone();
                    } else {
                        self.history_idx = None;
                        self.input = std::mem::take(&mut self.history_draft);
                    }
                    self.cursor_chars = self.input.chars().count();
                    self.input_scroll_row = 0;
                }
            }
            KeyCode::Enter => {
                if key.modifiers.contains(KeyModifiers::SHIFT)
                    || key.modifiers.contains(KeyModifiers::ALT)
                {
                    let byte_idx = self
                        .input
                        .char_indices()
                        .nth(self.cursor_chars)
                        .map(|(i, _)| i)
                        .unwrap_or(self.input.len());
                    self.input.insert(byte_idx, '\n');
                    self.cursor_chars += 1;
                    self.history_idx = None;
                } else {
                    self.handle_submit();
                }
            }
            KeyCode::Left => {
                self.cursor_chars = self.cursor_chars.saturating_sub(1);
            }
            KeyCode::Right => {
                let len = self.input.chars().count();
                self.cursor_chars = (self.cursor_chars + 1).min(len);
            }
            KeyCode::Home => self.cursor_chars = 0,
            KeyCode::End => self.cursor_chars = self.input.chars().count(),
            KeyCode::Backspace => {
                if self.cursor_chars > 0 {
                    let target = self.cursor_chars - 1;
                    if let Some((byte_idx, _)) = self.input.char_indices().nth(target) {
                        self.input.remove(byte_idx);
                        self.cursor_chars -= 1;
                        self.history_idx = None;
                    }
                }
            }
            KeyCode::Delete => {
                if let Some((byte_idx, _)) = self.input.char_indices().nth(self.cursor_chars) {
                    self.input.remove(byte_idx);
                    self.history_idx = None;
                }
            }
            KeyCode::Char(c) => {
                if c.is_control() {
                    return;
                }
                let byte_idx = self
                    .input
                    .char_indices()
                    .nth(self.cursor_chars)
                    .map(|(i, _)| i)
                    .unwrap_or(self.input.len());
                self.input.insert(byte_idx, c);
                self.cursor_chars += 1;
                self.history_idx = None;
            }
            _ => {}
        }
    }

    fn handle_paste(&mut self, data: &str) {
        if self.modal.is_some() {
            return;
        }
        // Terminals often translate pasted newlines to bare `\r` inside bracketed paste;
        // normalize CRLF and bare CR to `\n` before sanitizing so multi-line pastes keep all lines.
        let normalized = data.replace("\r\n", "\n").replace('\r', "\n");
        let clean = crate::util::sanitize_for_tui(&normalized);
        if clean.is_empty() {
            return;
        }
        let byte_idx = self
            .input
            .char_indices()
            .nth(self.cursor_chars)
            .map(|(i, _)| i)
            .unwrap_or(self.input.len());
        self.input.insert_str(byte_idx, &clean);
        self.cursor_chars += clean.chars().count();
        self.history_idx = None;
    }

    fn handle_app_event(&mut self, ev: AppEvent) -> bool {
        match ev {
            AppEvent::Terminal(_) | AppEvent::TerminalClosed | AppEvent::SignalQuit => false,
            AppEvent::Progress(p) => {
                self.engine_loaded = p.loaded;
                self.load_progress = p.progress;
                true
            }
            AppEvent::LeaseFinished {
                result,
                from_command,
            } => {
                self.lease_in_flight = false;
                match *result {
                    Ok(status) => {
                        self.engine_loaded = status.loaded;
                        self.lease_held = status.loaded;
                        self.load_progress = status.load_progress;
                        if status.metrics.max_ctx > 0 {
                            self.metrics.max_ctx = status.metrics.max_ctx;
                        }
                        if from_command {
                            self.notice(NoticeLevel::Info, "Qwen4 weights loaded and ready.");
                        }
                        if self.pending_prompt_after_load && self.lease_held {
                            self.pending_prompt_after_load = false;
                            self.start_model_turn();
                        } else if status.loaded {
                            self.trigger_prefix_warmup();
                        }
                    }
                    Err(LeaseError::InsufficientMemory {
                        check, for_vision, ..
                    }) => {
                        self.load_progress.state = "idle".to_string();
                        self.modal = Some(ActiveModal::LowRam {
                            check,
                            for_vision,
                            selected: 0,
                        });
                    }
                    Err(err) => {
                        self.load_progress.state = "error".to_string();
                        self.load_progress.error = Some(err.to_string());
                        self.pending_prompt_after_load = false;
                        self.notice(NoticeLevel::Warning, err.to_string());
                    }
                }
                true
            }
            AppEvent::HeartbeatStatus(loaded) => {
                if !loaded && self.lease_held {
                    self.lease_held = false;
                    self.engine_loaded = false;
                    true
                } else {
                    false
                }
            }
            AppEvent::UnloadFinished(res) => {
                match res {
                    Ok(true) => {
                        self.notice(NoticeLevel::Info, "Qwen4 weights unloaded (RAM freed).");
                    }
                    Ok(false) => {
                        self.notice(NoticeLevel::Info, "Qwen4 weights were already unloaded.");
                    }
                    Err(e) => self.notice(NoticeLevel::Error, e),
                }
                true
            }
            AppEvent::HeadProbeDone { rid, resumable } => {
                let was_aborted = self
                    .active_abort
                    .as_ref()
                    .map(CancelToken::is_cancelled)
                    .unwrap_or(false);
                if was_aborted || !self.streaming.active {
                    self.streaming = StreamingView::default();
                    self.active_abort = None;
                    return true;
                }
                let prev = if resumable { Some(rid.as_str()) } else { None };
                let payload = self.session.build_request_payload(prev);
                let cancel = self.active_abort.clone().unwrap_or_default();
                self.spawn_turn_stream(payload, cancel);
                false
            }
            AppEvent::TurnStream(sev) => {
                match sev {
                    ResponseStreamEvent::Created(id) => self.cur_resp_id = Some(id),
                    ResponseStreamEvent::ReasoningDelta(d) => {
                        self.streaming.reasoning.push_str(&d);
                    }
                    ResponseStreamEvent::TextDelta(d) => {
                        self.streaming.text.push_str(&d);
                    }
                    ResponseStreamEvent::ToolCallDone(tc) => {
                        self.cur_tool_calls.push(tc);
                    }
                    ResponseStreamEvent::Metrics(m) => {
                        self.metrics = m;
                    }
                    ResponseStreamEvent::Completed(resp) => {
                        if let Some(id) = resp.get("id").and_then(|v| v.as_str()) {
                            self.cur_resp_id = Some(id.to_string());
                        }
                        self.update_metrics_from_response(&resp);
                        self.cur_stop_reason = "completed".to_string();
                    }
                    ResponseStreamEvent::Incomplete(resp) => {
                        if let Some(id) = resp.get("id").and_then(|v| v.as_str()) {
                            self.cur_resp_id = Some(id.to_string());
                        }
                        self.update_metrics_from_response(&resp);
                        self.cur_stop_reason = resp
                            .get("incomplete_details")
                            .and_then(|d| d.get("reason"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("incomplete")
                            .to_string();
                    }
                    ResponseStreamEvent::InsufficientVisionMemory(check) => {
                        self.cur_stop_reason = "vision_ram".to_string();
                        self.modal = Some(ActiveModal::LowRam {
                            check,
                            for_vision: true,
                            selected: 0,
                        });
                    }
                    ResponseStreamEvent::Error(e) => {
                        self.cur_stop_reason = "error".to_string();
                        self.notice(NoticeLevel::Error, e);
                    }
                }
                true
            }
            AppEvent::TurnStreamFailed(err) => {
                self.streaming = StreamingView::default();
                self.active_abort = None;
                match err {
                    LeaseError::InsufficientMemory {
                        check,
                        for_vision: true,
                        ..
                    } => {
                        self.modal = Some(ActiveModal::LowRam {
                            check,
                            for_vision: true,
                            selected: 0,
                        });
                    }
                    LeaseError::InsufficientMemory {
                        check,
                        for_vision: false,
                        ..
                    } => {
                        self.pending_prompt_after_load = true;
                        self.modal = Some(ActiveModal::LowRam {
                            check,
                            for_vision: false,
                            selected: 0,
                        });
                    }
                    other => {
                        self.pending_turn_payload = None;
                        self.notice(NoticeLevel::Error, other.to_string());
                    }
                }
                true
            }
            AppEvent::TurnStreamEnded => {
                let was_aborted = self
                    .active_abort
                    .as_ref()
                    .map(CancelToken::is_cancelled)
                    .unwrap_or(false);
                self.active_abort = None;
                self.streaming.active = false;

                if self.cur_stop_reason == "vision_ram" {
                    self.streaming.reasoning.clear();
                    self.streaming.text.clear();
                    self.cur_tool_calls.clear();
                    return true;
                }
                self.pending_turn_payload = None;

                let reasoning = std::mem::take(&mut self.streaming.reasoning);
                let text = std::mem::take(&mut self.streaming.text);
                let calls = std::mem::take(&mut self.cur_tool_calls);
                let stop_reason = if was_aborted {
                    "aborted".to_string()
                } else {
                    self.cur_stop_reason.clone()
                };

                let will_run_tools = !was_aborted
                    && stop_reason != "error"
                    && stop_reason != "cancelled"
                    && stop_reason != "oom_kv_pages"
                    && !calls.is_empty();

                if !reasoning.is_empty() || !text.is_empty() || !calls.is_empty() {
                    self.session.entries.push(SessionEntry::Assistant {
                        response_id: self.cur_resp_id.take(),
                        reasoning,
                        text,
                        tool_calls: calls.clone(),
                        stop_reason: stop_reason.clone(),
                    });
                    self.session_dirty = true;
                    if !will_run_tools {
                        self.persist_session_async();
                    }
                }

                if stop_reason == "oom_kv_pages" {
                    self.notice(
                        NoticeLevel::Warning,
                        "Context ran out of KV cache pages. Run /compact or /new before continuing.",
                    );
                } else if will_run_tools {
                    self.pending_tools_stop_reason = stop_reason;
                    self.pending_tools_queue = calls.into();
                    self.kick_next_tool();
                }
                true
            }
            AppEvent::ApprovalRequested { prompt, reply } => {
                self.pending_approval_reply = Some(reply);
                self.modal = Some(ActiveModal::ApproveTool { prompt });
                true
            }
            AppEvent::ToolBatchFinished(results) => {
                let was_aborted = self
                    .active_abort
                    .as_ref()
                    .map(CancelToken::is_cancelled)
                    .unwrap_or(false);
                self.tool_running = false;
                self.streaming.active = false;
                self.streaming.active_tool = None;
                self.active_abort = None;
                for res in results {
                    self.session.entries.push(SessionEntry::ToolResult {
                        call_id: res.call_id,
                        tool_name: res.tool_name,
                        output_value: res.output_value,
                        display_text: res.display_text,
                        is_error: res.is_error,
                    });
                }
                self.session_dirty = true;
                if was_aborted {
                    // Record aborted results for any remaining queued tool calls so there are
                    // no orphaned function_call items, and do NOT trigger a new model turn.
                    let remaining = std::mem::take(&mut self.pending_tools_queue);
                    for rem in remaining {
                        let msg = "Operation aborted".to_string();
                        self.session.entries.push(SessionEntry::ToolResult {
                            call_id: rem.call_id,
                            tool_name: rem.name,
                            output_value: Value::String(msg.clone()),
                            display_text: msg,
                            is_error: true,
                        });
                    }
                    self.persist_session_async();
                    self.notice(NoticeLevel::Warning, "Tool execution aborted.");
                } else {
                    self.kick_next_tool();
                }
                true
            }
            AppEvent::CompactionFinished(res) => {
                self.streaming.active = false;
                self.streaming.active_tool = None;
                self.active_abort = None;
                match res {
                    Ok((summary, file_tags)) => {
                        let full = format!("{}{}", summary.trim(), file_tags);
                        self.session.entries.push(SessionEntry::Compaction { summary: full });
                        self.session_dirty = true;
                        self.persist_session_async();
                        self.notice(
                            NoticeLevel::Info,
                            "Context compacted. Next turn will start a fresh checkpoint from summary.",
                        );
                    }
                    Err(e) => self.notice(NoticeLevel::Error, format!("Compaction failed: {e}")),
                }
                true
            }
            AppEvent::BangFinished {
                command,
                output,
                include_in_context,
                is_error,
            } => {
                self.tool_running = false;
                self.streaming.active = false;
                self.streaming.active_tool = None;
                self.active_abort = None;
                if include_in_context {
                    let formatted = if output == "(no output)" || output.is_empty() {
                        format!("Ran `{command}`\n(no output)")
                    } else {
                        format!("Ran `{command}`\n```\n{output}\n```")
                    };
                    self.session.entries.push(SessionEntry::User { text: formatted });
                    self.session_dirty = true;
                    self.persist_session_async();
                } else {
                    let lvl = if is_error {
                        NoticeLevel::Warning
                    } else {
                        NoticeLevel::Info
                    };
                    self.notice(lvl, format!("$ {command}\n{output}"));
                }
                true
            }
            AppEvent::ResumeListReady { text, ids } => {
                self.last_resume_list = ids;
                self.notice(NoticeLevel::Info, text);
                true
            }
            AppEvent::ResumeLoaded { saved, cached } => {
                self.apply_resumed_session(*saved, cached);
                true
            }
            AppEvent::ResumeLoadError(err) => {
                self.notice(NoticeLevel::Error, err);
                true
            }
        }
    }

    fn update_metrics_from_response(&mut self, resp: &Value) {
        if let Some(meta) = resp.get("metadata") {
            if let Some(pos) = meta
                .get("used_tokens")
                .or_else(|| meta.get("slot_pos"))
                .and_then(|v| v.as_u64())
            {
                self.metrics.used_tokens = pos as usize;
            }
            if let Some(mc) = meta.get("max_ctx").and_then(|v| v.as_u64()) {
                self.metrics.max_ctx = mc as usize;
            }
            if let Some(c) = meta.get("cached_tokens").and_then(|v| v.as_u64()) {
                self.metrics.cached_tokens = c as usize;
            }
            if let Some(p) = meta.get("prefill_tps").and_then(|v| v.as_f64()) {
                self.metrics.prefill_tps = p;
            }
            if let Some(d) = meta.get("decode_tps").and_then(|v| v.as_f64()) {
                self.metrics.decode_tps = d;
                self.metrics.live_tps = d;
            }
        }
    }
}

fn probe_session_cached(client: &DaemonClient, session: &SavedSession) -> bool {
    match session.latest_response_id.as_deref() {
        Some(rid) if !rid.is_empty() => client.head_response_resumable(rid),
        _ => false,
    }
}

fn probe_sessions_cached(client: &DaemonClient, sessions: &[SavedSession]) -> Vec<bool> {
    thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .iter()
            .map(|s| {
                let rid = s.latest_response_id.as_deref();
                scope.spawn(move || match rid {
                    Some(id) if !id.is_empty() => client.head_response_resumable(id),
                    _ => false,
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(false))
            .collect()
    })
}

fn shorten_home_path(path: &str) -> String {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
        && let Some(rest) = path.strip_prefix(&home)
    {
        if rest.is_empty() {
            return "~".to_string();
        }
        if rest.starts_with('/') {
            return format!("~{rest}");
        }
    }
    path.to_string()
}

fn format_session_row(
    idx: usize,
    s: &SavedSession,
    cached: bool,
    now: u64,
    include_cwd: bool,
) -> String {
    let ts = format_timestamp_short(s.updated_at);
    let age = format_relative_age(s.updated_at, now);
    let badge = if cached { "[cached]" } else { "[replay]" };
    let turns = count_turns(&s.entries);
    let turn_word = if turns == 1 { "turn" } else { "turns" };
    let short_id = short_session_id(&s.session_id);
    if include_cwd {
        let cwd_disp = shorten_home_path(&s.cwd);
        format!(
            "  [{idx}] {ts} ({age})  {badge}  {turns} {turn_word}  [{cwd_disp}]  \"{}\"  ({short_id})",
            s.title
        )
    } else {
        format!(
            "  [{idx}] {ts} ({age})  {badge}  {turns} {turn_word}  \"{}\"  ({short_id})",
            s.title
        )
    }
}

fn format_resume_notice(
    sessions: &[SavedSession],
    cached_flags: &[bool],
    cwd: &std::path::Path,
) -> String {
    if sessions.is_empty() {
        return format!("No saved sessions found for {}.", cwd.display());
    }
    let now = now_unix_secs();
    let mut lines = Vec::with_capacity(sessions.len() + 2);
    lines.push(format!("Saved sessions for {}:", shorten_home_path(&cwd.to_string_lossy())));
    for (i, s) in sessions.iter().enumerate() {
        let cached = cached_flags.get(i).copied().unwrap_or(false);
        lines.push(format_session_row(i + 1, s, cached, now, false));
    }
    lines.push("Use /resume <number|id> to switch session.".to_string());
    lines.join("\n")
}

pub fn run_tui(args: ChatArgs) -> Result<(), String> {
    run_tui_with_session(args, None)
}

pub fn run_resume(args: ResumeArgs) -> Result<(), String> {
    let cwd = std::env::current_dir().map_err(|e| format!("Failed to get cwd: {e}"))?;
    let sessions_dir = default_sessions_dir();
    let client = DaemonClient::new(&args.chat.url)?;

    if let Some(ref id) = args.session {
        let saved = load_session(&sessions_dir, id)?;
        let cached = probe_session_cached(&client, &saved);
        return run_tui_with_session(args.chat, Some((saved, Some(cached))));
    }

    let cwd_filter = if args.all { None } else { Some(cwd.as_path()) };
    let sessions = list_sessions(&sessions_dir, cwd_filter);
    if sessions.is_empty() {
        return Err(if args.all {
            format!("No saved sessions found in {}.", sessions_dir.display())
        } else {
            format!(
                "No saved sessions found for {}. Use `chardx resume --all` to list sessions from all directories.",
                cwd.display()
            )
        });
    }

    if args.last {
        let saved = sessions.into_iter().next().unwrap();
        let cached = probe_session_cached(&client, &saved);
        return run_tui_with_session(args.chat, Some((saved, Some(cached))));
    }

    let shown: Vec<SavedSession> = sessions.into_iter().take(20).collect();
    let cached_flags = probe_sessions_cached(&client, &shown);
    let now = now_unix_secs();

    if args.all {
        println!("Saved sessions (all directories):");
    } else {
        println!(
            "Saved sessions for {}:",
            shorten_home_path(&cwd.to_string_lossy())
        );
    }
    for (i, s) in shown.iter().enumerate() {
        let cached = cached_flags.get(i).copied().unwrap_or(false);
        println!("{}", format_session_row(i + 1, s, cached, now, args.all));
    }

    print!("Select session [1-{}, Enter=1, q=cancel]: ", shown.len());
    io::stdout()
        .flush()
        .map_err(|e| format!("Failed to flush stdout: {e}"))?;

    let mut line = String::new();
    io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("Failed to read selection: {e}"))?;
    let trimmed = line.trim();
    if matches!(trimmed, "q" | "Q" | "quit" | "cancel") {
        return Ok(());
    }

    let (selected, cached) = if trimmed.is_empty() {
        (shown[0].clone(), cached_flags[0])
    } else if let Ok(num) = trimmed.parse::<usize>()
        && num >= 1
        && num <= shown.len()
    {
        (shown[num - 1].clone(), cached_flags[num - 1])
    } else {
        let saved = load_session(&sessions_dir, trimmed)?;
        let c = probe_session_cached(&client, &saved);
        (saved, c)
    };

    run_tui_with_session(args.chat, Some((selected, Some(cached))))
}

pub fn run_tui_with_session(
    args: ChatArgs,
    initial_session: Option<(SavedSession, Option<bool>)>,
) -> Result<(), String> {
    if let Some(prompt_text) = args.print.clone() {
        return run_headless_print(args, prompt_text);
    }

    let cwd = std::env::current_dir().map_err(|e| format!("Failed to get cwd: {e}"))?;
    let sessions_dir = default_sessions_dir();
    let client = DaemonClient::new(&args.url)?;

    let (app_tx, app_rx) = mpsc::channel::<AppEvent>();

    // Subscribe to daemon weight-loading progress SSE stream before acquiring lease
    let app_tx_prog = app_tx.clone();
    let prog_handle =
        client.spawn_progress_subscriber_fn(move |ev| app_tx_prog.send(AppEvent::Progress(ev)).is_ok());

    let mut rt = TuiRuntime::new(
        args.clone(),
        cwd,
        client.clone(),
        app_tx.clone(),
        sessions_dir,
        initial_session,
        true,
    );

    // Eagerly acquire lease on session start (renders progress bar smoothly!)
    rt.trigger_lease_acquire(false, false);

    // Setup normal-buffer inline terminal (raw mode + bracketed paste + panic hook restoration)
    let mut term_guard = InlineTerminalGuard::enter()?;
    let mut sink = StdoutSink::new();
    let mut renderer = InlineRenderer::new();

    // Dedicated blocking terminal input reader thread (0 idle wakeups)
    let term_stop = Arc::new(AtomicBool::new(false));
    let term_stop_bg = Arc::clone(&term_stop);
    let term_tx = app_tx.clone();
    let _ = thread::Builder::new()
        .name("chardx-term-input".to_string())
        .spawn(move || {
            loop {
                if term_stop_bg.load(Ordering::Acquire) {
                    break;
                }
                match crossterm::event::read() {
                    Ok(ev) => {
                        if term_tx.send(AppEvent::Terminal(ev)).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
                        let _ = term_tx.send(AppEvent::TerminalClosed);
                        break;
                    }
                }
            }
        });

    // SIGTERM / SIGINT handler waking the event loop immediately
    let sig_flag = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    let _sig_guard = {
        let sig_tx = app_tx.clone();
        crate::http_lite::SignalShutdownGuard::install(
            Arc::clone(&sig_flag),
            Some(Box::new(move |_| {
                let _ = sig_tx.send(AppEvent::SignalQuit);
            })),
        )
        .ok()
    };

    let frame_interval = Duration::from_millis(33);
    let spinner_interval = Duration::from_millis(80);
    let hb_interval = Duration::from_millis(args.heartbeat_ms.max(2000));
    let mut next_hb = Instant::now() + hb_interval;
    let hb_in_flight = Arc::new(AtomicBool::new(false));
    let mut next_spinner: Option<Instant> = None;
    let mut deferred_deadline: Option<Instant> = None;
    let mut dirty_draw = true;
    let mut last_draw = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);

    let handle_event = |rt: &mut TuiRuntime,
                            sink: &mut StdoutSink,
                            ev: AppEvent,
                            dirty_draw: &mut bool,
                            deferred_deadline: &mut Option<Instant>,
                            last_draw: Instant| {
        match ev {
            AppEvent::Terminal(Event::Key(key)) => {
                rt.handle_key(key);
                *dirty_draw = true;
            }
            AppEvent::Terminal(Event::Paste(data)) => {
                rt.handle_paste(&data);
                *dirty_draw = true;
            }
            AppEvent::Terminal(Event::Resize(cols, rows)) => {
                sink.set_size(cols, rows);
                *dirty_draw = true;
            }
            AppEvent::Terminal(_) => {}
            AppEvent::TerminalClosed | AppEvent::SignalQuit => {
                rt.should_quit = true;
            }
            other => {
                let immediate = !is_throttlable_app_event(&other);
                if rt.handle_app_event(other) {
                    if immediate || last_draw.elapsed() >= frame_interval {
                        *dirty_draw = true;
                    } else if deferred_deadline.is_none() {
                        *deferred_deadline = Some(last_draw + frame_interval);
                    }
                }
            }
        }
    };

    let loop_res: Result<(), String> = (|| {
        loop {
            if rt.should_quit || sig_flag.load(Ordering::Acquire) {
                break;
            }

            if dirty_draw {
                let force_rebuild = std::mem::take(&mut rt.force_full_rebuild);
                let view = UiViewState {
                    model_id: &rt.session.model_id,
                    thinking_level: &rt.session.thinking_level,
                    engine_loaded: rt.engine_loaded,
                    load_progress: &rt.load_progress,
                    metrics: &rt.metrics,
                    max_ctx: rt.session.context_window,
                    entries: &rt.session.entries,
                    streaming: &rt.streaming,
                    show_thinking: rt.show_thinking,
                    show_tool_output: rt.show_tool_output,
                    input: &rt.input,
                    cursor_chars: rt.cursor_chars,
                    input_scroll_row: rt.input_scroll_row,
                    modal: rt.modal.as_ref(),
                    tick: rt.tick,
                };
                let outcome = render_inline_frame(
                    &mut renderer,
                    &mut sink,
                    &view,
                    &rt.session.session_id,
                    force_rebuild,
                    &mut rt.modal_cache,
                )
                .map_err(|e| format!("Terminal draw error: {e}"))?;
                rt.apply_render_outcome(outcome);
                dirty_draw = false;
                deferred_deadline = None;
                last_draw = Instant::now();
            }

            let animate = rt.streaming.active || rt.load_progress.state == "loading";
            if animate {
                if next_spinner.is_none() {
                    next_spinner = Some(Instant::now() + spinner_interval);
                }
            } else {
                next_spinner = None;
            }

            let mut next_wake: Option<Instant> = None;
            if rt.lease_held && lease_enabled() {
                next_wake = Some(next_hb);
            }
            if let Some(d) = deferred_deadline {
                next_wake = Some(next_wake.map_or(d, |w| w.min(d)));
            }
            if let Some(s) = next_spinner {
                next_wake = Some(next_wake.map_or(s, |w| w.min(s)));
            }

            let received = match next_wake {
                Some(wake) => {
                    let timeout = wake.saturating_duration_since(Instant::now());
                    match app_rx.recv_timeout(timeout) {
                        Ok(ev) => Some(ev),
                        Err(mpsc::RecvTimeoutError::Timeout) => None,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
                None => match app_rx.recv() {
                    Ok(ev) => Some(ev),
                    Err(_) => break,
                },
            };

            if let Some(first_ev) = received {
                handle_event(
                    &mut rt,
                    &mut sink,
                    first_ev,
                    &mut dirty_draw,
                    &mut deferred_deadline,
                    last_draw,
                );
                for _ in 0..256 {
                    if rt.should_quit {
                        break;
                    }
                    match app_rx.try_recv() {
                        Ok(next_ev) => handle_event(
                            &mut rt,
                            &mut sink,
                            next_ev,
                            &mut dirty_draw,
                            &mut deferred_deadline,
                            last_draw,
                        ),
                        Err(_) => break,
                    }
                }
            }

            let now = Instant::now();
            if deferred_deadline.is_some_and(|d| now >= d) {
                deferred_deadline = None;
                dirty_draw = true;
            }
            if animate && next_spinner.is_some_and(|s| now >= s) {
                rt.tick = rt.tick.wrapping_add(1);
                next_spinner = Some(now + spinner_interval);
                dirty_draw = true;
            }
            if now >= next_hb {
                next_hb = now + hb_interval;
                if rt.lease_held
                    && lease_enabled()
                    && !hb_in_flight.swap(true, Ordering::AcqRel)
                {
                    let c = rt.client.clone();
                    let cid = rt.client_id.clone();
                    let ttl = rt.args.lease_ttl_s;
                    let tx = rt.tx.clone();
                    let flag = Arc::clone(&hb_in_flight);
                    let _ = thread::Builder::new()
                        .name("chardx-tui-hb".to_string())
                        .spawn(move || {
                            if let Ok(st) =
                                c.acquire_lease(&cid, ttl, false, false, Duration::from_secs(3))
                            {
                                let _ = tx.send(AppEvent::HeartbeatStatus(st.loaded));
                            }
                            flag.store(false, Ordering::Release);
                        });
                }
            }
        }
        Ok(())
    })();

    // Persist any unsaved session state on exit (with fsync), abort any active turn/tool,
    // park cursor cleanly below live viewport, restore terminal, and release lease.
    if let Some(ab) = rt.active_abort.take() {
        ab.cancel();
    }
    term_stop.store(true, Ordering::Release);
    rt.persist_session_sync(true);
    let _ = renderer.finish(&mut sink);
    term_guard.restore();

    prog_handle.stop();
    if rt.lease_held && lease_enabled() {
        let _ = rt.client.release_lease(&rt.client_id);
    }

    loop_res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_runtime() -> TuiRuntime {
        let args = ChatArgs {
            url: "http://127.0.0.1:8787/v1".into(),
            model: "qwen4-35b-a3b-compact".into(),
            context_window: 32768,
            max_tokens: 8192,
            thinking: "medium".into(),
            tools: "read,bash,edit,write".into(),
            allow_unconfirmed_writes: false,
            print: None,
            append_system_prompt: None,
            lease_ttl_s: 60,
            heartbeat_ms: 20000,
        };
        let client = DaemonClient::new(&args.url).unwrap();
        let (tx, _rx) = mpsc::channel();
        TuiRuntime::new(
            args,
            PathBuf::from("."),
            client,
            tx,
            PathBuf::from("/tmp/chardx-test-unused"),
            None,
            false,
        )
    }

    #[test]
    fn help_command_populates_keybindings_and_slash_commands() {
        let mut rt = test_runtime();
        rt.input = "/help".into();
        rt.cursor_chars = rt.input.chars().count();
        rt.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

        assert_eq!(rt.session.entries.len(), 1);
        match &rt.session.entries[0] {
            SessionEntry::Notice { text, level } => {
                assert_eq!(*level, NoticeLevel::Info);
                for needle in [
                    "Enter",
                    "Shift+Enter",
                    "Alt+Enter",
                    "Ctrl+T",
                    "Ctrl+O",
                    "Esc",
                    "Ctrl+C",
                    "/help",
                    "/load",
                    "/unload",
                    "/compact",
                    "/thinking",
                    "/new",
                    "/clear",
                    "/resume",
                    "/session",
                    "!<cmd>",
                ] {
                    assert!(text.contains(needle), "missing {needle:?} in /help output");
                }
            }
            other => panic!("expected Notice entry from /help, got {other:?}"),
        }
    }

    #[test]
    fn shift_and_alt_enter_insert_newlines_without_submitting() {
        let mut rt = test_runtime();
        rt.input = "line1".into();
        rt.cursor_chars = 5;
        rt.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        rt.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        rt.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT));
        rt.handle_key(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE));
        assert_eq!(rt.input, "line1\na\nb");
        assert!(rt.session.entries.is_empty());
    }

    #[test]
    fn slash_resume_lists_and_switches_sessions_synchronously() {
        let tmp = crate::util::TestTempDir::new().unwrap();
        let sessions_dir = tmp.path().join("sessions");
        let cwd = tmp.path().join("repo");
        std::fs::create_dir_all(&cwd).unwrap();

        let args = ChatArgs {
            url: "http://127.0.0.1:8787/v1".into(),
            model: "qwen4-35b-a3b-compact".into(),
            context_window: 32768,
            max_tokens: 8192,
            thinking: "medium".into(),
            tools: "read,bash,edit,write".into(),
            allow_unconfirmed_writes: false,
            print: None,
            append_system_prompt: None,
            lease_ttl_s: 60,
            heartbeat_ms: 20000,
        };
        let client = DaemonClient::new(&args.url).unwrap();
        let (tx, _rx) = mpsc::channel();
        let mut rt = TuiRuntime::new(
            args,
            cwd.clone(),
            client,
            tx,
            sessions_dir.clone(),
            None,
            false,
        );

        // Create and save a session via TurnStreamEnded
        rt.session.entries.push(SessionEntry::User {
            text: "Debug prefix cache".into(),
        });
        rt.streaming.text = "Investigating now.".into();
        rt.cur_resp_id = Some("resp_saved_1".into());
        rt.handle_app_event(AppEvent::TurnStreamEnded);
        let orig_sid = rt.session.session_id.clone();

        // Start a new session, then /resume 1 back to the saved session
        rt.handle_slash_command("new");
        assert_ne!(rt.session.session_id, orig_sid);

        rt.handle_slash_command("resume");
        assert_eq!(rt.last_resume_list, vec![orig_sid.clone()]);

        rt.handle_slash_command("resume 1");
        assert_eq!(rt.session.session_id, orig_sid);
        assert_eq!(rt.session.latest_response_id(), Some("resp_saved_1"));

        // Verify persist_session_sync flushes when an async save is pending (saved_gen < save_gen)
        // and clears unsynced_writes on exit fsync.
        rt.session.entries.push(SessionEntry::User {
            text: "Unsaved pending turn".into(),
        });
        rt.save_gen.fetch_add(1, Ordering::SeqCst);
        rt.session_dirty = false;
        rt.unsynced_writes = true;
        rt.persist_session_sync(true);
        assert!(!rt.unsynced_writes);
        assert_eq!(rt.saved_gen.load(Ordering::SeqCst), rt.save_gen.load(Ordering::SeqCst));
        let reloaded = load_session(&sessions_dir, &orig_sid).unwrap();
        assert!(reloaded
            .entries
            .iter()
            .any(|e| matches!(e, SessionEntry::User { text } if text == "Unsaved pending turn")));
    }

    #[test]
    fn paste_multiline_navigation_and_stale_stream_reset() {
        let mut rt = test_runtime();
        rt.last_input_inner_w = 10;

        // Multi-line paste inserts normalized newlines without submitting and expands rows.
        rt.handle_paste("hello world\r\nsecond\tline\x1b[31m!\x1b[0m");
        assert!(rt.session.entries.is_empty());
        assert_eq!(rt.input, "hello world\nsecond  line!");
        assert_eq!(rt.cursor_chars, rt.input.chars().count());

        // Terminals that deliver bare `\r` inside bracketed paste must keep all lines.
        rt.input.clear();
        rt.cursor_chars = 0;
        rt.handle_paste("a\rb\rc");
        assert_eq!(rt.input, "a\nb\nc");
        assert_eq!(rt.cursor_chars, 5);

        // Restore multi-line input and verify Up moves cursor between visual rows first.
        rt.input = "hello world\nsecond  line!".into();
        rt.cursor_chars = rt.input.chars().count();

        // Up moves cursor between visual rows inside multi-line input before browsing history.
        let before_cursor = rt.cursor_chars;
        rt.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        assert!(rt.cursor_chars < before_cursor);

        // Prompt history via Up/Down + Ctrl+T / Ctrl+O inline toggles + /clear rebuild flag.
        rt.input = "/help".into();
        rt.cursor_chars = rt.input.chars().count();
        rt.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        rt.input = "/tools".into();
        rt.cursor_chars = rt.input.chars().count();
        rt.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(rt.input.is_empty());

        rt.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(rt.input, "/tools");
        rt.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(rt.input, "/help");
        rt.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(rt.input, "/tools");
        rt.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(rt.input, "");

        assert!(rt.show_thinking);
        assert!(!rt.show_tool_output);
        rt.handle_key(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::CONTROL));
        rt.handle_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(!rt.show_thinking);
        assert!(rt.show_tool_output);

        rt.force_full_rebuild = false;
        rt.handle_slash_command("clear");
        assert!(rt.force_full_rebuild);

        // TurnStreamFailed clears stale reasoning/text so subsequent actions cannot leak them.
        rt.streaming = StreamingView {
            active: true,
            reasoning: "stale thought".into(),
            text: "stale text".into(),
            active_tool: None,
        };
        rt.handle_app_event(AppEvent::TurnStreamFailed(LeaseError::Network("oops".into())));
        assert!(!rt.streaming.active);
        assert!(rt.streaming.reasoning.is_empty());
        assert!(rt.streaming.text.is_empty());
    }

    #[test]
    fn validate_tool_call_enforces_stop_reason_known_and_selected_tools() {
        let tc = |name: &str, args: &str| ClientToolCall {
            fc_id: "fc_1".into(),
            call_id: "call_1".into(),
            name: name.into(),
            arguments: args.into(),
        };
        let only_read = vec!["read".to_string()];

        // Allowed selected tool on completed turn succeeds.
        assert!(validate_tool_call(&tc("read", r#"{"path":"foo.txt"}"#), "completed", &only_read).is_ok());

        // Disabled built-in tool (not in selected_tools) is rejected even though it is known.
        let disabled_err = validate_tool_call(&tc("bash", r#"{"command":"ls"}"#), "completed", &only_read)
            .unwrap_err();
        assert!(disabled_err.contains("disabled"), "got: {disabled_err}");

        // Removed search tools are unknown.
        for removed in ["grep", "find", "ls"] {
            let err = validate_tool_call(&tc(removed, "{}"), "completed", &only_read).unwrap_err();
            assert!(err.contains("not found"), "{removed}: {err}");
        }

        // Any non-completed stop_reason rejects execution to prevent truncated args.
        for reason in ["max_output_tokens", "oom_kv_pages", "incomplete"] {
            let err = validate_tool_call(&tc("read", r#"{"path":"foo.txt"}"#), reason, &only_read)
                .unwrap_err();
            assert!(err.contains(reason), "{reason}: {err}");
        }
    }

    #[test]
    fn oom_kv_pages_does_not_auto_dispatch_tools() {
        let mut rt = test_runtime();
        rt.cur_stop_reason = "oom_kv_pages".into();
        rt.cur_tool_calls.push(ClientToolCall {
            fc_id: "fc_oom".into(),
            call_id: "call_oom".into(),
            name: "read".into(),
            arguments: r#"{"path":"Cargo.toml"}"#.into(),
        });
        rt.handle_app_event(AppEvent::TurnStreamEnded);

        assert!(!rt.tool_running);
        assert!(rt.pending_tools_queue.is_empty());
        assert!(rt.session.entries.iter().any(|e| matches!(
            e,
            SessionEntry::Notice { level: NoticeLevel::Warning, text } if text.contains("KV cache")
        )));
    }

    #[test]
    fn parallel_read_only_batch_preserves_exact_call_id_order() {
        let tmp = crate::util::TestTempDir::new().unwrap();
        std::fs::write(tmp.path().join("a.txt"), "ALPHA_CONTENT\n").unwrap();
        std::fs::write(tmp.path().join("b.txt"), "BETA_CONTENT\n").unwrap();

        let calls = vec![
            ClientToolCall {
                fc_id: "fc_1".into(),
                call_id: "call_a".into(),
                name: "read".into(),
                arguments: r#"{"path":"a.txt"}"#.into(),
            },
            ClientToolCall {
                fc_id: "fc_2".into(),
                call_id: "call_bad".into(),
                name: "read".into(),
                arguments: "{bad json".into(),
            },
            ClientToolCall {
                fc_id: "fc_3".into(),
                call_id: "call_b".into(),
                name: "read".into(),
                arguments: r#"{"path":"b.txt"}"#.into(),
            },
        ];
        let selected = vec!["read".to_string()];
        let env = SessionToolEnv {
            session_id: "s1".into(),
            provider: "qwen4".into(),
            model: "test".into(),
            reasoning_level: "medium".into(),
        };

        let results = execute_read_only_batch(
            &calls,
            "completed",
            &selected,
            tmp.path(),
            &env,
            false,
            false,
            None,
        );
        let ids: Vec<&str> = results.iter().map(|r| r.call_id.as_str()).collect();
        assert_eq!(ids, vec!["call_a", "call_bad", "call_b"]);
        assert!(!results[0].is_error && results[0].display_text.contains("ALPHA_CONTENT"));
        assert!(results[1].is_error);
        assert!(!results[2].is_error && results[2].display_text.contains("BETA_CONTENT"));
    }

    #[test]
    fn vision_low_ram_modal_retries_exact_request_with_force_vision_true() {
        let mut rt = test_runtime();
        let orig_payload = serde_json::json!({
            "model": "qwen4-35b-a3b-compact",
            "previous_response_id": "resp_prev_1",
            "input": [{"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}],
            "stream": true
        });
        rt.pending_turn_payload = Some(orig_payload.clone());

        let check = crate::manager::MemoryCheck {
            mem_total_mib: 27698,
            mem_available_mib: 900,
            swap_free_mib: 0,
            required_mib: 892,
            headroom_mib: 512,
            threshold_mib: 1404,
            shortfall_mib: 504,
            ok: false,
        };
        rt.handle_app_event(AppEvent::TurnStreamFailed(LeaseError::InsufficientMemory {
            check: check.clone(),
            message: "low vision ram".into(),
            for_vision: true,
        }));
        assert!(matches!(
            rt.modal,
            Some(ActiveModal::LowRam {
                for_vision: true,
                selected: 0,
                ..
            })
        ));

        // Option 1 (Retry) keeps force_vision unset
        rt.handle_key(KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE));
        assert!(rt.modal.is_none());
        assert!(rt.streaming.active);
        let retried_normal = rt.pending_turn_payload.as_ref().unwrap();
        assert_eq!(retried_normal["previous_response_id"], "resp_prev_1");
        assert!(retried_normal.get("force_vision").is_none());

        // Trigger Vision 507 again, select Down -> Enter ("Load Vision anyway")
        rt.handle_app_event(AppEvent::TurnStreamFailed(LeaseError::InsufficientMemory {
            check,
            message: "low vision ram".into(),
            for_vision: true,
        }));
        rt.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        rt.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(rt.modal.is_none());
        assert!(rt.streaming.active);
        let retried_forced = rt.pending_turn_payload.as_ref().unwrap();
        assert_eq!(retried_forced["previous_response_id"], "resp_prev_1");
        assert_eq!(retried_forced["force_vision"], serde_json::json!(true));
    }
}
