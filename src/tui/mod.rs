pub mod session;
pub mod ui;

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crossterm::cursor::MoveTo;
use crossterm::event::{Event, EventStream, KeyCode, KeyEvent, KeyModifiers};
use crossterm::execute;
use crossterm::style::{Attribute as CAttribute, ResetColor, SetAttribute};
use crossterm::terminal::{
    Clear as TermClear, ClearType as TermClearType, EnterAlternateScreen, LeaveAlternateScreen,
    disable_raw_mode, enable_raw_mode,
};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use crate::client::{
    ClientMetrics, ClientToolCall, DaemonClient, LeaseError, ProgressUpdateEvent,
    ResponseStreamEvent,
};
use crate::config::ChatArgs;
use crate::manager::{EngineStatusPayload, LoadProgressSnapshot};
use crate::prompt::{SystemPromptOptions, build_system_prompt};
use crate::tools::bash::run_user_bang_command;
use crate::tools::gate::{ApprovalPrompt, GateDecision, check_tool_gate, denied_reason};
use crate::tools::{
    SessionToolEnv, execute_tool, is_known_tool, prepare_tool_arguments, tool_definitions_for,
};
use crate::tui::session::{NoticeLevel, SessionEntry, SessionState, clamp_thinking_level};
use crate::tui::ui::{ActiveModal, StreamingView, UiViewState, render_ui};

pub const HELP_TEXT: &str = "\
Keybindings:
  Enter                    Send prompt
  Shift+Enter / Alt+Enter  Insert newline
  Ctrl+T                   Toggle thinking block display
  Esc                      Abort active generation / close modal
  Ctrl+C                   Abort generation, clear input, or quit
  Ctrl+U                   Clear prompt input
  Ctrl+D                   Release lease and exit
  PgUp / PgDn / Up / Down  Scroll transcript

Slash commands:
  /help                    Show this help (keybindings & commands)
  /load                    Load local Qwen4 weights (with RAM check & progress bar)
  /unload                  Unload Qwen4 weights immediately to free RAM
  /compact [focus]         Compact conversation history into a summary checkpoint
  /thinking [level]        Set reasoning level (off|minimal|low|medium|high|xhigh)
  /new                     Start a new session (clears history & previous_response_id)
  /session                 Show session, engine, and context stats
  /tools                   Show active tools
  /quit                    Release lease and exit
  !<cmd>                   Run shell command (output included in context)
  !!<cmd>                  Run shell command (output excluded from context)";

enum AppEvent {
    Progress(ProgressUpdateEvent),
    LeaseFinished {
        result: Box<Result<EngineStatusPayload, LeaseError>>,
        from_command: bool,
    },
    HeartbeatStatus(bool),
    UnloadFinished(Result<bool, String>),
    TurnStream(ResponseStreamEvent),
    TurnStreamFailed(LeaseError),
    TurnStreamEnded,
    ToolFinished {
        call_id: String,
        tool_name: String,
        output_value: Value,
        display_text: String,
        is_error: bool,
    },
    ApprovalRequested {
        prompt: ApprovalPrompt,
        reply: oneshot::Sender<bool>,
    },
    CompactionFinished(Result<(String, String), String>),
    BangFinished {
        command: String,
        output: String,
        include_in_context: bool,
        is_error: bool,
    },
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

/// Headless one-shot print mode (`chardx -p "..."`).
/// Acquires lease, runs the agentic tool loop (fail-closed write gate unless overridden),
/// prints final assistant response text to stdout, and releases lease cleanly.
pub async fn run_headless_print(args: ChatArgs, prompt_text: String) -> Result<(), String> {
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
            .await
            .map_err(|e| e.to_string())?;
        lease_held = true;
    }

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
    let result: Result<(), String> = async {
        for _step in 0..64 {
            let resumable_prev = match session.latest_response_id() {
                Some(rid) if client.head_response_resumable(rid).await => Some(rid.to_string()),
                _ => None,
            };
            let payload = session.build_request_payload(resumable_prev.as_deref());
            let (tx, mut rx) = mpsc::unbounded_channel();
            let abort = Arc::new(AtomicBool::new(false));
            let c = client.clone();
            let ab = Arc::clone(&abort);
            let stream_task = tokio::spawn(async move { c.stream_response(&payload, tx, ab).await });

            let mut resp_id: Option<String> = None;
            let mut reasoning = String::new();
            let mut text = String::new();
            let mut tool_calls: Vec<ClientToolCall> = Vec::new();
            let mut stop_reason = "completed".to_string();

            while let Some(ev) = rx.recv().await {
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
                    ResponseStreamEvent::Error(e) => return Err(e),
                    ResponseStreamEvent::Metrics(_) => {}
                }
            }
            if let Ok(Err(e)) = stream_task.await {
                return Err(e.to_string());
            }

            if !text.is_empty() {
                last_assistant_text = text.clone();
            }
            let hit_length = stop_reason == "max_output_tokens";
            session.entries.push(SessionEntry::Assistant {
                response_id: resp_id,
                reasoning,
                text,
                tool_calls: tool_calls.clone(),
                stop_reason,
            });

            if tool_calls.is_empty() {
                break;
            }

            let env = SessionToolEnv {
                session_id: session.session_id.clone(),
                provider: "qwen4".to_string(),
                model: session.model_id.clone(),
                reasoning_level: session.thinking_level.clone(),
            };

            for tc in tool_calls {
                if hit_length {
                    let msg = format!(
                        "Tool call \"{}\" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.",
                        tc.name
                    );
                    session.entries.push(SessionEntry::ToolResult {
                        call_id: tc.call_id,
                        tool_name: tc.name,
                        output_value: Value::String(msg.clone()),
                        display_text: msg,
                        is_error: true,
                    });
                    continue;
                }
                if !is_known_tool(&tc.name) {
                    let msg = format!("Tool {} not found", tc.name);
                    session.entries.push(SessionEntry::ToolResult {
                        call_id: tc.call_id,
                        tool_name: tc.name,
                        output_value: Value::String(msg.clone()),
                        display_text: msg,
                        is_error: true,
                    });
                    continue;
                }
                let raw_args: Value = match serde_json::from_str(&tc.arguments) {
                    Ok(v) => v,
                    Err(e) => {
                        let msg = format!("Invalid arguments for tool \"{}\": {e}", tc.name);
                        session.entries.push(SessionEntry::ToolResult {
                            call_id: tc.call_id,
                            tool_name: tc.name,
                            output_value: Value::String(msg.clone()),
                            display_text: msg,
                            is_error: true,
                        });
                        continue;
                    }
                };
                let parsed_args = prepare_tool_arguments(&tc.name, &raw_args);
                match check_tool_gate(&tc.name, &parsed_args, args.allow_unconfirmed_writes, false) {
                    GateDecision::Allow => {
                        let res = execute_tool(&tc.name, &parsed_args, &cwd, &env, None).await;
                        session.entries.push(SessionEntry::ToolResult {
                            call_id: tc.call_id,
                            tool_name: tc.name,
                            output_value: res.to_responses_output_value(),
                            display_text: res.as_text(),
                            is_error: res.is_error,
                        });
                    }
                    GateDecision::Block(reason) => {
                        session.entries.push(SessionEntry::ToolResult {
                            call_id: tc.call_id,
                            tool_name: tc.name,
                            output_value: Value::String(reason.clone()),
                            display_text: reason,
                            is_error: true,
                        });
                    }
                    GateDecision::RequireApproval(_) => unreachable!(),
                }
            }
        }
        Ok(())
    }
    .await;

    if lease_held {
        client.release_lease(&client_id).await;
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
    client: DaemonClient,
    client_id: String,
    session: SessionState,
    tx: mpsc::UnboundedSender<AppEvent>,

    engine_loaded: bool,
    lease_held: bool,
    lease_in_flight: bool,
    pending_prompt_after_load: bool,
    load_progress: LoadProgressSnapshot,
    metrics: ClientMetrics,

    streaming: StreamingView,
    cur_resp_id: Option<String>,
    cur_tool_calls: Vec<ClientToolCall>,
    cur_stop_reason: String,
    active_abort: Option<Arc<AtomicBool>>,
    pending_tools_queue: Vec<ClientToolCall>,
    tool_running: bool,
    pending_approval_reply: Option<oneshot::Sender<bool>>,

    show_thinking: bool,
    scroll_from_bottom: u16,
    input: String,
    cursor_chars: usize,
    modal: Option<ActiveModal>,
    tick: u64,
    should_quit: bool,
}

impl TuiRuntime {
    fn new(
        args: ChatArgs,
        cwd: PathBuf,
        client: DaemonClient,
        tx: mpsc::UnboundedSender<AppEvent>,
    ) -> Self {
        let selected_tools = parse_selected_tools(&args.tools);
        let mut prompt_opts = SystemPromptOptions::for_cwd(cwd.clone(), selected_tools.clone());
        prompt_opts.append_system_prompt = args.append_system_prompt.clone();
        let system_prompt = build_system_prompt(&prompt_opts);
        let tool_defs = tool_definitions_for(&selected_tools);

        let session = SessionState::new(
            args.model.clone(),
            args.context_window,
            args.max_tokens,
            args.thinking.clone(),
            system_prompt,
            tool_defs,
        );
        let metrics = ClientMetrics {
            max_ctx: args.context_window,
            ..ClientMetrics::default()
        };

        Self {
            args,
            cwd,
            client,
            client_id: format!("chardx-{}", crate::util::new_uuid_v4()),
            session,
            tx,
            engine_loaded: false,
            lease_held: false,
            lease_in_flight: false,
            pending_prompt_after_load: false,
            load_progress: LoadProgressSnapshot::default(),
            metrics,
            streaming: StreamingView::default(),
            cur_resp_id: None,
            cur_tool_calls: Vec::new(),
            cur_stop_reason: "completed".to_string(),
            active_abort: None,
            pending_tools_queue: Vec::new(),
            tool_running: false,
            pending_approval_reply: None,
            show_thinking: true,
            scroll_from_bottom: 0,
            input: String::new(),
            cursor_chars: 0,
            modal: None,
            tick: 0,
            should_quit: false,
        }
    }

    fn notice(&mut self, level: NoticeLevel, msg: impl Into<String>) {
        self.session.entries.push(SessionEntry::Notice {
            text: msg.into(),
            level,
        });
        self.scroll_from_bottom = 0;
    }

    fn trigger_lease_acquire(&mut self, force: bool, from_command: bool) {
        if !lease_enabled() {
            self.lease_held = true;
            self.engine_loaded = true;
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
        tokio::spawn(async move {
            let res = c
                .acquire_lease(&cid, ttl, true, force, Duration::from_secs(180))
                .await;
            let _ = tx.send(AppEvent::LeaseFinished {
                result: Box::new(res),
                from_command,
            });
        });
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
        self.scroll_from_bottom = 0;

        let abort = Arc::new(AtomicBool::new(false));
        self.active_abort = Some(Arc::clone(&abort));

        let c = self.client.clone();
        let tx = self.tx.clone();
        let latest_rid = self.session.latest_response_id().map(str::to_string);
        let full_session_req = self.session.build_request_payload(None);
        let delta_session_req = latest_rid
            .as_deref()
            .map(|rid| self.session.build_request_payload(Some(rid)));

        tokio::spawn(async move {
            let payload = match (latest_rid, delta_session_req) {
                (Some(rid), Some(delta_req)) if c.head_response_resumable(&rid).await => delta_req,
                _ => full_session_req,
            };

            let (stx, mut srx) = mpsc::unbounded_channel();
            let c2 = c.clone();
            let ab2 = Arc::clone(&abort);
            let stream_task = tokio::spawn(async move { c2.stream_response(&payload, stx, ab2).await });

            while let Some(ev) = srx.recv().await {
                if tx.send(AppEvent::TurnStream(ev)).is_err() {
                    return;
                }
            }

            match stream_task.await {
                Ok(Err(err)) => {
                    let _ = tx.send(AppEvent::TurnStreamFailed(err));
                }
                _ => {
                    let _ = tx.send(AppEvent::TurnStreamEnded);
                }
            }
        });
    }

    fn kick_next_tool(&mut self) {
        if self.tool_running {
            return;
        }
        let Some(tc) = self.pending_tools_queue.first().cloned() else {
            // All queued tool calls done -> send tool results back to model!
            self.start_model_turn();
            return;
        };
        self.pending_tools_queue.remove(0);

        if self.cur_stop_reason == "max_output_tokens" {
            let msg = format!(
                "Tool call \"{}\" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.",
                tc.name
            );
            self.session.entries.push(SessionEntry::ToolResult {
                call_id: tc.call_id,
                tool_name: tc.name,
                output_value: Value::String(msg.clone()),
                display_text: msg,
                is_error: true,
            });
            self.kick_next_tool();
            return;
        }

        if !is_known_tool(&tc.name) {
            let msg = format!("Tool {} not found", tc.name);
            self.session.entries.push(SessionEntry::ToolResult {
                call_id: tc.call_id,
                tool_name: tc.name,
                output_value: Value::String(msg.clone()),
                display_text: msg,
                is_error: true,
            });
            self.kick_next_tool();
            return;
        }

        let raw_args: Value = match serde_json::from_str(&tc.arguments) {
            Ok(v) => v,
            Err(e) => {
                let msg = format!("Invalid arguments for tool \"{}\": {e}", tc.name);
                self.session.entries.push(SessionEntry::ToolResult {
                    call_id: tc.call_id,
                    tool_name: tc.name,
                    output_value: Value::String(msg.clone()),
                    display_text: msg,
                    is_error: true,
                });
                self.kick_next_tool();
                return;
            }
        };
        let parsed_args = prepare_tool_arguments(&tc.name, &raw_args);

        self.tool_running = true;
        self.streaming.active = true;
        self.streaming.active_tool = Some(tc.name.clone());

        let cwd = self.cwd.clone();
        let allow_unconfirmed = self.args.allow_unconfirmed_writes;
        let tx = self.tx.clone();
        let abort = Arc::new(AtomicBool::new(false));
        self.active_abort = Some(Arc::clone(&abort));
        let env = SessionToolEnv {
            session_id: self.session.session_id.clone(),
            provider: "qwen4".to_string(),
            model: self.session.model_id.clone(),
            reasoning_level: self.session.thinking_level.clone(),
        };

        tokio::spawn(async move {
            let gate = check_tool_gate(&tc.name, &parsed_args, allow_unconfirmed, true);
            let approved = match gate {
                GateDecision::Allow => Ok(()),
                GateDecision::Block(reason) => Err(reason),
                GateDecision::RequireApproval(prompt) => {
                    let (rtx, rrx) = oneshot::channel();
                    if tx
                        .send(AppEvent::ApprovalRequested { prompt, reply: rtx })
                        .is_err()
                    {
                        Err(denied_reason(&tc.name))
                    } else {
                        match rrx.await {
                            Ok(true) => Ok(()),
                            _ => Err(denied_reason(&tc.name)),
                        }
                    }
                }
            };

            match approved {
                Ok(()) => {
                    let res = execute_tool(&tc.name, &parsed_args, &cwd, &env, Some(&abort)).await;
                    let _ = tx.send(AppEvent::ToolFinished {
                        call_id: tc.call_id,
                        tool_name: tc.name,
                        output_value: res.to_responses_output_value(),
                        display_text: res.as_text(),
                        is_error: res.is_error,
                    });
                }
                Err(reason) => {
                    let _ = tx.send(AppEvent::ToolFinished {
                        call_id: tc.call_id,
                        tool_name: tc.name,
                        output_value: Value::String(reason.clone()),
                        display_text: reason,
                        is_error: true,
                    });
                }
            }
        });
    }

    fn handle_submit(&mut self) {
        let text = self.input.trim().to_string();
        self.input.clear();
        self.cursor_chars = 0;
        if text.is_empty() {
            return;
        }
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
        self.start_model_turn();
    }

    fn run_bang(&mut self, command: String, include_in_context: bool) {
        if command.is_empty() {
            return;
        }
        self.tool_running = true;
        self.streaming.active = true;
        self.streaming.active_tool = Some(format!("!{command}"));
        let cwd = self.cwd.clone();
        let env = SessionToolEnv {
            session_id: self.session.session_id.clone(),
            provider: "qwen4".to_string(),
            model: self.session.model_id.clone(),
            reasoning_level: self.session.thinking_level.clone(),
        };
        let abort = Arc::new(AtomicBool::new(false));
        self.active_abort = Some(Arc::clone(&abort));
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let (output, _code, is_error) =
                run_user_bang_command(&command, &cwd, &env, Some(&abort)).await;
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
                tokio::spawn(async move {
                    let res = c.unload_engine().await;
                    let _ = tx.send(AppEvent::UnloadFinished(res));
                });
            }
            "new" => {
                self.session.reset();
                self.metrics.used_tokens = 0;
                self.metrics.cached_tokens = 0;
                self.metrics.output_tokens = 0;
                self.notice(NoticeLevel::Info, "New session started.");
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
                self.streaming.active = true;
                self.streaming.active_tool = Some("compact".to_string());
                let c = self.client.clone();
                let tx = self.tx.clone();
                tokio::spawn(async move {
                    let (stx, mut srx) = mpsc::unbounded_channel();
                    let ab = Arc::new(AtomicBool::new(false));
                    let c2 = c.clone();
                    let t = tokio::spawn(async move { c2.stream_response(&req, stx, ab).await });
                    let mut summary = String::new();
                    while let Some(ev) = srx.recv().await {
                        match ev {
                            ResponseStreamEvent::TextDelta(d) => summary.push_str(&d),
                            ResponseStreamEvent::Error(e) => {
                                let _ = tx.send(AppEvent::CompactionFinished(Err(e)));
                                return;
                            }
                            _ => {}
                        }
                    }
                    if let Ok(Err(e)) = t.await {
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

    fn handle_key(&mut self, key: KeyEvent) {
        // Modal intercepts all keys
        if let Some(modal) = self.modal.clone() {
            match modal {
                ActiveModal::LowRam { check, mut selected } => match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        selected = selected.saturating_sub(1);
                        self.modal = Some(ActiveModal::LowRam { check, selected });
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        selected = (selected + 1).min(2);
                        self.modal = Some(ActiveModal::LowRam { check, selected });
                    }
                    KeyCode::Char('1') => {
                        self.modal = None;
                        self.trigger_lease_acquire(false, false);
                    }
                    KeyCode::Char('2') => {
                        self.modal = None;
                        self.trigger_lease_acquire(true, false);
                    }
                    KeyCode::Char('3') | KeyCode::Esc => {
                        self.modal = None;
                        self.pending_prompt_after_load = false;
                        self.notice(
                            NoticeLevel::Warning,
                            "Qwen4 not loaded. Free RAM and run /load or send a message to retry.",
                        );
                    }
                    KeyCode::Enter => {
                        self.modal = None;
                        match selected {
                            0 => self.trigger_lease_acquire(false, false),
                            1 => self.trigger_lease_acquire(true, false),
                            _ => {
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
                            ab.store(true, Ordering::Relaxed);
                        }
                    } else if !self.input.is_empty() {
                        self.input.clear();
                        self.cursor_chars = 0;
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
                KeyCode::Char('u') => {
                    self.input.clear();
                    self.cursor_chars = 0;
                    return;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Esc => {
                if (self.streaming.active || self.tool_running)
                    && let Some(ab) = &self.active_abort {
                        ab.store(true, Ordering::Relaxed);
                    }
            }
            KeyCode::PageUp => {
                self.scroll_from_bottom = self.scroll_from_bottom.saturating_add(10);
            }
            KeyCode::PageDown => {
                self.scroll_from_bottom = self.scroll_from_bottom.saturating_sub(10);
            }
            KeyCode::Up => {
                self.scroll_from_bottom = self.scroll_from_bottom.saturating_add(2);
            }
            KeyCode::Down => {
                self.scroll_from_bottom = self.scroll_from_bottom.saturating_sub(2);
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
                    }
                }
            }
            KeyCode::Delete => {
                if let Some((byte_idx, _)) = self.input.char_indices().nth(self.cursor_chars) {
                    self.input.remove(byte_idx);
                }
            }
            KeyCode::Char(c) => {
                let byte_idx = self
                    .input
                    .char_indices()
                    .nth(self.cursor_chars)
                    .map(|(i, _)| i)
                    .unwrap_or(self.input.len());
                self.input.insert(byte_idx, c);
                self.cursor_chars += 1;
            }
            _ => {}
        }
    }

    fn handle_app_event(&mut self, ev: AppEvent) {
        match ev {
            AppEvent::Progress(p) => {
                self.engine_loaded = p.loaded;
                self.load_progress = p.progress;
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
                        }
                    }
                    Err(LeaseError::InsufficientMemory { check, .. }) => {
                        self.load_progress.state = "idle".to_string();
                        self.modal = Some(ActiveModal::LowRam { check, selected: 0 });
                    }
                    Err(err) => {
                        self.load_progress.state = "error".to_string();
                        self.load_progress.error = Some(err.to_string());
                        self.pending_prompt_after_load = false;
                        self.notice(NoticeLevel::Warning, err.to_string());
                    }
                }
            }
            AppEvent::HeartbeatStatus(loaded) => {
                if !loaded && self.lease_held {
                    self.lease_held = false;
                    self.engine_loaded = false;
                }
            }
            AppEvent::UnloadFinished(res) => match res {
                Ok(true) => {
                    self.notice(NoticeLevel::Info, "Qwen4 weights unloaded (RAM freed).");
                }
                Ok(false) => {
                    self.notice(NoticeLevel::Info, "Qwen4 weights were already unloaded.");
                }
                Err(e) => self.notice(NoticeLevel::Error, e),
            },
            AppEvent::TurnStream(sev) => match sev {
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
                ResponseStreamEvent::Error(e) => {
                    self.cur_stop_reason = "error".to_string();
                    self.notice(NoticeLevel::Error, e);
                }
            },
            AppEvent::TurnStreamFailed(err) => {
                self.streaming.active = false;
                self.active_abort = None;
                match err {
                    LeaseError::InsufficientMemory { check, .. } => {
                        self.pending_prompt_after_load = true;
                        self.modal = Some(ActiveModal::LowRam { check, selected: 0 });
                    }
                    other => {
                        self.notice(NoticeLevel::Error, other.to_string());
                    }
                }
            }
            AppEvent::TurnStreamEnded => {
                let was_aborted = self
                    .active_abort
                    .as_ref()
                    .map(|a| a.load(Ordering::Relaxed))
                    .unwrap_or(false);
                self.active_abort = None;
                self.streaming.active = false;

                let reasoning = std::mem::take(&mut self.streaming.reasoning);
                let text = std::mem::take(&mut self.streaming.text);
                let calls = std::mem::take(&mut self.cur_tool_calls);
                let stop_reason = if was_aborted {
                    "aborted".to_string()
                } else {
                    self.cur_stop_reason.clone()
                };

                if !reasoning.is_empty() || !text.is_empty() || !calls.is_empty() {
                    self.session.entries.push(SessionEntry::Assistant {
                        response_id: self.cur_resp_id.take(),
                        reasoning,
                        text,
                        tool_calls: calls.clone(),
                        stop_reason: stop_reason.clone(),
                    });
                }

                if !was_aborted && stop_reason != "error" && !calls.is_empty() {
                    self.pending_tools_queue = calls;
                    self.kick_next_tool();
                }
            }
            AppEvent::ApprovalRequested { prompt, reply } => {
                self.pending_approval_reply = Some(reply);
                self.modal = Some(ActiveModal::ApproveTool { prompt });
            }
            AppEvent::ToolFinished {
                call_id,
                tool_name,
                output_value,
                display_text,
                is_error,
            } => {
                let was_aborted = self
                    .active_abort
                    .as_ref()
                    .map(|a| a.load(Ordering::Relaxed))
                    .unwrap_or(false);
                self.tool_running = false;
                self.streaming.active = false;
                self.streaming.active_tool = None;
                self.active_abort = None;
                self.session.entries.push(SessionEntry::ToolResult {
                    call_id,
                    tool_name,
                    output_value,
                    display_text,
                    is_error,
                });
                self.scroll_from_bottom = 0;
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
                    self.notice(NoticeLevel::Warning, "Tool execution aborted.");
                } else {
                    self.kick_next_tool();
                }
            }
            AppEvent::CompactionFinished(res) => {
                self.streaming.active = false;
                self.streaming.active_tool = None;
                match res {
                    Ok((summary, file_tags)) => {
                        let full = format!("{}{}", summary.trim(), file_tags);
                        self.session.entries.push(SessionEntry::Compaction { summary: full });
                        self.notice(
                            NoticeLevel::Info,
                            "Context compacted. Next turn will start a fresh checkpoint from summary.",
                        );
                    }
                    Err(e) => self.notice(NoticeLevel::Error, format!("Compaction failed: {e}")),
                }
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
                } else {
                    let lvl = if is_error {
                        NoticeLevel::Warning
                    } else {
                        NoticeLevel::Info
                    };
                    self.notice(lvl, format!("$ {command}\n{output}"));
                }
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

pub async fn run_tui(args: ChatArgs) -> Result<(), String> {
    if let Some(prompt_text) = args.print.clone() {
        return run_headless_print(args, prompt_text).await;
    }

    let cwd = std::env::current_dir().map_err(|e| format!("Failed to get cwd: {e}"))?;
    let client = DaemonClient::new(&args.url)?;

    let (app_tx, mut app_rx) = mpsc::unbounded_channel::<AppEvent>();

    // Subscribe to daemon weight-loading progress SSE stream before acquiring lease
    let (prog_tx, mut prog_rx) = mpsc::unbounded_channel::<ProgressUpdateEvent>();
    let prog_handle = client.spawn_progress_subscriber(prog_tx);
    let app_tx_prog = app_tx.clone();
    let prog_fwd = tokio::spawn(async move {
        while let Some(ev) = prog_rx.recv().await {
            if app_tx_prog.send(AppEvent::Progress(ev)).is_err() {
                break;
            }
        }
    });

    let mut rt = TuiRuntime::new(args.clone(), cwd, client.clone(), app_tx.clone());

    // Eagerly acquire lease on session start (renders progress bar smoothly!)
    rt.trigger_lease_acquire(false, false);

    // Setup terminal (with panic hook restoring cooked mode cleanly)
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), ResetColor, LeaveAlternateScreen);
        prev_hook(info);
    }));
    enable_raw_mode().map_err(|e| format!("Failed to enable raw mode: {e}"))?;
    let mut stdout = io::stdout();
    execute!(
        stdout,
        EnterAlternateScreen,
        SetAttribute(CAttribute::Reset),
        ResetColor,
        TermClear(TermClearType::All),
        MoveTo(0, 0),
    )
    .map_err(|e| format!("Failed to enter alternate screen: {e}"))?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal =
        Terminal::new(backend).map_err(|e| format!("Failed to init terminal: {e}"))?;
    terminal
        .clear()
        .map_err(|e| format!("Failed to clear terminal: {e}"))?;

    let mut term_events = EventStream::new();
    let mut ui_tick = tokio::time::interval(Duration::from_millis(80));
    let mut hb_tick = tokio::time::interval(Duration::from_millis(args.heartbeat_ms.max(2000)));
    hb_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let loop_res: Result<(), String> = async {
        loop {
            terminal
                .draw(|f| {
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
                        scroll_from_bottom: rt.scroll_from_bottom,
                        input: &rt.input,
                        cursor_chars: rt.cursor_chars,
                        modal: rt.modal.as_ref(),
                        tick: rt.tick,
                    };
                    render_ui(f, &view);
                })
                .map_err(|e| format!("Terminal draw error: {e}"))?;

            if rt.should_quit {
                break;
            }

            tokio::select! {
                Some(ev) = app_rx.recv() => {
                    rt.handle_app_event(ev);
                }
                maybe_term = term_events.next() => {
                    match maybe_term {
                        Some(Ok(Event::Key(key))) => rt.handle_key(key),
                        Some(Ok(_)) => {}
                        Some(Err(_)) | None => break,
                    }
                }
                _ = ui_tick.tick() => {
                    rt.tick = rt.tick.wrapping_add(1);
                }
                _ = hb_tick.tick() => {
                    if rt.lease_held && lease_enabled() {
                        let c = rt.client.clone();
                        let cid = rt.client_id.clone();
                        let ttl = rt.args.lease_ttl_s;
                        let tx = rt.tx.clone();
                        tokio::spawn(async move {
                            if let Ok(st) = c.acquire_lease(&cid, ttl, false, false, Duration::from_secs(3)).await {
                                let _ = tx.send(AppEvent::HeartbeatStatus(st.loaded));
                            }
                        });
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    // Cleanly restore terminal and release lease!
    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), ResetColor, LeaveAlternateScreen);
    let _ = terminal.show_cursor();

    prog_handle.abort();
    prog_fwd.abort();
    if rt.lease_held && lease_enabled() {
        let _ = rt.client.release_lease(&rt.client_id).await;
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
        let (tx, _rx) = mpsc::unbounded_channel();
        TuiRuntime::new(args, PathBuf::from("."), client, tx)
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
                    "Esc",
                    "Ctrl+C",
                    "PgUp / PgDn",
                    "/help",
                    "/load",
                    "/unload",
                    "/compact",
                    "/thinking",
                    "/new",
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
}
