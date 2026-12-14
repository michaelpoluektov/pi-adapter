use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, Gauge, List, ListItem, Paragraph, Wrap};

use crate::client::ClientMetrics;
use crate::manager::{LoadProgressSnapshot, MemoryCheck};
use crate::tools::gate::ApprovalPrompt;
use crate::tui::session::{NoticeLevel, SessionEntry};

#[derive(Debug, Clone)]
pub enum ActiveModal {
    LowRam {
        check: MemoryCheck,
        selected: usize, // 0 = Retry, 1 = Load anyway, 2 = Cancel
    },
    ApproveTool {
        prompt: ApprovalPrompt,
    },
}

#[derive(Debug, Clone, Default)]
pub struct StreamingView {
    pub active: bool,
    pub reasoning: String,
    pub text: String,
    pub active_tool: Option<String>,
}

pub struct UiViewState<'a> {
    pub model_id: &'a str,
    pub thinking_level: &'a str,
    pub engine_loaded: bool,
    pub lease_held: bool,
    pub load_progress: &'a LoadProgressSnapshot,
    pub metrics: &'a ClientMetrics,
    pub max_ctx: usize,
    pub entries: &'a [SessionEntry],
    pub streaming: &'a StreamingView,
    pub show_thinking: bool,
    pub scroll_from_bottom: u16,
    pub input: &'a str,
    pub cursor_chars: usize,
    pub modal: Option<&'a ActiveModal>,
    pub tick: u64,
}

fn fmt_tokens(n: usize) -> String {
    if n >= 1000 {
        format!("{:.1}k", (n as f64) / 1000.0)
    } else {
        n.to_string()
    }
}

fn fmt_gib_bytes(bytes: u64) -> String {
    format!("{:.2}", (bytes as f64) / (1024.0 * 1024.0 * 1024.0))
}

fn fmt_gib_mib(mib: u64) -> String {
    format!("{:.1}", (mib as f64) / 1024.0)
}

fn centered_rect(percent_x: u16, height: u16, area: Rect) -> Rect {
    let h = height.min(area.height.saturating_sub(2)).max(5);
    let top_pad = area.height.saturating_sub(h) / 2;
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(top_pad),
            Constraint::Length(h),
            Constraint::Min(0),
        ])
        .split(area);
    let side = (100u16.saturating_sub(percent_x)) / 2;
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(side),
            Constraint::Percentage(percent_x),
            Constraint::Percentage(side),
        ])
        .split(vertical[1])[1]
}

pub fn render_ui(frame: &mut Frame<'_>, st: &UiViewState<'_>) {
    let is_loading = st.load_progress.state == "loading";
    let constraints = if is_loading {
        vec![
            Constraint::Length(1), // header
            Constraint::Length(3), // weight-loading progress bar
            Constraint::Min(4),    // chat transcript
            Constraint::Length(2), // live TPS + context gauge bar
            Constraint::Length(3), // input box
        ]
    } else {
        vec![
            Constraint::Length(1), // header
            Constraint::Min(4),    // chat transcript
            Constraint::Length(2), // live TPS + context gauge bar
            Constraint::Length(3), // input box
        ]
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(frame.area());

    let (header_area, progress_area, chat_area, metrics_area, input_area) = if is_loading {
        (chunks[0], Some(chunks[1]), chunks[2], chunks[3], chunks[4])
    } else {
        (chunks[0], None, chunks[1], chunks[2], chunks[3])
    };

    render_header(frame, header_area, st);
    if let Some(pa) = progress_area {
        render_load_progress(frame, pa, st);
    }
    render_transcript(frame, chat_area, st);
    render_metrics_bar(frame, metrics_area, st);
    render_input(frame, input_area, st);

    if let Some(modal) = st.modal {
        render_modal(frame, frame.area(), modal);
    }
}

fn render_header(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    let (badge_txt, badge_color) = if st.load_progress.state == "loading" {
        (" LOADING ", Color::Yellow)
    } else if st.engine_loaded {
        (" LOADED ", Color::Green)
    } else if st.load_progress.state == "error" {
        (" ERROR ", Color::Red)
    } else {
        (" UNLOADED ", Color::DarkGray)
    };

    let lease_txt = if st.lease_held { "lease:on" } else { "lease:off" };
    let line = Line::from(vec![
        Span::styled(
            " chardx ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            st.model_id,
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            badge_txt,
            Style::default()
                .fg(Color::Black)
                .bg(badge_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("  think:{}  {}  Ctrl+T:think", st.thinking_level, lease_txt),
            Style::default().fg(Color::DarkGray),
        ),
    ]);
    frame.render_widget(
        Paragraph::new(line).style(Style::default().bg(Color::Rgb(22, 24, 30))),
        area,
    );
}

/// Indicator 1: Byte-accurate (or animated indeterminate) weight-loading progress bar.
fn render_load_progress(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    let p = st.load_progress;
    let (ratio, label) = if p.exact && p.total_bytes > 0 {
        let r = ((p.done_bytes as f64) / (p.total_bytes as f64)).clamp(0.0, 1.0);
        let speed_gibs = p.bytes_per_sec / (1024.0 * 1024.0 * 1024.0);
        let lbl = if speed_gibs > 0.01 {
            format!(
                "Loading Qwen4 [{}] {:5.1}%  {}/{} GiB  ({:.2} GiB/s, {:.1}s)",
                p.stage,
                p.percent,
                fmt_gib_bytes(p.done_bytes),
                fmt_gib_bytes(p.total_bytes),
                speed_gibs,
                p.elapsed_s
            )
        } else {
            format!(
                "Loading Qwen4 [{}] {:5.1}%  {}/{} GiB  ({:.1}s)",
                p.stage,
                p.percent,
                fmt_gib_bytes(p.done_bytes),
                fmt_gib_bytes(p.total_bytes),
                p.elapsed_s
            )
        };
        (r, lbl)
    } else {
        // Smooth indeterminate bounce when running against an older engine without LOAD_PROGRESS
        let phase = ((st.tick % 40) as f64) / 40.0;
        let r = if phase <= 0.5 {
            phase * 2.0
        } else {
            (1.0 - phase) * 2.0
        };
        let spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"][(st.tick as usize) % 8];
        let lbl = format!(
            "{spinner} Loading Qwen4 weights [{}]…  elapsed {:.1}s",
            p.stage, p.elapsed_s
        );
        (r.clamp(0.05, 0.95), lbl)
    };

    let gauge = Gauge::default()
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Yellow))
                .title(" Model Weight Loading "),
        )
        .gauge_style(
            Style::default()
                .fg(Color::Yellow)
                .bg(Color::Rgb(35, 35, 45))
                .add_modifier(Modifier::BOLD),
        )
        .ratio(ratio)
        .label(label);
    frame.render_widget(gauge, area);
}

fn render_transcript(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    let mut lines: Vec<Line<'static>> = Vec::new();

    if st.entries.is_empty() && !st.streaming.active {
        lines.push(Line::from(Span::styled(
            "Ready. Type a prompt or /help for commands (/load, /unload, /compact, /thinking, /new, /quit).",
            Style::default().fg(Color::DarkGray),
        )));
    }

    for entry in st.entries {
        match entry {
            SessionEntry::User { text } => {
                lines.push(Line::from(vec![Span::styled(
                    "▶ You",
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                )]));
                for l in text.lines() {
                    lines.push(Line::from(Span::styled(
                        format!("  {l}"),
                        Style::default().fg(Color::White),
                    )));
                }
                lines.push(Line::from(""));
            }
            SessionEntry::Assistant {
                reasoning,
                text,
                tool_calls,
                stop_reason,
                ..
            } => {
                if !reasoning.is_empty() {
                    if st.show_thinking {
                        lines.push(Line::from(Span::styled(
                            "💭 Thinking",
                            Style::default()
                                .fg(Color::DarkGray)
                                .add_modifier(Modifier::ITALIC),
                        )));
                        for l in reasoning.lines() {
                            lines.push(Line::from(Span::styled(
                                format!("  {l}"),
                                Style::default()
                                    .fg(Color::DarkGray)
                                    .add_modifier(Modifier::ITALIC),
                            )));
                        }
                    } else {
                        let chars = reasoning.chars().count();
                        lines.push(Line::from(Span::styled(
                            format!("💭 [thinking collapsed: {chars} chars — press Ctrl+T to toggle]"),
                            Style::default().fg(Color::DarkGray),
                        )));
                    }
                }
                if !text.is_empty() {
                    lines.push(Line::from(Span::styled(
                        "◆ Assistant",
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    )));
                    for l in text.lines() {
                        lines.push(Line::from(format!("  {l}")));
                    }
                }
                for tc in tool_calls {
                    let arg_preview = if tc.arguments.chars().count() > 120 {
                        let head: String = tc.arguments.chars().take(120).collect();
                        format!("{head}…")
                    } else {
                        tc.arguments.clone()
                    };
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("⚙ tool:{} ", tc.name),
                            Style::default()
                                .fg(Color::Magenta)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(arg_preview, Style::default().fg(Color::DarkGray)),
                    ]));
                }
                if stop_reason == "incomplete" || stop_reason == "aborted" {
                    lines.push(Line::from(Span::styled(
                        format!("  [{stop_reason}]"),
                        Style::default().fg(Color::Yellow),
                    )));
                }
                lines.push(Line::from(""));
            }
            SessionEntry::ToolResult {
                tool_name,
                display_text,
                is_error,
                ..
            } => {
                let color = if *is_error { Color::Red } else { Color::Blue };
                let tag = if *is_error { "✖" } else { "✓" };
                lines.push(Line::from(Span::styled(
                    format!("  {tag} result:{tool_name}"),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                )));
                let all_lines: Vec<&str> = display_text.lines().collect();
                for l in all_lines.iter().take(10) {
                    lines.push(Line::from(Span::styled(
                        format!("    {l}"),
                        Style::default().fg(Color::Gray),
                    )));
                }
                if all_lines.len() > 10 {
                    lines.push(Line::from(Span::styled(
                        format!("    … (+{} more lines)", all_lines.len() - 10),
                        Style::default().fg(Color::DarkGray),
                    )));
                }
                lines.push(Line::from(""));
            }
            SessionEntry::Compaction { summary } => {
                lines.push(Line::from(Span::styled(
                    "━━ Context Compacted ━━",
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                )));
                for l in summary.lines().take(6) {
                    lines.push(Line::from(Span::styled(
                        format!("  {l}"),
                        Style::default().fg(Color::DarkGray),
                    )));
                }
                lines.push(Line::from(""));
            }
            SessionEntry::Notice { text, level } => {
                let (prefix, color) = match level {
                    NoticeLevel::Info => ("ℹ", Color::Cyan),
                    NoticeLevel::Warning => ("⚠", Color::Yellow),
                    NoticeLevel::Error => ("✖", Color::Red),
                };
                for (i, l) in text.lines().enumerate() {
                    let p = if i == 0 {
                        format!("{prefix} ")
                    } else {
                        "  ".to_string()
                    };
                    lines.push(Line::from(Span::styled(
                        format!("{p}{l}"),
                        Style::default().fg(color),
                    )));
                }
                lines.push(Line::from(""));
            }
        }
    }

    if st.streaming.active {
        let spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"][(st.tick as usize) % 8];
        if !st.streaming.reasoning.is_empty() {
            if st.show_thinking {
                lines.push(Line::from(Span::styled(
                    format!("💭 Thinking {spinner}"),
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::ITALIC),
                )));
                for l in st.streaming.reasoning.lines() {
                    lines.push(Line::from(Span::styled(
                        format!("  {l}"),
                        Style::default()
                            .fg(Color::DarkGray)
                            .add_modifier(Modifier::ITALIC),
                    )));
                }
            } else {
                lines.push(Line::from(Span::styled(
                    format!(
                        "💭 Thinking {spinner} ({} chars — Ctrl+T to show)",
                        st.streaming.reasoning.chars().count()
                    ),
                    Style::default().fg(Color::Yellow),
                )));
            }
        }
        if !st.streaming.text.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("◆ Assistant {spinner}"),
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            )));
            for l in st.streaming.text.lines() {
                lines.push(Line::from(format!("  {l}")));
            }
        } else if let Some(tool) = &st.streaming.active_tool {
            lines.push(Line::from(Span::styled(
                format!("⚙ Running {tool} {spinner}"),
                Style::default()
                    .fg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            )));
        } else if st.streaming.reasoning.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("{spinner} Generating… (Esc to abort)"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    let inner_width = area.width.saturating_sub(2).max(1) as usize;
    let total_wrapped_lines: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_width)
            }
        })
        .sum();
    let visible_h = area.height.saturating_sub(2) as usize;
    let max_scroll = total_wrapped_lines.saturating_sub(visible_h) as u16;
    let scroll_y = max_scroll.saturating_sub(st.scroll_from_bottom.min(max_scroll));

    let para = Paragraph::new(Text::from(lines))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Rgb(60, 66, 82))),
        )
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    frame.render_widget(para, area);
}

/// Indicators 2 & 3: Live Model TPS indicator + Context-Used indicator (with color warning).
fn render_metrics_bar(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    let m = st.metrics;
    let max_ctx = if m.max_ctx > 0 { m.max_ctx } else { st.max_ctx }.max(1);
    let used = m.used_tokens;
    let pct = ((used as f64) / (max_ctx as f64) * 100.0).clamp(0.0, 100.0);

    let ctx_color = if pct >= 85.0 {
        Color::Red
    } else if pct >= 60.0 {
        Color::Yellow
    } else {
        Color::Green
    };

    let bar_width = 12usize;
    let filled = ((pct / 100.0) * (bar_width as f64)).round() as usize;
    let filled = filled.min(bar_width);
    let ctx_bar = format!(
        "{}{}",
        "█".repeat(filled),
        "░".repeat(bar_width.saturating_sub(filled))
    );

    let (tps_span, phase_detail) = if st.streaming.active {
        if m.phase == "prefill" {
            (
                Span::styled(
                    format!(" ⚡ PF {:6.1} tok/s ", m.prefill_tps),
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
                format!(" prefill {}/{} ", m.prefill_done, m.prefill_total),
            )
        } else if m.live_tps > 0.0 || m.decode_tps > 0.0 {
            let live = if m.live_tps > 0.0 {
                m.live_tps
            } else {
                m.decode_tps
            };
            (
                Span::styled(
                    format!(" ⚡ {:5.1} tok/s ", live),
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                ),
                format!(
                    " avg {:.1} · out {} · pf {:.0} tok/s ",
                    m.decode_tps, m.output_tokens, m.prefill_tps
                ),
            )
        } else {
            (
                Span::styled(
                    " ⚡ Prefilling… ",
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
                String::new(),
            )
        }
    } else if m.decode_tps > 0.0 {
        (
            Span::styled(
                format!(" ● {:5.1} tok/s ", m.decode_tps),
                Style::default().fg(Color::Green),
            ),
            format!(" pf {:.0} tok/s · cached {} ", m.prefill_tps, fmt_tokens(m.cached_tokens)),
        )
    } else {
        (
            Span::styled(" ○ Idle ", Style::default().fg(Color::DarkGray)),
            String::new(),
        )
    };

    let line1 = Line::from(vec![
        tps_span,
        Span::styled(phase_detail, Style::default().fg(Color::DarkGray)),
        Span::raw("  │  "),
        Span::styled(
            format!(
                "ctx: {} / {} ({:.0}%) ",
                fmt_tokens(used),
                fmt_tokens(max_ctx),
                pct
            ),
            Style::default().fg(ctx_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!("[{ctx_bar}]"), Style::default().fg(ctx_color)),
    ]);

    let hint_line = Line::from(Span::styled(
        " Enter:send · Esc:abort · PgUp/PgDn:scroll · /load /unload /compact /thinking /new /quit",
        Style::default().fg(Color::DarkGray),
    ));

    frame.render_widget(
        Paragraph::new(vec![line1, hint_line]).style(Style::default().bg(Color::Rgb(22, 24, 30))),
        area,
    );
}

fn render_input(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    let title = if st.streaming.active {
        " Prompt (generating — press Esc to abort) "
    } else {
        " Prompt "
    };
    let border_color = if st.modal.is_some() {
        Color::DarkGray
    } else if st.streaming.active {
        Color::Yellow
    } else {
        Color::Cyan
    };

    let display = if st.input.is_empty() {
        Line::from(Span::styled(
            "Ask chardx to inspect files, run commands, or edit code…",
            Style::default().fg(Color::DarkGray),
        ))
    } else {
        Line::from(st.input)
    };

    let para = Paragraph::new(display).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(border_color))
            .title(title),
    );
    frame.render_widget(para, area);

    if st.modal.is_none() {
        let inner_w = area.width.saturating_sub(2).max(1) as usize;
        let col = st.cursor_chars.min(inner_w.saturating_sub(1)) as u16;
        frame.set_cursor_position((area.x + 1 + col, area.y + 1));
    }
}

fn render_modal(frame: &mut Frame<'_>, area: Rect, modal: &ActiveModal) {
    match modal {
        ActiveModal::LowRam { check, selected } => {
            let avail = fmt_gib_mib(check.mem_available_mib);
            let need = fmt_gib_mib(check.threshold_mib);
            let model = fmt_gib_mib(check.required_mib);
            let headroom = fmt_gib_mib(check.headroom_mib);
            let shortfall = fmt_gib_mib(check.shortfall_mib);
            let title = format!(
                " Insufficient RAM to load Qwen4 ({avail} GiB free / {need} GiB needed — free ~{shortfall} GiB) "
            );
            let detail = format!(
                "Need {need} GiB ({model} GiB model + {headroom} GiB headroom); {avail} GiB available."
            );

            let popup = centered_rect(76, 11, area);
            frame.render_widget(Clear, popup);
            let block = Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Yellow))
                .style(Style::default().bg(Color::Rgb(28, 24, 24)))
                .title(title);
            let inner = block.inner(popup);
            frame.render_widget(block, popup);

            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Min(4),
                    Constraint::Length(1),
                ])
                .split(inner);

            frame.render_widget(
                Paragraph::new(detail).wrap(Wrap { trim: false }),
                rows[0],
            );

            let choices = [
                "Retry",
                "Load anyway (ignore RAM check)",
                "Cancel",
            ];
            let items: Vec<ListItem<'_>> = choices
                .iter()
                .enumerate()
                .map(|(i, label)| {
                    if i == *selected {
                        ListItem::new(format!("▶ {label}")).style(
                            Style::default()
                                .fg(Color::Black)
                                .bg(Color::Yellow)
                                .add_modifier(Modifier::BOLD),
                        )
                    } else {
                        ListItem::new(format!("  {label}"))
                    }
                })
                .collect();
            frame.render_widget(List::new(items), rows[1]);
            frame.render_widget(
                Paragraph::new("↑/↓ or 1-3 to select · Enter to confirm · Esc to cancel")
                    .style(Style::default().fg(Color::DarkGray)),
                rows[2],
            );
        }
        ActiveModal::ApproveTool { prompt } => {
            let msg_lines = prompt.message.lines().count() as u16;
            let height = (msg_lines + 7).clamp(9, 22);
            let popup = centered_rect(76, height, area);
            frame.render_widget(Clear, popup);
            let block = Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Magenta))
                .style(Style::default().bg(Color::Rgb(26, 22, 34)))
                .title(format!(" {} ", prompt.title));
            let inner = block.inner(popup);
            frame.render_widget(block, popup);

            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(2)])
                .split(inner);

            frame.render_widget(
                Paragraph::new(prompt.message.as_str()).wrap(Wrap { trim: false }),
                rows[0],
            );
            frame.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(
                        " [y / Enter] Approve ",
                        Style::default()
                            .fg(Color::Black)
                            .bg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw("   "),
                    Span::styled(
                        " [n / Esc] Deny ",
                        Style::default()
                            .fg(Color::White)
                            .bg(Color::Red)
                            .add_modifier(Modifier::BOLD),
                    ),
                ])),
                rows[1],
            );
        }
    }
}
