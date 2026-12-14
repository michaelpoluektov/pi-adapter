use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Wrap};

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

/// Crisp, minimal monochrome icon for each tool type (zero Unicode emoji codepoints).
pub fn tool_icon(name: &str) -> &'static str {
    match name {
        "read" => "›",
        "edit" => "~",
        "write" => "+",
        "bash" => "$",
        "grep" => "/",
        "find" => "?",
        "ls" => "≡",
        "compact" => "=",
        s if s.starts_with('!') => "$",
        _ => "›",
    }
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

fn truncate_with_ellipsis(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    if max_chars <= 1 {
        return "…".repeat(max_chars);
    }
    let head: String = s.chars().take(max_chars - 1).collect();
    format!("{head}…")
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

/// Renders a single-row progress/context bar that seamlessly inherits `Color::Reset`
/// on unfilled cells (using a clean `─` hairline track rather than `░` shade blocks,
/// which terminals like Ghostty alpha-blend into a tinted rectangle that clashes with
/// the untinted label cells) and uses inverted contrast only under filled label cells.
fn render_bar_row(buf: &mut Buffer, area: Rect, ratio: f64, label: &str, fill_color: Color) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let w = area.width as usize;
    let y = area.y;
    let filled = ((w as f64) * ratio.clamp(0.0, 1.0)).round() as usize;
    let filled = filled.min(w);

    let display_label: String = if label.is_empty() {
        String::new()
    } else {
        let char_len = label.chars().count();
        if char_len + 2 <= w {
            format!(" {label} ")
        } else {
            label.chars().take(w).collect()
        }
    };
    let label_chars: Vec<char> = display_label.chars().collect();
    let label_len = label_chars.len();
    let label_start = w.saturating_sub(label_len) / 2;
    let label_end = label_start + label_len;

    for i in 0..w {
        let x = area.x + i as u16;
        let is_filled = i < filled;
        let cell = &mut buf[(x, y)];
        cell.reset();
        if label_len > 0 && i >= label_start && i < label_end {
            let mut ch_buf = [0u8; 4];
            let s = label_chars[i - label_start].encode_utf8(&mut ch_buf);
            cell.set_symbol(s);
            if is_filled {
                cell.set_style(
                    Style::default()
                        .fg(Color::Black)
                        .bg(fill_color)
                        .add_modifier(Modifier::BOLD),
                );
            } else {
                cell.set_style(
                    Style::default()
                        .fg(fill_color)
                        .bg(Color::Reset)
                        .add_modifier(Modifier::BOLD),
                );
            }
        } else if is_filled {
            cell.set_symbol("█");
            cell.set_style(Style::default().fg(fill_color).bg(Color::Reset));
        } else {
            cell.set_symbol("─");
            cell.set_style(Style::default().fg(Color::DarkGray).bg(Color::Reset));
        }
    }
}

pub fn render_ui(frame: &mut Frame<'_>, st: &UiViewState<'_>) {
    let is_loading = st.load_progress.state == "loading";
    let input_lines = st.input.split('\n').count().clamp(1, 6) as u16;
    let input_height = input_lines + 2;

    let constraints = if is_loading {
        vec![
            Constraint::Length(1),            // top header + stretching context bar + TPS
            Constraint::Length(3),            // prominent weight-loading progress bar
            Constraint::Min(4),               // chat transcript
            Constraint::Length(input_height), // prompt input box (no footer clutter)
        ]
    } else {
        vec![
            Constraint::Length(1),            // top header + stretching context bar + TPS
            Constraint::Min(4),               // chat transcript
            Constraint::Length(input_height), // prompt input box (no footer clutter)
        ]
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(frame.area());

    let (header_area, progress_area, chat_area, input_area) = if is_loading {
        (chunks[0], Some(chunks[1]), chunks[2], chunks[3])
    } else {
        (chunks[0], None, chunks[1], chunks[2])
    };

    render_header(frame, header_area, st);
    if let Some(pa) = progress_area {
        render_load_progress(frame, pa, st);
    }
    render_transcript(frame, chat_area, st);
    render_input(frame, input_area, st);

    if let Some(modal) = st.modal {
        render_modal(frame, frame.area(), modal);
    }
}

/// Top row: brand · model [· status] · think:<level> + stretching context gauge + concise TPS.
fn render_header(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    if area.width == 0 || area.height == 0 {
        return;
    }

    let m = st.metrics;
    let max_ctx = if m.max_ctx > 0 { m.max_ctx } else { st.max_ctx }.max(1);
    let used = m.used_tokens;
    let ratio = ((used as f64) / (max_ctx as f64)).clamp(0.0, 1.0);
    let pct = ratio * 100.0;
    let ctx_color = if pct >= 85.0 {
        Color::Red
    } else if pct >= 60.0 {
        Color::Yellow
    } else {
        Color::Green
    };

    // Concise TPS segment on the right edge (only when actively generating or after a turn).
    let tps_segment: Option<(String, Style)> = if st.streaming.active {
        if m.phase == "prefill" {
            let txt = if m.prefill_tps > 0.0 {
                format!(" pf {:.0} tok/s ", m.prefill_tps)
            } else {
                " prefilling… ".to_string()
            };
            Some((
                txt,
                Style::default()
                    .fg(Color::Cyan)
                    .bg(Color::Reset)
                    .add_modifier(Modifier::BOLD),
            ))
        } else if m.live_tps > 0.0 || m.decode_tps > 0.0 {
            let live = if m.live_tps > 0.0 {
                m.live_tps
            } else {
                m.decode_tps
            };
            Some((
                format!(" {live:.1} tok/s "),
                Style::default()
                    .fg(Color::Green)
                    .bg(Color::Reset)
                    .add_modifier(Modifier::BOLD),
            ))
        } else {
            Some((
                " prefilling… ".to_string(),
                Style::default()
                    .fg(Color::Cyan)
                    .bg(Color::Reset)
                    .add_modifier(Modifier::BOLD),
            ))
        }
    } else if m.decode_tps > 0.0 {
        Some((
            format!(" {:.1} tok/s ", m.decode_tps),
            Style::default().fg(Color::Green).bg(Color::Reset),
        ))
    } else {
        None
    };

    let tps_w = tps_segment
        .as_ref()
        .map(|(s, _)| s.chars().count() as u16)
        .unwrap_or(0);
    // Reserve 1 trailing col when no TPS badge is shown so the bar aligns cleanly with the right edge.
    let right_w = if tps_w > 0 { tps_w } else { 1 };

    // Brief status only if errored or unloaded (loading uses the dedicated progress bar right below).
    let status_tag: Option<(&str, Style)> = if st.load_progress.state == "error" {
        Some((
            "error",
            Style::default()
                .fg(Color::Red)
                .bg(Color::Reset)
                .add_modifier(Modifier::BOLD),
        ))
    } else if !st.engine_loaded && st.load_progress.state != "loading" {
        Some((
            "unloaded",
            Style::default().fg(Color::DarkGray).bg(Color::Reset),
        ))
    } else {
        None
    };

    let think_txt = format!("think:{}", st.thinking_level);
    let status_extra_w: u16 = status_tag
        .map(|(txt, _)| 3 + txt.chars().count() as u16)
        .unwrap_or(0);
    // " chardx · " (10) + status_extra_w + " · " (3) + think_txt + " " (1)
    let fixed_left_w = 10 + status_extra_w + 3 + think_txt.chars().count() as u16 + 1;
    let min_ctx_w = 21u16.min(area.width / 2);

    let full_model_w = st.model_id.chars().count() as u16;
    let avail_model_w = area
        .width
        .saturating_sub(fixed_left_w.saturating_add(right_w).saturating_add(min_ctx_w));
    let model_display = if full_model_w <= avail_model_w || avail_model_w == 0 {
        if avail_model_w == 0 && fixed_left_w + full_model_w + right_w >= area.width {
            truncate_with_ellipsis(st.model_id, 8)
        } else {
            st.model_id.to_string()
        }
    } else {
        truncate_with_ellipsis(st.model_id, avail_model_w.max(8) as usize)
    };

    let mut left_spans = vec![
        Span::styled(
            " chardx",
            Style::default()
                .fg(Color::Cyan)
                .bg(Color::Reset)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" · ", Style::default().fg(Color::DarkGray).bg(Color::Reset)),
        Span::styled(
            model_display.clone(),
            Style::default()
                .fg(Color::Reset)
                .bg(Color::Reset)
                .add_modifier(Modifier::BOLD),
        ),
    ];
    if let Some((tag, style)) = status_tag {
        left_spans.push(Span::styled(
            " · ",
            Style::default().fg(Color::DarkGray).bg(Color::Reset),
        ));
        left_spans.push(Span::styled(tag, style));
    }
    left_spans.push(Span::styled(
        " · ",
        Style::default().fg(Color::DarkGray).bg(Color::Reset),
    ));
    left_spans.push(Span::styled(
        think_txt,
        Style::default().fg(Color::DarkGray).bg(Color::Reset),
    ));
    left_spans.push(Span::styled(" ", Style::default().bg(Color::Reset)));

    let left_w = (fixed_left_w + model_display.chars().count() as u16).min(area.width);
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Length(left_w),
            Constraint::Min(0),
            Constraint::Length(right_w.min(area.width.saturating_sub(left_w))),
        ])
        .split(area);

    frame.render_widget(
        Paragraph::new(Line::from(left_spans)).style(Style::default().bg(Color::Reset)),
        cols[0],
    );

    let bar_area = cols[1];
    if bar_area.width > 0 {
        let full_lbl = format!("ctx {}/{} ({:.0}%)", fmt_tokens(used), fmt_tokens(max_ctx), pct);
        let med_lbl = format!("ctx {}/{}", fmt_tokens(used), fmt_tokens(max_ctx));
        let short_lbl = format!("ctx {:.0}%", pct);
        let tiny_lbl = format!("{:.0}%", pct);
        let bw = bar_area.width as usize;
        let label = if full_lbl.chars().count() <= bw {
            full_lbl
        } else if med_lbl.chars().count() <= bw {
            med_lbl
        } else if short_lbl.chars().count() <= bw {
            short_lbl
        } else if tiny_lbl.chars().count() <= bw {
            tiny_lbl
        } else {
            String::new()
        };
        render_bar_row(frame.buffer_mut(), bar_area, ratio, &label, ctx_color);
    }

    if let Some((tps_text, tps_style)) = tps_segment {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(tps_text, tps_style)))
                .style(Style::default().bg(Color::Reset)),
            cols[2],
        );
    }
}

/// Prominent byte-accurate (or animated indeterminate) weight-loading progress bar.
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

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Yellow).bg(Color::Reset))
        .style(Style::default().bg(Color::Reset))
        .title(" Model Weight Loading ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    render_bar_row(frame.buffer_mut(), inner, ratio, &label, Color::Yellow);
}

fn render_transcript(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    let mut lines: Vec<Line<'static>> = Vec::new();

    if st.entries.is_empty() && !st.streaming.active {
        lines.push(Line::from(Span::styled(
            "Ready. Type a prompt, or /help for commands and keybindings.",
            Style::default().fg(Color::DarkGray).bg(Color::Reset),
        )));
    }

    for entry in st.entries {
        match entry {
            SessionEntry::User { text } => {
                lines.push(Line::from(vec![Span::styled(
                    "▸ You",
                    Style::default()
                        .fg(Color::Cyan)
                        .bg(Color::Reset)
                        .add_modifier(Modifier::BOLD),
                )]));
                for l in text.lines() {
                    lines.push(Line::from(Span::styled(
                        format!("  {l}"),
                        Style::default().fg(Color::Reset).bg(Color::Reset),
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
                            "◦ Thinking",
                            Style::default()
                                .fg(Color::DarkGray)
                                .bg(Color::Reset)
                                .add_modifier(Modifier::ITALIC),
                        )));
                        for l in reasoning.lines() {
                            lines.push(Line::from(Span::styled(
                                format!("  {l}"),
                                Style::default()
                                    .fg(Color::DarkGray)
                                    .bg(Color::Reset)
                                    .add_modifier(Modifier::ITALIC),
                            )));
                        }
                    } else {
                        let chars = reasoning.chars().count();
                        lines.push(Line::from(Span::styled(
                            format!("◦ [thinking collapsed: {chars} chars · Ctrl+T to toggle]"),
                            Style::default().fg(Color::DarkGray).bg(Color::Reset),
                        )));
                    }
                }
                if !text.is_empty() {
                    lines.push(Line::from(Span::styled(
                        "◆ Assistant",
                        Style::default()
                            .fg(Color::Green)
                            .bg(Color::Reset)
                            .add_modifier(Modifier::BOLD),
                    )));
                    for l in text.lines() {
                        lines.push(Line::from(Span::styled(
                            format!("  {l}"),
                            Style::default().fg(Color::Reset).bg(Color::Reset),
                        )));
                    }
                }
                for tc in tool_calls {
                    let arg_preview = truncate_with_ellipsis(&tc.arguments, 120);
                    let icon = tool_icon(&tc.name);
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("{icon} {} ", tc.name),
                            Style::default()
                                .fg(Color::Magenta)
                                .bg(Color::Reset)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            arg_preview,
                            Style::default().fg(Color::DarkGray).bg(Color::Reset),
                        ),
                    ]));
                }
                if stop_reason == "incomplete" || stop_reason == "aborted" {
                    lines.push(Line::from(Span::styled(
                        format!("  [{stop_reason}]"),
                        Style::default().fg(Color::Yellow).bg(Color::Reset),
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
                let (tag, color) = if *is_error {
                    ("!", Color::Red)
                } else {
                    ("·", Color::Blue)
                };
                lines.push(Line::from(Span::styled(
                    format!("  {tag} result:{tool_name}"),
                    Style::default()
                        .fg(color)
                        .bg(Color::Reset)
                        .add_modifier(Modifier::BOLD),
                )));
                let all_lines: Vec<&str> = display_text.lines().collect();
                for l in all_lines.iter().take(10) {
                    lines.push(Line::from(Span::styled(
                        format!("    {l}"),
                        Style::default().fg(Color::Gray).bg(Color::Reset),
                    )));
                }
                if all_lines.len() > 10 {
                    lines.push(Line::from(Span::styled(
                        format!("    … (+{} more lines)", all_lines.len() - 10),
                        Style::default().fg(Color::DarkGray).bg(Color::Reset),
                    )));
                }
                lines.push(Line::from(""));
            }
            SessionEntry::Compaction { summary } => {
                lines.push(Line::from(Span::styled(
                    "── Context Compacted ──",
                    Style::default()
                        .fg(Color::Yellow)
                        .bg(Color::Reset)
                        .add_modifier(Modifier::BOLD),
                )));
                for l in summary.lines().take(6) {
                    lines.push(Line::from(Span::styled(
                        format!("  {l}"),
                        Style::default().fg(Color::DarkGray).bg(Color::Reset),
                    )));
                }
                lines.push(Line::from(""));
            }
            SessionEntry::Notice { text, level } => {
                let (prefix, color) = match level {
                    NoticeLevel::Info => ("·", Color::Cyan),
                    NoticeLevel::Warning => ("!", Color::Yellow),
                    NoticeLevel::Error => ("x", Color::Red),
                };
                for (i, l) in text.lines().enumerate() {
                    let p = if i == 0 {
                        format!("{prefix} ")
                    } else {
                        "  ".to_string()
                    };
                    lines.push(Line::from(Span::styled(
                        format!("{p}{l}"),
                        Style::default().fg(color).bg(Color::Reset),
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
                    format!("◦ Thinking {spinner}"),
                    Style::default()
                        .fg(Color::Yellow)
                        .bg(Color::Reset)
                        .add_modifier(Modifier::ITALIC),
                )));
                for l in st.streaming.reasoning.lines() {
                    lines.push(Line::from(Span::styled(
                        format!("  {l}"),
                        Style::default()
                            .fg(Color::DarkGray)
                            .bg(Color::Reset)
                            .add_modifier(Modifier::ITALIC),
                    )));
                }
            } else {
                lines.push(Line::from(Span::styled(
                    format!(
                        "◦ Thinking {spinner} ({} chars · Ctrl+T to show)",
                        st.streaming.reasoning.chars().count()
                    ),
                    Style::default().fg(Color::Yellow).bg(Color::Reset),
                )));
            }
        }
        if !st.streaming.text.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("◆ Assistant {spinner}"),
                Style::default()
                    .fg(Color::Green)
                    .bg(Color::Reset)
                    .add_modifier(Modifier::BOLD),
            )));
            for l in st.streaming.text.lines() {
                lines.push(Line::from(Span::styled(
                    format!("  {l}"),
                    Style::default().fg(Color::Reset).bg(Color::Reset),
                )));
            }
        } else if let Some(tool) = &st.streaming.active_tool {
            let icon = tool_icon(tool);
            lines.push(Line::from(Span::styled(
                format!("{icon} running {tool} {spinner}"),
                Style::default()
                    .fg(Color::Magenta)
                    .bg(Color::Reset)
                    .add_modifier(Modifier::BOLD),
            )));
        } else if st.streaming.reasoning.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("{spinner} Generating…"),
                Style::default().fg(Color::Yellow).bg(Color::Reset),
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
        .style(Style::default().bg(Color::Reset))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray).bg(Color::Reset))
                .style(Style::default().bg(Color::Reset)),
        )
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    frame.render_widget(para, area);
}

fn render_input(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    let title = if st.streaming.active {
        " Prompt (generating) "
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
        Text::from(Line::from(Span::styled(
            "Ask chardx to inspect files, run commands, or edit code…",
            Style::default().fg(Color::DarkGray).bg(Color::Reset),
        )))
    } else {
        let input_lines: Vec<Line<'_>> = st
            .input
            .split('\n')
            .map(|l| {
                Line::from(Span::styled(
                    l,
                    Style::default().fg(Color::Reset).bg(Color::Reset),
                ))
            })
            .collect();
        Text::from(input_lines)
    };

    let para = Paragraph::new(display)
        .style(Style::default().bg(Color::Reset))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(border_color).bg(Color::Reset))
                .style(Style::default().bg(Color::Reset))
                .title(title),
        );
    frame.render_widget(para, area);

    if st.modal.is_none() {
        let inner_w = area.width.saturating_sub(2).max(1) as usize;
        let inner_h = area.height.saturating_sub(2).max(1) as usize;
        let mut row = 0usize;
        let mut col = 0usize;
        for ch in st.input.chars().take(st.cursor_chars) {
            if ch == '\n' {
                row += 1;
                col = 0;
            } else {
                col += 1;
            }
        }
        let cx = col.min(inner_w.saturating_sub(1)) as u16;
        let cy = row.min(inner_h.saturating_sub(1)) as u16;
        frame.set_cursor_position((area.x + 1 + cx, area.y + 1 + cy));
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
                " Insufficient RAM to load Qwen4 ({avail} GiB free / {need} GiB needed · free ~{shortfall} GiB) "
            );
            let detail = format!(
                "Need {need} GiB ({model} GiB model + {headroom} GiB headroom); {avail} GiB available."
            );

            let popup = centered_rect(76, 11, area);
            frame.render_widget(Clear, popup);
            let block = Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Yellow).bg(Color::Reset))
                .style(Style::default().bg(Color::Reset))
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
                Paragraph::new(detail)
                    .style(Style::default().bg(Color::Reset))
                    .wrap(Wrap { trim: false }),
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
                        ListItem::new(format!("▸ {label}")).style(
                            Style::default()
                                .fg(Color::Black)
                                .bg(Color::Yellow)
                                .add_modifier(Modifier::BOLD),
                        )
                    } else {
                        ListItem::new(format!("  {label}"))
                            .style(Style::default().bg(Color::Reset))
                    }
                })
                .collect();
            frame.render_widget(
                List::new(items).style(Style::default().bg(Color::Reset)),
                rows[1],
            );
            frame.render_widget(
                Paragraph::new("Up/Down or 1-3 to select · Enter to confirm · Esc to cancel")
                    .style(Style::default().fg(Color::DarkGray).bg(Color::Reset)),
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
                .border_style(Style::default().fg(Color::Magenta).bg(Color::Reset))
                .style(Style::default().bg(Color::Reset))
                .title(format!(" {} ", prompt.title));
            let inner = block.inner(popup);
            frame.render_widget(block, popup);

            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(2)])
                .split(inner);

            frame.render_widget(
                Paragraph::new(prompt.message.as_str())
                    .style(Style::default().bg(Color::Reset))
                    .wrap(Wrap { trim: false }),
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
                    Span::styled("   ", Style::default().bg(Color::Reset)),
                    Span::styled(
                        " [n / Esc] Deny ",
                        Style::default()
                            .fg(Color::White)
                            .bg(Color::Red)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]))
                .style(Style::default().bg(Color::Reset)),
                rows[1],
            );
        }
    }
}
