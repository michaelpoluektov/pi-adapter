use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Wrap};
use serde_json::Value;

use crate::client::{ClientMetrics, ClientToolCall};
use crate::manager::{LoadProgressSnapshot, MemoryCheck};
use crate::tools::gate::ApprovalPrompt;
use crate::tui::render::{highlight_bash, render_approval_message, render_diff, render_markdown};
use crate::tui::session::{NoticeLevel, SessionEntry};

const SPINNER: [&str; 8] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"];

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

fn reset_bg() -> Style {
    Style::default().bg(Color::Reset)
}

fn fg(c: Color) -> Style {
    Style::default().fg(c).bg(Color::Reset)
}

fn fg_bold(c: Color) -> Style {
    fg(c).add_modifier(Modifier::BOLD)
}

fn fg_italic(c: Color) -> Style {
    fg(c).add_modifier(Modifier::ITALIC)
}

fn push_indented(lines: &mut Vec<Line<'static>>, prefix: &str, text: &str, style: Style) {
    for l in text.lines() {
        lines.push(Line::from(Span::styled(format!("{prefix}{l}"), style)));
    }
}

fn bordered_block(border_color: Color) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_style(fg(border_color))
        .style(reset_bg())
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
    if s.chars().count() <= max_chars {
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
    let filled = (((w as f64) * ratio.clamp(0.0, 1.0)).round() as usize).min(w);

    let display_label: String = if label.is_empty() {
        String::new()
    } else if label.chars().count() + 2 <= w {
        format!(" {label} ")
    } else {
        label.chars().take(w).collect()
    };
    let label_chars: Vec<char> = display_label.chars().collect();
    let label_len = label_chars.len();
    let label_start = w.saturating_sub(label_len) / 2;
    let label_end = label_start + label_len;

    let filled_label_style = Style::default()
        .fg(Color::Black)
        .bg(fill_color)
        .add_modifier(Modifier::BOLD);

    for i in 0..w {
        let cell = &mut buf[(area.x + i as u16, y)];
        let is_filled = i < filled;
        cell.reset();
        if label_len > 0 && i >= label_start && i < label_end {
            let mut ch_buf = [0u8; 4];
            cell.set_symbol(label_chars[i - label_start].encode_utf8(&mut ch_buf));
            cell.set_style(if is_filled {
                filled_label_style
            } else {
                fg_bold(fill_color)
            });
        } else if is_filled {
            cell.set_symbol("█");
            cell.set_style(fg(fill_color));
        } else {
            cell.set_symbol("─");
            cell.set_style(fg(Color::DarkGray));
        }
    }
}

pub fn render_ui(frame: &mut Frame<'_>, st: &UiViewState<'_>) {
    let is_loading = st.load_progress.state == "loading";
    let input_height = st.input.split('\n').count().clamp(1, 6) as u16 + 2;

    let constraints = if is_loading {
        vec![
            Constraint::Length(1),
            Constraint::Length(3),
            Constraint::Min(4),
            Constraint::Length(input_height),
        ]
    } else {
        vec![
            Constraint::Length(1),
            Constraint::Min(4),
            Constraint::Length(input_height),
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

    let tps_segment: Option<(String, Style)> = if st.streaming.active {
        if m.phase == "prefill" {
            let txt = if m.prefill_tps > 0.0 {
                format!(" pf {:.0} tok/s ", m.prefill_tps)
            } else {
                " prefilling… ".to_string()
            };
            Some((txt, fg_bold(Color::Cyan)))
        } else if m.live_tps > 0.0 || m.decode_tps > 0.0 {
            let live = if m.live_tps > 0.0 {
                m.live_tps
            } else {
                m.decode_tps
            };
            Some((format!(" {live:.1} tok/s "), fg_bold(Color::Green)))
        } else {
            Some((" prefilling… ".to_string(), fg_bold(Color::Cyan)))
        }
    } else if m.decode_tps > 0.0 {
        Some((format!(" {:.1} tok/s ", m.decode_tps), fg(Color::Green)))
    } else {
        None
    };

    let tps_w = tps_segment
        .as_ref()
        .map(|(s, _)| s.chars().count() as u16)
        .unwrap_or(0);
    let right_w = tps_w.max(1);

    let status_tag: Option<(&str, Style)> = if st.load_progress.state == "error" {
        Some(("error", fg_bold(Color::Red)))
    } else if !st.engine_loaded && st.load_progress.state != "loading" {
        Some(("unloaded", fg(Color::DarkGray)))
    } else {
        None
    };

    let think_txt = format!("think:{}", st.thinking_level);
    let status_extra_w: u16 = status_tag
        .map(|(txt, _)| 3 + txt.chars().count() as u16)
        .unwrap_or(0);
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

    let sep = Span::styled(" · ", fg(Color::DarkGray));
    let mut left_spans = vec![
        Span::styled(" chardx", fg_bold(Color::Cyan)),
        sep.clone(),
        Span::styled(model_display.clone(), fg_bold(Color::Reset)),
    ];
    if let Some((tag, style)) = status_tag {
        left_spans.push(sep.clone());
        left_spans.push(Span::styled(tag, style));
    }
    left_spans.push(sep);
    left_spans.push(Span::styled(think_txt, fg(Color::DarkGray)));
    left_spans.push(Span::styled(" ", reset_bg()));

    let left_w = (fixed_left_w + model_display.chars().count() as u16).min(area.width);
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Length(left_w),
            Constraint::Min(0),
            Constraint::Length(right_w.min(area.width.saturating_sub(left_w))),
        ])
        .split(area);

    frame.render_widget(Paragraph::new(Line::from(left_spans)).style(reset_bg()), cols[0]);

    let bar_area = cols[1];
    if bar_area.width > 0 {
        let bw = bar_area.width as usize;
        let candidates = [
            format!("ctx {}/{} ({:.0}%)", fmt_tokens(used), fmt_tokens(max_ctx), pct),
            format!("ctx {}/{}", fmt_tokens(used), fmt_tokens(max_ctx)),
            format!("ctx {:.0}%", pct),
            format!("{:.0}%", pct),
        ];
        let label = candidates
            .into_iter()
            .find(|c| c.chars().count() <= bw)
            .unwrap_or_default();
        render_bar_row(frame.buffer_mut(), bar_area, ratio, &label, ctx_color);
    }

    if let Some((tps_text, tps_style)) = tps_segment {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(tps_text, tps_style))).style(reset_bg()),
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
        let speed_part = if speed_gibs > 0.01 {
            format!("{speed_gibs:.2} GiB/s, ")
        } else {
            String::new()
        };
        let lbl = format!(
            "Loading Qwen4 [{}] {:5.1}%  {}/{} GiB  ({speed_part}{:.1}s)",
            p.stage,
            p.percent,
            fmt_gib_bytes(p.done_bytes),
            fmt_gib_bytes(p.total_bytes),
            p.elapsed_s
        );
        (r, lbl)
    } else {
        let phase = ((st.tick % 40) as f64) / 40.0;
        let r = if phase <= 0.5 {
            phase * 2.0
        } else {
            (1.0 - phase) * 2.0
        };
        let spinner = SPINNER[(st.tick as usize) % SPINNER.len()];
        let lbl = format!(
            "{spinner} Loading Qwen4 weights [{}]…  elapsed {:.1}s",
            p.stage, p.elapsed_s
        );
        (r.clamp(0.05, 0.95), lbl)
    };

    let block = bordered_block(Color::Yellow).title(" Model Weight Loading ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    render_bar_row(frame.buffer_mut(), inner, ratio, &label, Color::Yellow);
}

fn push_thinking(
    lines: &mut Vec<Line<'static>>,
    reasoning: &str,
    show_thinking: bool,
    spinner: Option<&str>,
) {
    if reasoning.is_empty() {
        return;
    }
    if show_thinking {
        let (hdr, style) = match spinner {
            Some(sp) => (format!("◦ Thinking {sp}"), fg_italic(Color::Yellow)),
            None => ("◦ Thinking".to_string(), fg_italic(Color::DarkGray)),
        };
        lines.push(Line::from(Span::styled(hdr, style)));
        push_indented(lines, "  ", reasoning, fg_italic(Color::DarkGray));
    } else {
        let chars = reasoning.chars().count();
        let (label, style) = match spinner {
            Some(sp) => (
                format!("◦ Thinking {sp} ({chars} chars · Ctrl+T to show)"),
                fg(Color::Yellow),
            ),
            None => (
                format!("◦ [thinking collapsed: {chars} chars · Ctrl+T to toggle]"),
                fg(Color::DarkGray),
            ),
        };
        lines.push(Line::from(Span::styled(label, style)));
    }
}

fn push_assistant_text(lines: &mut Vec<Line<'static>>, text: &str, spinner: Option<&str>) {
    if text.is_empty() {
        return;
    }
    let hdr = match spinner {
        Some(sp) => format!("◆ Assistant {sp}"),
        None => "◆ Assistant".to_string(),
    };
    lines.push(Line::from(Span::styled(hdr, fg_bold(Color::Green))));
    let md_lines = render_markdown(text, "  ");
    if md_lines.is_empty() {
        push_indented(lines, "  ", text, fg(Color::Reset));
    } else {
        lines.extend(md_lines);
    }
}

fn extract_edit_pair(val: &Value) -> Option<(String, String)> {
    let old_t = val
        .get("oldText")
        .or_else(|| val.get("old_string"))
        .and_then(|v| v.as_str())?;
    let new_t = val
        .get("newText")
        .or_else(|| val.get("new_string"))
        .and_then(|v| v.as_str())?;
    Some((old_t.to_string(), new_t.to_string()))
}

fn extract_edit_preview(args: &Value) -> Option<(String, String, String, usize)> {
    let path = args
        .get("path")
        .or_else(|| args.get("file_path"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())?
        .to_string();

    if let Some(edits_val) = args.get("edits") {
        let parsed_owned;
        let resolved = if let Value::String(s) = edits_val {
            parsed_owned = serde_json::from_str::<Value>(s).ok();
            parsed_owned.as_ref().unwrap_or(edits_val)
        } else {
            edits_val
        };
        match resolved {
            Value::Array(arr) if !arr.is_empty() => {
                if let Some((old_t, new_t)) = extract_edit_pair(&arr[0]) {
                    return Some((path, old_t, new_t, arr.len()));
                }
            }
            Value::Object(_) => {
                if let Some((old_t, new_t)) = extract_edit_pair(resolved) {
                    return Some((path, old_t, new_t, 1));
                }
            }
            _ => {}
        }
    }

    let (old_t, new_t) = extract_edit_pair(args)?;
    Some((path, old_t, new_t, 1))
}

fn push_tool_call(lines: &mut Vec<Line<'static>>, tc: &ClientToolCall) {
    if tc.name == "bash"
        && let Ok(val) = serde_json::from_str::<Value>(&tc.arguments)
        && let Some(cmd) = val.get("command").and_then(|v| v.as_str())
        && !cmd.trim().is_empty()
    {
        let single_line = cmd
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ; ");
        let preview = truncate_with_ellipsis(&single_line, 120);
        let mut spans = vec![Span::styled("$ bash ", fg_bold(Color::Magenta))];
        spans.extend(highlight_bash(&preview));
        lines.push(Line::from(spans));
        return;
    }

    if tc.name == "edit"
        && let Ok(val) = serde_json::from_str::<Value>(&tc.arguments)
        && let Some((path, old_t, new_t, total)) = extract_edit_preview(&val)
    {
        let mut hdr_spans = vec![
            Span::styled("~ edit ", fg_bold(Color::Magenta)),
            Span::styled(path.clone(), fg(Color::Cyan)),
        ];
        if total > 1 {
            hdr_spans.push(Span::styled(
                format!(" (+{} more edit(s))", total - 1),
                fg(Color::DarkGray),
            ));
        }
        lines.push(Line::from(hdr_spans));
        lines.extend(render_diff(&old_t, &new_t, Some(&path), "  ", 6));
        return;
    }

    lines.push(Line::from(vec![
        Span::styled(
            format!("{} {} ", tool_icon(&tc.name), tc.name),
            fg_bold(Color::Magenta),
        ),
        Span::styled(
            truncate_with_ellipsis(&tc.arguments, 120),
            fg(Color::DarkGray),
        ),
    ]));
}

fn push_user_entry(lines: &mut Vec<Line<'static>>, text: &str) {
    lines.push(Line::from(Span::styled("▸ You", fg_bold(Color::Cyan))));
    let mut raw_lines = text.lines();
    if let Some(first) = raw_lines.next()
        && let Some(cmd) = first.strip_prefix("Ran `").and_then(|s| s.strip_suffix('`'))
    {
        let mut cmd_spans = vec![Span::styled("  $ ", fg_bold(Color::Magenta))];
        cmd_spans.extend(highlight_bash(cmd));
        lines.push(Line::from(cmd_spans));

        let mut body: Vec<&str> = raw_lines.collect();
        if body.first().copied() == Some("```") && body.last().copied() == Some("```") && body.len() >= 2 {
            body = body[1..body.len() - 1].to_vec();
        }
        for l in body {
            let style = if l == "(no output)" {
                fg(Color::DarkGray)
            } else {
                fg(Color::Gray)
            };
            lines.push(Line::from(Span::styled(format!("    {l}"), style)));
        }
        return;
    }
    push_indented(lines, "  ", text, fg(Color::Reset));
}

fn render_transcript(frame: &mut Frame<'_>, area: Rect, st: &UiViewState<'_>) {
    let mut lines: Vec<Line<'static>> = Vec::new();

    if st.entries.is_empty() && !st.streaming.active {
        lines.push(Line::from(Span::styled(
            "Ready. Type a prompt, or /help for commands and keybindings.",
            fg(Color::DarkGray),
        )));
    }

    for entry in st.entries {
        match entry {
            SessionEntry::User { text } => {
                push_user_entry(&mut lines, text);
                lines.push(Line::from(""));
            }
            SessionEntry::Assistant {
                reasoning,
                text,
                tool_calls,
                stop_reason,
                ..
            } => {
                push_thinking(&mut lines, reasoning, st.show_thinking, None);
                push_assistant_text(&mut lines, text, None);
                for tc in tool_calls {
                    push_tool_call(&mut lines, tc);
                }
                if stop_reason == "incomplete" || stop_reason == "aborted" {
                    lines.push(Line::from(Span::styled(
                        format!("  [{stop_reason}]"),
                        fg(Color::Yellow),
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
                    fg_bold(color),
                )));
                let all_lines: Vec<&str> = display_text.lines().collect();
                for l in all_lines.iter().take(10) {
                    lines.push(Line::from(Span::styled(format!("    {l}"), fg(Color::Gray))));
                }
                if all_lines.len() > 10 {
                    lines.push(Line::from(Span::styled(
                        format!("    … (+{} more lines)", all_lines.len() - 10),
                        fg(Color::DarkGray),
                    )));
                }
                lines.push(Line::from(""));
            }
            SessionEntry::Compaction { summary } => {
                lines.push(Line::from(Span::styled(
                    "── Context Compacted ──",
                    fg_bold(Color::Yellow),
                )));
                for l in summary.lines().take(6) {
                    lines.push(Line::from(Span::styled(
                        format!("  {l}"),
                        fg(Color::DarkGray),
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
                let mut raw_lines = text.lines();
                if let Some(first) = raw_lines.next()
                    && let Some(cmd) = first.strip_prefix("$ ")
                {
                    let mut cmd_spans = vec![
                        Span::styled(format!("{prefix} "), fg(color)),
                        Span::styled("$ ", fg_bold(Color::Magenta)),
                    ];
                    cmd_spans.extend(highlight_bash(cmd));
                    lines.push(Line::from(cmd_spans));
                    for l in raw_lines {
                        lines.push(Line::from(Span::styled(format!("  {l}"), fg(Color::Gray))));
                    }
                } else {
                    for (i, l) in text.lines().enumerate() {
                        let p = if i == 0 {
                            format!("{prefix} ")
                        } else {
                            "  ".to_string()
                        };
                        lines.push(Line::from(Span::styled(format!("{p}{l}"), fg(color))));
                    }
                }
                lines.push(Line::from(""));
            }
        }
    }

    if st.streaming.active {
        let spinner = SPINNER[(st.tick as usize) % SPINNER.len()];
        push_thinking(
            &mut lines,
            &st.streaming.reasoning,
            st.show_thinking,
            Some(spinner),
        );
        if !st.streaming.text.is_empty() {
            push_assistant_text(&mut lines, &st.streaming.text, Some(spinner));
        } else if let Some(tool) = &st.streaming.active_tool {
            if let Some(cmd) = tool.strip_prefix('!') {
                let mut spans = vec![Span::styled("$ running ", fg_bold(Color::Magenta))];
                spans.extend(highlight_bash(&truncate_with_ellipsis(cmd, 80)));
                spans.push(Span::styled(format!(" {spinner}"), fg_bold(Color::Magenta)));
                lines.push(Line::from(spans));
            } else {
                lines.push(Line::from(Span::styled(
                    format!("{} running {tool} {spinner}", tool_icon(tool)),
                    fg_bold(Color::Magenta),
                )));
            }
        } else if st.streaming.reasoning.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("{spinner} Generating…"),
                fg(Color::Yellow),
            )));
        }
    }

    let inner_width = area.width.saturating_sub(2).max(1) as usize;
    let total_wrapped_lines: usize = lines
        .iter()
        .map(|l| l.width().div_ceil(inner_width).max(1))
        .sum();
    let visible_h = area.height.saturating_sub(2) as usize;
    let max_scroll = total_wrapped_lines.saturating_sub(visible_h) as u16;
    let scroll_y = max_scroll.saturating_sub(st.scroll_from_bottom.min(max_scroll));

    let para = Paragraph::new(Text::from(lines))
        .style(reset_bg())
        .block(bordered_block(Color::DarkGray))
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
            fg(Color::DarkGray),
        )))
    } else {
        Text::from(
            st.input
                .split('\n')
                .map(|l| Line::from(Span::styled(l, fg(Color::Reset))))
                .collect::<Vec<_>>(),
        )
    };

    let para = Paragraph::new(display)
        .style(reset_bg())
        .block(bordered_block(border_color).title(title));
    frame.render_widget(para, area);

    if st.modal.is_none() {
        let inner_w = area.width.saturating_sub(2).max(1) as usize;
        let inner_h = area.height.saturating_sub(2).max(1) as usize;
        let (mut row, mut col) = (0usize, 0usize);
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
            let block = bordered_block(Color::Yellow).title(title);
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
                    .style(reset_bg())
                    .wrap(Wrap { trim: false }),
                rows[0],
            );

            let choices = ["Retry", "Load anyway (ignore RAM check)", "Cancel"];
            let selected_style = Style::default()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .add_modifier(Modifier::BOLD);
            let items: Vec<ListItem<'_>> = choices
                .iter()
                .enumerate()
                .map(|(i, label)| {
                    if i == *selected {
                        ListItem::new(format!("▸ {label}")).style(selected_style)
                    } else {
                        ListItem::new(format!("  {label}")).style(reset_bg())
                    }
                })
                .collect();
            frame.render_widget(List::new(items).style(reset_bg()), rows[1]);
            frame.render_widget(
                Paragraph::new("Up/Down or 1-3 to select · Enter to confirm · Esc to cancel")
                    .style(fg(Color::DarkGray)),
                rows[2],
            );
        }
        ActiveModal::ApproveTool { prompt } => {
            let body = render_approval_message(prompt);
            let height = (body.lines.len() as u16 + 6).clamp(9, 26);
            let popup = centered_rect(76, height, area);
            frame.render_widget(Clear, popup);
            let block = bordered_block(Color::Magenta).title(format!(" {} ", prompt.title));
            let inner = block.inner(popup);
            frame.render_widget(block, popup);

            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(2)])
                .split(inner);

            frame.render_widget(
                Paragraph::new(body)
                    .style(reset_bg())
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
                    Span::styled("   ", reset_bg()),
                    Span::styled(
                        " [n / Esc] Deny ",
                        Style::default()
                            .fg(Color::White)
                            .bg(Color::Red)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]))
                .style(reset_bg()),
                rows[1],
            );
        }
    }
}
