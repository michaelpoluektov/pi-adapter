//! Inline `pi-tui`-style layout & rendering for finalized transcript entries and the
//! height-clamped live bottom viewport (streaming preview, inline modals, auto-expanding
//! UTF-8 input composer, and compact 1-line bottom status bar).

use std::io;

use serde_json::Value;

use crate::client::{ClientMetrics, ClientToolCall};
use crate::manager::{LoadProgressSnapshot, MemoryCheck};
use crate::tools::gate::ApprovalPrompt;
use crate::tui::render::{highlight_bash, render_approval_message, render_diff, render_markdown};
use crate::tui::session::{NoticeLevel, SessionEntry};
pub use crate::tui::style::wrap_styled_lines;
use crate::tui::style::{
    Color, Line, Modifier, Span, Style, encode_styled_line, encode_styled_line_clamped,
    grapheme_clusters, grapheme_display_width, str_display_width, truncate_styled_line,
};
use crate::tui::term::{
    EncodedRow, InlineRenderer, RenderSink, ViewportCursor, ViewportFrame, max_viewport_height,
};
use crate::util::{needs_tui_sanitize, sanitize_for_tui, sanitize_for_tui_cow};

const SPINNER: [&str; 8] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"];
const COMPACT_TOOL_PREVIEW_LINES: usize = 5;
const MAX_STREAMING_PREVIEW_ROWS: usize = 18;
const MAX_INPUT_EXPAND_ROWS: usize = 8;

#[derive(Debug, Clone)]
pub enum ActiveModal {
    LowRam {
        check: MemoryCheck,
        for_vision: bool,
        selected: usize, // 0 = Retry, 1 = Load [Vision] anyway, 2 = Cancel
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

/// Layout metrics computed during inline viewport rendering so `TuiRuntime` keeps input
/// navigation and internal scrolling exact.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UiRenderOutcome {
    pub viewport_height: usize,
    pub input_visual_rows: usize,
    pub input_inner_w: usize,
    pub input_scroll_row: usize,
    pub input_cursor_row: usize,
    pub input_cursor_col: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputRow {
    pub text: String,
    pub start_char: usize,
    pub end_char: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputLayout {
    pub rows: Vec<InputRow>,
    pub cursor_row: usize,
    pub cursor_col: usize,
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
    pub show_tool_output: bool,
    pub input: &'a str,
    pub cursor_chars: usize,
    pub input_scroll_row: usize,
    pub modal: Option<&'a ActiveModal>,
    pub tick: u64,
}

#[derive(Debug, Default)]
pub struct ApprovalModalCache {
    cached: Option<CachedApprovalModal>,
}

#[derive(Debug)]
struct CachedApprovalModal {
    prompt: ApprovalPrompt,
    clean_title: String,
    body_width: usize,
    wrapped: Vec<Line<'static>>,
}

impl ApprovalModalCache {
    pub fn clear(&mut self) {
        self.cached = None;
    }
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

fn fg_dim_italic(c: Color) -> Style {
    fg(c).add_modifier(Modifier::DIM | Modifier::ITALIC)
}

fn fg_italic(c: Color) -> Style {
    fg(c).add_modifier(Modifier::ITALIC)
}

fn sanitize_single_line(s: &str) -> String {
    let clean = sanitize_for_tui_cow(s);
    if clean.contains('\n') {
        clean.replace('\n', " ")
    } else {
        clean.into_owned()
    }
}

fn push_indented(lines: &mut Vec<Line<'static>>, prefix: &str, text: &str, style: Style) {
    let clean = sanitize_for_tui_cow(text);
    for l in clean.lines() {
        lines.push(Line::from(Span::styled(format!("{prefix}{l}"), style)));
    }
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

fn input_grapheme_display<'a>(sym: &'a str, cur_col: usize) -> std::borrow::Cow<'a, str> {
    if sym == "\t" {
        let spaces = 4 - (cur_col % 4);
        return std::borrow::Cow::Owned(" ".repeat(spaces));
    }
    if needs_tui_sanitize(sym) {
        return std::borrow::Cow::Owned(sanitize_single_line(sym));
    }
    std::borrow::Cow::Borrowed(sym)
}

/// Lay out prompt input into soft-wrapped visual rows of display width `<= inner_w.max(1)`
/// and compute the exact `(cursor_row, cursor_col)` for `cursor_chars`.
pub fn layout_input(input: &str, cursor_chars: usize, inner_w: usize) -> InputLayout {
    let w = inner_w.max(1);
    let total_chars = input.chars().count();
    let cursor = cursor_chars.min(total_chars);

    let mut rows: Vec<InputRow> = Vec::new();
    let mut cursor_pos: Option<(usize, usize)> = None;
    let mut char_idx = 0usize;

    for logical_line in input.split('\n') {
        let mut row_text = String::new();
        let mut row_start_char = char_idx;
        let mut row_w = 0usize;

        for sym in grapheme_clusters(logical_line) {
            let g_chars = sym.chars().count();
            let mut disp = input_grapheme_display(sym, row_w);
            let mut gw = str_display_width(disp.as_ref());

            if row_w > 0 && row_w + gw > w {
                rows.push(InputRow {
                    text: std::mem::take(&mut row_text),
                    start_char: row_start_char,
                    end_char: char_idx,
                });
                row_start_char = char_idx;
                row_w = 0;
                if sym == "\t" {
                    disp = input_grapheme_display(sym, 0);
                    gw = str_display_width(disp.as_ref());
                }
            }

            if cursor_pos.is_none() && cursor >= char_idx && cursor < char_idx + g_chars {
                cursor_pos = Some((rows.len(), row_w.min(w.saturating_sub(1))));
            }

            row_text.push_str(disp.as_ref());
            row_w += gw;
            char_idx += g_chars;
        }

        if cursor_pos.is_none() && cursor == char_idx {
            if row_w >= w {
                rows.push(InputRow {
                    text: row_text,
                    start_char: row_start_char,
                    end_char: char_idx,
                });
                rows.push(InputRow {
                    text: String::new(),
                    start_char: char_idx,
                    end_char: char_idx,
                });
                cursor_pos = Some((rows.len() - 1, 0));
            } else {
                cursor_pos = Some((rows.len(), row_w));
                rows.push(InputRow {
                    text: row_text,
                    start_char: row_start_char,
                    end_char: char_idx,
                });
            }
        } else {
            rows.push(InputRow {
                text: row_text,
                start_char: row_start_char,
                end_char: char_idx,
            });
        }

        char_idx += 1;
    }

    if rows.is_empty() {
        rows.push(InputRow {
            text: String::new(),
            start_char: 0,
            end_char: 0,
        });
    }
    let (cursor_row, cursor_col) = cursor_pos.unwrap_or((rows.len() - 1, 0));
    InputLayout {
        rows,
        cursor_row,
        cursor_col: cursor_col.min(w.saturating_sub(1)),
    }
}

/// Move `cursor_chars` up (`delta_row = -1`) or down (`delta_row = 1`) by one visual row
/// inside the wrapped prompt input, returning `None` when already at the top/bottom row.
pub fn move_cursor_row(
    input: &str,
    cursor_chars: usize,
    inner_w: usize,
    delta_row: isize,
) -> Option<usize> {
    let layout = layout_input(input, cursor_chars, inner_w);
    let target_idx = layout.cursor_row.checked_add_signed(delta_row)?;
    let target = layout.rows.get(target_idx)?;
    let want_col = layout.cursor_col;

    let start_byte = char_to_byte_idx(input, target.start_char);
    let end_byte = char_to_byte_idx(input, target.end_char);
    let slice = &input[start_byte..end_byte];

    let mut cur_col = 0usize;
    let mut best_char = target.start_char;
    let mut char_pos = target.start_char;
    for sym in grapheme_clusters(slice) {
        let g_chars = sym.chars().count();
        let disp = input_grapheme_display(sym, cur_col);
        let gw = str_display_width(disp.as_ref());
        if cur_col + gw > want_col {
            if want_col.saturating_sub(cur_col) >= (cur_col + gw).saturating_sub(want_col) {
                best_char = char_pos + g_chars;
            } else {
                best_char = char_pos;
            }
            return Some(best_char);
        }
        cur_col += gw;
        char_pos += g_chars;
        best_char = char_pos;
    }
    Some(best_char)
}

/// Crisp, minimal monochrome icon for each tool type (zero Unicode emoji codepoints).
pub fn tool_icon(name: &str) -> &'static str {
    match name {
        "read" => "›",
        "edit" => "~",
        "write" => "+",
        "bash" => "$",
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

fn truncate_display_ellipsis(s: &str, max_cols: usize) -> String {
    if str_display_width(s) <= max_cols {
        return s.to_string();
    }
    if max_cols == 0 {
        return String::new();
    }
    if max_cols == 1 {
        return "…".to_string();
    }
    let limit = max_cols - 1;
    let mut out = String::new();
    let mut w = 0usize;
    for g in grapheme_clusters(s) {
        let gw = grapheme_display_width(g);
        if w + gw > limit {
            break;
        }
        out.push_str(g);
        w += gw;
    }
    out.push('…');
    out
}

fn encode_clamped_row(line: &Line<'_>, width: usize) -> EncodedRow {
    let (ansi, w) = encode_styled_line_clamped(line, width);
    EncodedRow { ansi, width: w }
}

// ---------------------------------------------------------------------------
// Finalized Transcript Entry Rendering (Committed Once to Native Scrollback)
// ---------------------------------------------------------------------------

fn push_thinking(
    lines: &mut Vec<Line<'static>>,
    reasoning: &str,
    show_thinking: bool,
    spinner: Option<&str>,
) {
    if reasoning.is_empty() {
        return;
    }
    let clean = sanitize_for_tui_cow(reasoning);
    if show_thinking {
        let (hdr, style) = match spinner {
            Some(sp) => (format!("◦ Thinking {sp}"), fg_italic(Color::Yellow)),
            None => ("◦ Thinking".to_string(), fg_dim_italic(Color::DarkGray)),
        };
        lines.push(Line::from(Span::styled(hdr, style)));
        push_indented(lines, "  ", clean.as_ref(), fg_dim_italic(Color::DarkGray));
    } else {
        let n_lines = clean.lines().count().max(1);
        let unit = if n_lines == 1 { "line" } else { "lines" };
        let (label, style) = match spinner {
            Some(sp) => (
                format!("◦ Thinking {sp} ({n_lines} {unit} · Ctrl+T)"),
                fg(Color::Yellow),
            ),
            None => (
                format!("◦ Thinking ({n_lines} {unit}) · Ctrl+T"),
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
    let clean = sanitize_for_tui_cow(text);
    let hdr = match spinner {
        Some(sp) => format!("◆ Assistant {sp}"),
        None => "◆ Assistant".to_string(),
    };
    lines.push(Line::from(Span::styled(hdr, fg_bold(Color::Green))));
    let md_lines = render_markdown(clean.as_ref(), "  ");
    if md_lines.is_empty() {
        push_indented(lines, "  ", clean.as_ref(), fg(Color::Reset));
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

fn push_tool_call(lines: &mut Vec<Line<'static>>, tc: &ClientToolCall, show_tool_output: bool) {
    if tc.name == "bash"
        && let Ok(val) = serde_json::from_str::<Value>(&tc.arguments)
        && let Some(cmd) = val.get("command").and_then(|v| v.as_str())
        && !cmd.trim().is_empty()
    {
        let clean_cmd = sanitize_for_tui_cow(cmd);
        let single_line = clean_cmd
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ; ");
        let preview = if show_tool_output {
            single_line
        } else {
            truncate_display_ellipsis(&single_line, 120)
        };
        let mut spans = vec![Span::styled("$ bash ", fg_bold(Color::Magenta))];
        spans.extend(highlight_bash(&preview));
        lines.push(Line::from(spans));
        return;
    }

    if tc.name == "edit"
        && let Ok(val) = serde_json::from_str::<Value>(&tc.arguments)
        && let Some((path, old_t, new_t, total)) = extract_edit_preview(&val)
    {
        let clean_path = sanitize_single_line(&path);
        let clean_old = sanitize_for_tui_cow(&old_t);
        let clean_new = sanitize_for_tui_cow(&new_t);
        let mut hdr_spans = vec![
            Span::styled("~ edit ", fg_bold(Color::Magenta)),
            Span::styled(clean_path.clone(), fg(Color::Cyan)),
        ];
        if total > 1 {
            hdr_spans.push(Span::styled(
                format!(" (+{} more edit(s))", total - 1),
                fg(Color::DarkGray),
            ));
        }
        lines.push(Line::from(hdr_spans));
        let diff_limit = if show_tool_output { 40 } else { 6 };
        lines.extend(render_diff(
            clean_old.as_ref(),
            clean_new.as_ref(),
            Some(&clean_path),
            "  ",
            diff_limit,
        ));
        return;
    }

    let clean_name = sanitize_single_line(&tc.name);
    let clean_args = sanitize_single_line(&tc.arguments);
    let shown_args = if show_tool_output {
        clean_args
    } else {
        truncate_display_ellipsis(&clean_args, 120)
    };
    lines.push(Line::from(vec![
        Span::styled(
            format!("{} {clean_name} ", tool_icon(&tc.name)),
            fg_bold(Color::Magenta),
        ),
        Span::styled(shown_args, fg(Color::DarkGray)),
    ]));
}

fn push_user_entry(lines: &mut Vec<Line<'static>>, text: &str) {
    lines.push(Line::from(Span::styled("▸ You", fg_bold(Color::Cyan))));
    let clean = sanitize_for_tui_cow(text);
    let mut raw_lines = clean.lines();
    if let Some(first) = raw_lines.next()
        && let Some(cmd) = first.strip_prefix("Ran `").and_then(|s| s.strip_suffix('`'))
    {
        let mut cmd_spans = vec![Span::styled("  $ ", fg_bold(Color::Magenta))];
        cmd_spans.extend(highlight_bash(cmd));
        lines.push(Line::from(cmd_spans));

        let mut body: Vec<&str> = raw_lines.collect();
        if body.first().copied() == Some("```")
            && body.last().copied() == Some("```")
            && body.len() >= 2
        {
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
    push_indented(lines, "  ", clean.as_ref(), fg(Color::Reset));
}

/// Renders one finalized `SessionEntry` into sanitized styled `Line`s honoring
/// `show_thinking` (`Ctrl+T`) and `show_tool_output` (`Ctrl+O`).
pub fn render_entry_lines(
    entry: &SessionEntry,
    show_thinking: bool,
    show_tool_output: bool,
    lines: &mut Vec<Line<'static>>,
) {
    match entry {
        SessionEntry::User { text } => {
            push_user_entry(lines, text);
            lines.push(Line::default());
        }
        SessionEntry::Assistant {
            reasoning,
            text,
            tool_calls,
            stop_reason,
            ..
        } => {
            push_thinking(lines, reasoning, show_thinking, None);
            push_assistant_text(lines, text, None);
            for tc in tool_calls {
                push_tool_call(lines, tc, show_tool_output);
            }
            if stop_reason == "incomplete" || stop_reason == "aborted" {
                lines.push(Line::from(Span::styled(
                    format!("  [{stop_reason}]"),
                    fg(Color::Yellow),
                )));
            }
            lines.push(Line::default());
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
            let clean_name = sanitize_single_line(tool_name);
            let clean = sanitize_for_tui_cow(display_text);
            let all_lines: Vec<&str> = clean.lines().collect();

            if show_tool_output {
                lines.push(Line::from(vec![
                    Span::styled(format!("  {tag} result:{clean_name}"), fg_bold(color)),
                    Span::styled(
                        format!(" ({} lines · Ctrl+O)", all_lines.len()),
                        fg(Color::DarkGray),
                    ),
                ]));
                if all_lines.is_empty() {
                    lines.push(Line::from(Span::styled(
                        "    (no output)",
                        fg(Color::DarkGray),
                    )));
                } else {
                    for l in all_lines {
                        lines.push(Line::from(Span::styled(format!("    {l}"), fg(Color::Gray))));
                    }
                }
            } else {
                lines.push(Line::from(Span::styled(
                    format!("  {tag} result:{clean_name}"),
                    fg_bold(color),
                )));
                for l in all_lines.iter().take(COMPACT_TOOL_PREVIEW_LINES) {
                    lines.push(Line::from(Span::styled(format!("    {l}"), fg(Color::Gray))));
                }
                let remaining = all_lines.len().saturating_sub(COMPACT_TOOL_PREVIEW_LINES);
                if remaining > 0 {
                    lines.push(Line::from(Span::styled(
                        format!("    … (+{remaining} more lines · Ctrl+O)"),
                        fg(Color::DarkGray),
                    )));
                }
            }
            lines.push(Line::default());
        }
        SessionEntry::Compaction { summary } => {
            lines.push(Line::from(Span::styled(
                "── Context Compacted ──",
                fg_bold(Color::Yellow),
            )));
            let clean = sanitize_for_tui_cow(summary);
            let cap = if show_tool_output { usize::MAX } else { 6 };
            for l in clean.lines().take(cap) {
                lines.push(Line::from(Span::styled(
                    format!("  {l}"),
                    fg(Color::DarkGray),
                )));
            }
            lines.push(Line::default());
        }
        SessionEntry::Notice { text, level } => {
            let (prefix, color) = match level {
                NoticeLevel::Info => ("·", Color::Cyan),
                NoticeLevel::Warning => ("!", Color::Yellow),
                NoticeLevel::Error => ("x", Color::Red),
            };
            let clean = sanitize_for_tui_cow(text);
            let mut raw_lines = clean.lines();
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
                for (i, l) in clean.lines().enumerate() {
                    let p = if i == 0 {
                        format!("{prefix} ")
                    } else {
                        "  ".to_string()
                    };
                    lines.push(Line::from(Span::styled(format!("{p}{l}"), fg(color))));
                }
            }
            lines.push(Line::default());
        }
    }
}

/// Renders a slice of finalized `SessionEntry` items into sanitized ANSI-encoded lines
/// ready for commit-once emission to native terminal scrollback.
pub fn render_entries_ansi(
    entries: &[SessionEntry],
    show_thinking: bool,
    show_tool_output: bool,
) -> Vec<String> {
    let mut styled: Vec<Line<'static>> = Vec::new();
    for entry in entries {
        render_entry_lines(entry, show_thinking, show_tool_output, &mut styled);
    }
    styled.iter().map(encode_styled_line).collect()
}

// ---------------------------------------------------------------------------
// Live Bottom Viewport Components (Strictly Clamped to <= max_h x cols)
// ---------------------------------------------------------------------------

/// Renders a single-row progress bar with transparent `─` track and inverted contrast only
/// over filled label characters (zero `░▒▓` shade characters).
fn render_bar_line(width: usize, ratio: f64, label: &str, fill_color: Color) -> Line<'static> {
    if width == 0 {
        return Line::default();
    }
    let filled = (((width as f64) * ratio.clamp(0.0, 1.0)).round() as usize).min(width);
    let clean_label = sanitize_single_line(label);
    let display_label = if clean_label.is_empty() {
        String::new()
    } else if str_display_width(&clean_label) + 2 <= width {
        format!(" {clean_label} ")
    } else {
        truncate_display_ellipsis(&clean_label, width)
    };
    let label_chars: Vec<char> = display_label.chars().collect();
    let label_w = str_display_width(&display_label);
    let label_start = width.saturating_sub(label_w) / 2;
    let label_end = label_start + label_w;

    let filled_label_style = Style::default()
        .fg(Color::Black)
        .bg(fill_color)
        .add_modifier(Modifier::BOLD);

    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut push_cell = |ch: char, st: Style| {
        if let Some(last) = spans.last_mut()
            && last.style == st
        {
            last.content.to_mut().push(ch);
        } else {
            spans.push(Span::styled(ch.to_string(), st));
        }
    };

    let mut col = 0usize;
    let mut li = 0usize;
    while col < width {
        let is_filled = col < filled;
        if label_w > 0 && col >= label_start && col < label_end && li < label_chars.len() {
            let ch = label_chars[li];
            li += 1;
            let cw = crate::tui::style::char_display_width(ch).max(1);
            if col + cw > width {
                break;
            }
            push_cell(
                ch,
                if is_filled {
                    filled_label_style
                } else {
                    fg_bold(fill_color)
                },
            );
            col += cw;
        } else if is_filled {
            push_cell('█', fg(fill_color));
            col += 1;
        } else {
            push_cell('─', fg(Color::DarkGray));
            col += 1;
        }
    }
    Line::from(spans)
}

fn build_load_progress_row(st: &UiViewState<'_>, width: usize) -> EncodedRow {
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
    let line = render_bar_line(width, ratio, &label, Color::Yellow);
    encode_clamped_row(&line, width)
}

/// Compact 1-line bottom status bar: brand · model [· status/load] · think:<lvl> · ctx · tok/s · hints.
fn build_status_bar_row(st: &UiViewState<'_>, width: usize) -> EncodedRow {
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

    let tps_seg: Option<(String, Style)> = if st.streaming.active {
        if m.phase == "prefill" {
            let txt = if m.prefill_tps > 0.0 {
                format!("pf {:.0} tok/s", m.prefill_tps)
            } else {
                "prefilling…".to_string()
            };
            Some((txt, fg_bold(Color::Cyan)))
        } else if m.live_tps > 0.0 || m.decode_tps > 0.0 {
            let live = if m.live_tps > 0.0 {
                m.live_tps
            } else {
                m.decode_tps
            };
            Some((format!("{live:.1} tok/s"), fg_bold(Color::Green)))
        } else {
            Some(("prefilling…".to_string(), fg_bold(Color::Cyan)))
        }
    } else if m.decode_tps > 0.0 {
        Some((format!("{:.1} tok/s", m.decode_tps), fg(Color::Green)))
    } else {
        None
    };

    let status_seg: Option<(String, Style)> = if st.load_progress.state == "loading" {
        let p = st.load_progress;
        let lbl = if p.exact && p.total_bytes > 0 {
            format!("loading [{}] {:.0}%", p.stage, p.percent)
        } else {
            let sp = SPINNER[(st.tick as usize) % SPINNER.len()];
            format!("{sp} loading [{}]", p.stage)
        };
        Some((lbl, fg_bold(Color::Yellow)))
    } else if st.load_progress.state == "error" {
        Some(("error".to_string(), fg_bold(Color::Red)))
    } else if !st.engine_loaded {
        Some(("unloaded".to_string(), fg(Color::DarkGray)))
    } else {
        None
    };

    let think_flag = if st.show_thinking {
        "Ctrl+T think"
    } else {
        "Ctrl+T think:off"
    };
    let tool_flag = if st.show_tool_output {
        "Ctrl+O tools:all"
    } else {
        "Ctrl+O tools"
    };
    let hints_str = format!("{think_flag} · {tool_flag}");

    let ctx_long = format!(
        "ctx {}/{} ({:.0}%)",
        fmt_tokens(used),
        fmt_tokens(max_ctx),
        pct
    );
    let ctx_short = format!("ctx {:.0}%", pct);
    let think_level_str = format!("think:{}", st.thinking_level);

    let sep = || Span::styled(" · ", fg(Color::DarkGray));

    // Assemble segments progressively within `width` so we never overflow or wrap.
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut used_w = 0usize;

    let push_seg = |spans: &mut Vec<Span<'static>>, used_w: &mut usize, sp: Span<'static>| {
        let w = sp.width();
        spans.push(sp);
        *used_w += w;
    };

    // Reserve minimal space for critical right/middle metrics.
    let tps_need = tps_seg
        .as_ref()
        .map(|(s, _)| 3 + str_display_width(s))
        .unwrap_or(0);
    let ctx_short_need = 3 + str_display_width(&ctx_short);
    let ctx_long_need = 3 + str_display_width(&ctx_long);
    let status_need = status_seg
        .as_ref()
        .map(|(s, _)| 3 + str_display_width(s))
        .unwrap_or(0);
    let think_need = 3 + str_display_width(&think_level_str);
    let hints_need = 3 + str_display_width(&hints_str);

    push_seg(&mut spans, &mut used_w, Span::styled(" chardx", fg_bold(Color::Cyan)));

    // Model name (truncate cleanly when narrow)
    let core_reserve = status_need + ctx_short_need + tps_need;
    if used_w + 3 + 4 + core_reserve <= width {
        let max_model_w = width
            .saturating_sub(used_w + 3 + core_reserve)
            .min(str_display_width(st.model_id));
        let model_disp = truncate_display_ellipsis(st.model_id, max_model_w.max(6));
        if used_w + 3 + str_display_width(&model_disp) <= width {
            push_seg(&mut spans, &mut used_w, sep());
            push_seg(
                &mut spans,
                &mut used_w,
                Span::styled(model_disp, fg_bold(Color::Reset)),
            );
        }
    }

    if let Some((txt, style)) = status_seg
        && used_w + 3 + str_display_width(&txt) <= width
    {
        push_seg(&mut spans, &mut used_w, sep());
        push_seg(&mut spans, &mut used_w, Span::styled(txt, style));
    }

    if used_w + think_need + ctx_short_need + tps_need <= width {
        push_seg(&mut spans, &mut used_w, sep());
        push_seg(
            &mut spans,
            &mut used_w,
            Span::styled(think_level_str, fg(Color::DarkGray)),
        );
    }

    // Context usage (prefer full form, fall back to compact)
    if used_w + ctx_long_need + tps_need <= width {
        push_seg(&mut spans, &mut used_w, sep());
        push_seg(&mut spans, &mut used_w, Span::styled(ctx_long, fg(ctx_color)));
    } else if used_w + ctx_short_need <= width {
        push_seg(&mut spans, &mut used_w, sep());
        push_seg(&mut spans, &mut used_w, Span::styled(ctx_short, fg(ctx_color)));
    }

    if let Some((txt, style)) = tps_seg
        && used_w + 3 + str_display_width(&txt) <= width
    {
        push_seg(&mut spans, &mut used_w, sep());
        push_seg(&mut spans, &mut used_w, Span::styled(txt, style));
    }

    if used_w + hints_need <= width {
        push_seg(&mut spans, &mut used_w, sep());
        push_seg(
            &mut spans,
            &mut used_w,
            Span::styled(hints_str, fg(Color::DarkGray)),
        );
    } else if used_w + 3 + str_display_width(think_flag) <= width {
        push_seg(&mut spans, &mut used_w, sep());
        push_seg(
            &mut spans,
            &mut used_w,
            Span::styled(think_flag.to_string(), fg(Color::DarkGray)),
        );
    }

    encode_clamped_row(&Line::from(spans), width)
}

fn build_rule_row(title: &str, width: usize, border_color: Color) -> EncodedRow {
    if width == 0 {
        return EncodedRow {
            ansi: String::new(),
            width: 0,
        };
    }
    let clean_title = sanitize_single_line(title);
    if clean_title.is_empty() || width <= 4 {
        let rule = "─".repeat(width);
        return encode_clamped_row(&Line::from(Span::styled(rule, fg(border_color))), width);
    }
    let max_title_w = width.saturating_sub(4);
    let shown = truncate_display_ellipsis(&clean_title, max_title_w);
    let shown_w = str_display_width(&shown);
    let left_dashes = 1usize;
    let right_dashes = width.saturating_sub(left_dashes + shown_w + 2);
    let line = Line::from(vec![
        Span::styled("─".repeat(left_dashes), fg(border_color)),
        Span::styled(format!(" {shown} "), fg_bold(border_color)),
        Span::styled("─".repeat(right_dashes), fg(border_color)),
    ]);
    encode_clamped_row(&line, width)
}

fn build_box_top(title: &str, width: usize, color: Color) -> EncodedRow {
    if width < 4 {
        return build_rule_row(title, width, color);
    }
    let clean_title = sanitize_single_line(title);
    let inner_w = width - 2;
    let max_title_w = inner_w.saturating_sub(2);
    let shown = truncate_display_ellipsis(&clean_title, max_title_w);
    let shown_w = str_display_width(&shown);
    let right_dashes = inner_w.saturating_sub(shown_w + 2);
    let line = Line::from(vec![
        Span::styled("┌", fg(color)),
        Span::styled(format!(" {shown} "), fg_bold(color)),
        Span::styled("─".repeat(right_dashes), fg(color)),
        Span::styled("┐", fg(color)),
    ]);
    encode_clamped_row(&line, width)
}

fn build_box_bottom(hint: &str, width: usize, color: Color) -> EncodedRow {
    if width < 4 {
        return build_rule_row("", width, color);
    }
    let inner_w = width - 2;
    let clean_hint = sanitize_single_line(hint);
    if clean_hint.is_empty() || inner_w < 6 {
        let line = Line::from(Span::styled(
            format!("└{}┘", "─".repeat(inner_w)),
            fg(color),
        ));
        return encode_clamped_row(&line, width);
    }
    let max_hint_w = inner_w.saturating_sub(2);
    let shown = truncate_display_ellipsis(&clean_hint, max_hint_w);
    let shown_w = str_display_width(&shown);
    let right_dashes = inner_w.saturating_sub(shown_w + 2);
    let line = Line::from(vec![
        Span::styled("└", fg(color)),
        Span::styled(format!(" {shown} "), fg(Color::DarkGray)),
        Span::styled("─".repeat(right_dashes), fg(color)),
        Span::styled("┘", fg(color)),
    ]);
    encode_clamped_row(&line, width)
}

fn build_box_row(content: &Line<'_>, width: usize, border_color: Color) -> EncodedRow {
    if width < 4 {
        return encode_clamped_row(content, width);
    }
    let inner_w = width - 2;
    let (clamped, cw) = truncate_styled_line(content, inner_w);
    let pad = inner_w.saturating_sub(cw);
    let mut spans = Vec::with_capacity(clamped.spans.len() + 3);
    spans.push(Span::styled("│", fg(border_color)));
    spans.extend(clamped.spans);
    if pad > 0 {
        spans.push(Span::styled(" ".repeat(pad), reset_bg()));
    }
    spans.push(Span::styled("│", fg(border_color)));
    encode_clamped_row(&Line::from(spans), width)
}

fn build_streaming_rows(st: &UiViewState<'_>, width: usize, max_rows: usize) -> Vec<EncodedRow> {
    if !st.streaming.active || max_rows == 0 {
        return Vec::new();
    }
    let spinner = SPINNER[(st.tick as usize) % SPINNER.len()];
    let mut raw_lines: Vec<Line<'static>> = Vec::new();

    push_thinking(
        &mut raw_lines,
        &st.streaming.reasoning,
        st.show_thinking,
        Some(spinner),
    );
    if !st.streaming.text.is_empty() {
        push_assistant_text(&mut raw_lines, &st.streaming.text, Some(spinner));
    } else if let Some(tool) = &st.streaming.active_tool {
        let clean_tool = sanitize_single_line(tool);
        if let Some(cmd) = clean_tool.strip_prefix('!') {
            let mut spans = vec![Span::styled("$ running ", fg_bold(Color::Magenta))];
            spans.extend(highlight_bash(&truncate_display_ellipsis(cmd, 80)));
            spans.push(Span::styled(format!(" {spinner}"), fg_bold(Color::Magenta)));
            raw_lines.push(Line::from(spans));
        } else {
            raw_lines.push(Line::from(Span::styled(
                format!("{} running {clean_tool} {spinner}", tool_icon(&clean_tool)),
                fg_bold(Color::Magenta),
            )));
        }
    } else if st.streaming.reasoning.is_empty() {
        raw_lines.push(Line::from(Span::styled(
            format!("{spinner} Generating…"),
            fg(Color::Yellow),
        )));
    }

    let wrapped = wrap_styled_lines(&raw_lines, width);
    let cap = max_rows.min(MAX_STREAMING_PREVIEW_ROWS);
    if wrapped.len() <= cap {
        return wrapped
            .iter()
            .map(|l| encode_clamped_row(l, width))
            .collect();
    }

    // Clamp to tail so newly arriving tokens stay visible while honoring viewport height invariant.
    let mut out = Vec::with_capacity(cap);
    if cap >= 2 {
        let hidden = wrapped.len() - (cap - 1);
        let header_line = if !st.streaming.text.is_empty() {
            Line::from(vec![
                Span::styled(format!("◆ Assistant {spinner} "), fg_bold(Color::Green)),
                Span::styled(
                    format!("(+{hidden} earlier lines · full output commits on done)"),
                    fg(Color::DarkGray),
                ),
            ])
        } else {
            Line::from(vec![
                Span::styled(format!("◦ Thinking {spinner} "), fg_italic(Color::Yellow)),
                Span::styled(format!("(+{hidden} earlier lines)"), fg(Color::DarkGray)),
            ])
        };
        out.push(encode_clamped_row(&header_line, width));
        for line in &wrapped[wrapped.len() - (cap - 1)..] {
            out.push(encode_clamped_row(line, width));
        }
    } else {
        out.push(encode_clamped_row(wrapped.last().unwrap(), width));
    }
    out
}

fn build_modal_rows(
    modal: &ActiveModal,
    width: usize,
    max_rows: usize,
    modal_cache: &mut ApprovalModalCache,
) -> Vec<EncodedRow> {
    if max_rows == 0 {
        return Vec::new();
    }
    match modal {
        ActiveModal::LowRam {
            check,
            for_vision,
            selected,
        } => {
            modal_cache.clear();
            let avail = fmt_gib_mib(check.mem_available_mib);
            let need = fmt_gib_mib(check.threshold_mib);
            let model = fmt_gib_mib(check.required_mib);
            let headroom = fmt_gib_mib(check.headroom_mib);
            let shortfall = fmt_gib_mib(check.shortfall_mib);
            let (title, detail, choices) = if *for_vision {
                (
                    format!(
                        "Insufficient RAM to load Vision encoder ({avail}/{need} GiB · free ~{shortfall} GiB)"
                    ),
                    format!(
                        "Need {need} GiB ({model} GiB vision + {headroom} GiB headroom); {avail} GiB available."
                    ),
                    ["Retry", "Load Vision anyway", "Cancel"],
                )
            } else {
                (
                    format!(
                        "Insufficient RAM to load Qwen4 ({avail}/{need} GiB · free ~{shortfall} GiB)"
                    ),
                    format!(
                        "Need {need} GiB ({model} GiB model + {headroom} GiB headroom); {avail} GiB available."
                    ),
                    ["Retry", "Load anyway (ignore RAM check)", "Cancel"],
                )
            };

            let selected_style = Style::default()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .add_modifier(Modifier::BOLD);

            // Ultra-compact fallback for extreme tiny terminals (< 6 rows available for modal).
            if max_rows < 6 || width < 10 {
                let mut rows = Vec::with_capacity(max_rows);
                rows.push(encode_clamped_row(
                    &Line::from(Span::styled(title, fg_bold(Color::Yellow))),
                    width,
                ));
                if rows.len() < max_rows {
                    let sel = (*selected).min(2);
                    rows.push(encode_clamped_row(
                        &Line::from(Span::styled(
                            format!("▸ [{}] {}", sel + 1, choices[sel]),
                            selected_style,
                        )),
                        width,
                    ));
                }
                if rows.len() < max_rows {
                    rows.push(encode_clamped_row(
                        &Line::from(Span::styled(
                            format!("[1] {}  [2] {}  [3] {}", choices[0], choices[1], choices[2]),
                            fg(Color::DarkGray),
                        )),
                        width,
                    ));
                }
                rows.truncate(max_rows);
                return rows;
            }

            let inner_w = width.saturating_sub(2).max(1);
            let detail_wrapped =
                wrap_styled_lines(&[Line::from(Span::styled(detail, reset_bg()))], inner_w);
            // Budget: 1 top border + detail_rows + 3 choices + 1 bottom border (with hint).
            let max_detail_rows = max_rows.saturating_sub(5).clamp(1, 2);

            let mut rows = Vec::with_capacity(max_rows);
            rows.push(build_box_top(&title, width, Color::Yellow));
            for d in detail_wrapped.iter().take(max_detail_rows) {
                rows.push(build_box_row(d, width, Color::Yellow));
            }
            for (idx, label) in choices.iter().enumerate() {
                let choice_line = if idx == *selected {
                    Line::from(Span::styled(format!(" ▸ {label} "), selected_style))
                } else {
                    Line::from(Span::styled(format!("   {label}"), reset_bg()))
                };
                rows.push(build_box_row(&choice_line, width, Color::Yellow));
            }
            rows.push(build_box_bottom(
                "Up/Down or 1-3 · Enter confirm · Esc cancel",
                width,
                Color::Yellow,
            ));
            rows.truncate(max_rows);
            rows
        }
        ActiveModal::ApproveTool { prompt } => {
            let inner_w = if width >= 4 { width - 2 } else { width };
            let needs_rebuild = !matches!(
                &modal_cache.cached,
                Some(c) if c.prompt == *prompt && c.body_width == inner_w
            );
            if needs_rebuild {
                let clean_prompt = ApprovalPrompt {
                    tool_name: sanitize_single_line(&prompt.tool_name),
                    title: sanitize_single_line(&prompt.title),
                    message: sanitize_for_tui(&prompt.message),
                };
                let body = render_approval_message(&clean_prompt);
                let wrapped = if inner_w > 0 {
                    wrap_styled_lines(&body.lines, inner_w)
                } else {
                    Vec::new()
                };
                modal_cache.cached = Some(CachedApprovalModal {
                    prompt: prompt.clone(),
                    clean_title: clean_prompt.title,
                    body_width: inner_w,
                    wrapped,
                });
            }
            let entry = modal_cache.cached.as_ref().unwrap();

            let action_line = Line::from(vec![
                Span::styled(
                    " [y / Enter] Approve ",
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled("  ", reset_bg()),
                Span::styled(
                    " [n / Esc] Deny ",
                    Style::default()
                        .fg(Color::White)
                        .bg(Color::Red)
                        .add_modifier(Modifier::BOLD),
                ),
            ]);

            if max_rows < 4 || width < 10 {
                let mut rows = Vec::with_capacity(max_rows);
                rows.push(encode_clamped_row(
                    &Line::from(Span::styled(entry.clean_title.clone(), fg_bold(Color::Magenta))),
                    width,
                ));
                if rows.len() + 1 < max_rows
                    && let Some(first) = entry.wrapped.first()
                {
                    rows.push(encode_clamped_row(first, width));
                }
                if rows.len() < max_rows {
                    rows.push(encode_clamped_row(&action_line, width));
                }
                rows.truncate(max_rows);
                return rows;
            }

            // Bordered inline approval box: top + body (clamped) + action + bottom
            let max_body_h = max_rows.saturating_sub(3).min(20);
            let body_h = entry.wrapped.len().min(max_body_h);
            let mut rows = Vec::with_capacity(body_h + 3);
            rows.push(build_box_top(&entry.clean_title, width, Color::Magenta));

            if entry.wrapped.len() > body_h && body_h >= 2 {
                let keep = body_h - 1;
                let more = entry.wrapped.len() - keep;
                for line in entry.wrapped.iter().take(keep) {
                    rows.push(build_box_row(line, width, Color::Magenta));
                }
                let more_line = Line::from(Span::styled(
                    format!("  … (+{more} more lines)"),
                    fg(Color::DarkGray),
                ));
                rows.push(build_box_row(&more_line, width, Color::Magenta));
            } else {
                for line in entry.wrapped.iter().take(body_h) {
                    rows.push(build_box_row(line, width, Color::Magenta));
                }
            }

            rows.push(build_box_row(&action_line, width, Color::Magenta));
            rows.push(build_box_bottom("", width, Color::Magenta));
            rows.truncate(max_rows);
            rows
        }
    }
}

/// Constructs the height-clamped live bottom viewport frame (`rows.len() <= max_h`) and
/// returns `(ViewportFrame, UiRenderOutcome)`.
pub fn build_live_viewport(
    st: &UiViewState<'_>,
    cols: u16,
    rows: u16,
    modal_cache: &mut ApprovalModalCache,
) -> (ViewportFrame, UiRenderOutcome) {
    let width = (cols as usize).max(1);
    let max_h = max_viewport_height(rows);

    let status_row = build_status_bar_row(st, width);
    let rem = max_h.saturating_sub(1);

    let prefix_w = if width >= 6 { 2 } else { 0 };
    let input_inner_w = width.saturating_sub(prefix_w).max(1);
    let input_layout = layout_input(st.input, st.cursor_chars, input_inner_w);

    // If a modal is active, it occupies the area above the status bar and hides the input cursor.
    if let Some(modal) = st.modal {
        let mut out_rows = build_modal_rows(modal, width, rem, modal_cache);
        out_rows.push(status_row);
        if out_rows.len() > max_h {
            out_rows.truncate(max_h);
        }
        let vh = out_rows.len();
        let outcome = UiRenderOutcome {
            viewport_height: vh,
            input_visual_rows: input_layout.rows.len(),
            input_inner_w,
            input_scroll_row: st.input_scroll_row,
            input_cursor_row: input_layout.cursor_row,
            input_cursor_col: input_layout.cursor_col,
        };
        return (
            ViewportFrame {
                rows: out_rows,
                cursor: ViewportCursor {
                    row: vh.saturating_sub(1),
                    col: 0,
                    visible: false,
                },
            },
            outcome,
        );
    }
    modal_cache.clear();

    // Extreme tiny terminal (max_h == 1 -> rem == 0): only the 1-line status bar fits.
    if rem == 0 {
        let outcome = UiRenderOutcome {
            viewport_height: 1,
            input_visual_rows: input_layout.rows.len(),
            input_inner_w,
            input_scroll_row: 0,
            input_cursor_row: input_layout.cursor_row,
            input_cursor_col: input_layout.cursor_col,
        };
        return (
            ViewportFrame {
                rows: vec![status_row],
                cursor: ViewportCursor {
                    row: 0,
                    col: 0,
                    visible: false,
                },
            },
            outcome,
        );
    }

    let is_loading = st.load_progress.state == "loading";
    let has_activity = st.streaming.active || is_loading;
    let border_rows = if rem >= 3 { 2 } else { 0 };
    let reserve_activity = if has_activity {
        let want = usize::from(is_loading) + if st.streaming.active { 2 } else { 0 };
        want.min(rem.saturating_sub(border_rows + 1))
    } else {
        0
    };

    let max_input_inner = rem
        .saturating_sub(border_rows + reserve_activity)
        .clamp(1, MAX_INPUT_EXPAND_ROWS);
    let visible_input_h = if st.input.is_empty() {
        1
    } else {
        input_layout.rows.len().clamp(1, max_input_inner)
    };
    let input_total_h = visible_input_h + border_rows;
    let avail_above_input = rem.saturating_sub(input_total_h);

    let mut out_rows: Vec<EncodedRow> = Vec::with_capacity(max_h);

    // 1. Optional weight-loading progress bar + active streaming preview
    let load_bar_rows = usize::from(is_loading && avail_above_input >= 1);
    let stream_budget = avail_above_input.saturating_sub(load_bar_rows);
    if st.streaming.active && stream_budget > 0 {
        out_rows.extend(build_streaming_rows(st, width, stream_budget));
    }
    if load_bar_rows > 0 {
        out_rows.push(build_load_progress_row(st, width));
    }

    // 2. Auto-expanding wrapped UTF-8 input composer box
    let max_in_scroll = input_layout.rows.len().saturating_sub(visible_input_h);
    let mut in_scroll = st.input_scroll_row.min(max_in_scroll);
    if input_layout.cursor_row < in_scroll {
        in_scroll = input_layout.cursor_row;
    } else if input_layout.cursor_row >= in_scroll + visible_input_h {
        in_scroll = input_layout.cursor_row + 1 - visible_input_h;
    }

    let border_color = if st.streaming.active {
        Color::Yellow
    } else {
        Color::Cyan
    };

    if border_rows == 2 {
        let base_title = if st.streaming.active {
            "Prompt (generating)"
        } else {
            "Prompt"
        };
        let title = if !st.input.is_empty() && input_layout.rows.len() > visible_input_h {
            format!(
                "{base_title} [{}/{}]",
                input_layout.cursor_row + 1,
                input_layout.rows.len()
            )
        } else {
            base_title.to_string()
        };
        out_rows.push(build_rule_row(&title, width, border_color));
    }

    let input_text_start_row = out_rows.len();
    if st.input.is_empty() {
        let mut spans = Vec::new();
        if prefix_w == 2 {
            spans.push(Span::styled("› ", fg_bold(border_color)));
        }
        let placeholder = if st.entries.is_empty() && !st.streaming.active {
            "Ask chardx to inspect files, run commands, or edit code… (/help)"
        } else {
            "Ask chardx to inspect files, run commands, or edit code…"
        };
        spans.push(Span::styled(placeholder, fg(Color::DarkGray)));
        out_rows.push(encode_clamped_row(&Line::from(spans), width));
    } else {
        let end_row = (in_scroll + visible_input_h).min(input_layout.rows.len());
        for (idx, row) in input_layout.rows[in_scroll..end_row].iter().enumerate() {
            let mut spans = Vec::new();
            if prefix_w == 2 {
                if in_scroll == 0 && idx == 0 {
                    spans.push(Span::styled("› ", fg_bold(border_color)));
                } else {
                    spans.push(Span::styled("  ", reset_bg()));
                }
            }
            spans.push(Span::styled(row.text.as_str(), fg(Color::Reset)));
            out_rows.push(encode_clamped_row(&Line::from(spans), width));
        }
    }

    if border_rows == 2 {
        out_rows.push(build_rule_row("", width, Color::DarkGray));
    }

    // 3. Compact 1-line bottom status bar
    out_rows.push(status_row);

    // Defensive final clamp ensuring H <= max_h unconditionally.
    let mut adjusted_input_start = input_text_start_row;
    if out_rows.len() > max_h {
        let excess = out_rows.len() - max_h;
        out_rows.drain(0..excess);
        adjusted_input_start = adjusted_input_start.saturating_sub(excess);
    }

    let rel_cursor_row = input_layout.cursor_row.saturating_sub(in_scroll);
    let cursor_row = (adjusted_input_start + rel_cursor_row).min(out_rows.len().saturating_sub(1));
    let cursor_col = (prefix_w + input_layout.cursor_col).min(width.saturating_sub(1));

    let outcome = UiRenderOutcome {
        viewport_height: out_rows.len(),
        input_visual_rows: input_layout.rows.len(),
        input_inner_w,
        input_scroll_row: in_scroll,
        input_cursor_row: input_layout.cursor_row,
        input_cursor_col: input_layout.cursor_col,
    };

    (
        ViewportFrame {
            rows: out_rows,
            cursor: ViewportCursor {
                row: cursor_row,
                col: cursor_col,
                visible: true,
            },
        },
        outcome,
    )
}

/// Top-level inline render entry point driving `InlineRenderer` against any `RenderSink`.
pub fn render_inline_frame<S: RenderSink>(
    renderer: &mut InlineRenderer,
    sink: &mut S,
    st: &UiViewState<'_>,
    session_id: &str,
    force_full_rebuild: bool,
    modal_cache: &mut ApprovalModalCache,
) -> io::Result<UiRenderOutcome> {
    let mut outcome = UiRenderOutcome::default();
    renderer.render_frame(
        sink,
        session_id,
        st.entries.len(),
        st.show_thinking,
        st.show_tool_output,
        force_full_rebuild,
        |start, end| render_entries_ansi(&st.entries[start..end], st.show_thinking, st.show_tool_output),
        |cols, rows, _max_h| {
            let (frame, out) = build_live_viewport(st, cols, rows, modal_cache);
            outcome = out;
            frame
        },
    )?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::gate::describe_tool_call;
    use crate::tui::term::vterm::VirtualTerminal;
    use crate::tui::term::{
        BufferSink, CLEAR_ALL_SCROLLBACK_HOME, SYNC_END, SYNC_START, max_viewport_height,
    };
    use serde_json::json;

    fn default_metrics() -> ClientMetrics {
        ClientMetrics {
            max_ctx: 32768,
            ..ClientMetrics::default()
        }
    }

    fn base_state<'a>(
        prog: &'a LoadProgressSnapshot,
        metrics: &'a ClientMetrics,
        entries: &'a [SessionEntry],
        streaming: &'a StreamingView,
    ) -> UiViewState<'a> {
        UiViewState {
            model_id: "qwen4-35b-a3b-compact",
            thinking_level: "medium",
            engine_loaded: true,
            load_progress: prog,
            metrics,
            max_ctx: 32768,
            entries,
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
    fn tiny_terminal_40x8_strictly_clamps_huge_stream_diff_and_multiline_input() {
        let prog = LoadProgressSnapshot::default();
        let metrics = default_metrics();
        let mut modal_cache = ApprovalModalCache::default();
        let max_h = max_viewport_height(8);
        assert_eq!(max_h, 7);

        // 1. Huge streaming text + huge thinking + huge multi-line input on 40x8
        let huge_stream = StreamingView {
            active: true,
            reasoning: (0..80)
                .map(|i| format!("thinking line {i}: deep analysis of architecture"))
                .collect::<Vec<_>>()
                .join("\n"),
            text: (0..80)
                .map(|i| format!("assistant stream line {i}: lots of output here"))
                .collect::<Vec<_>>()
                .join("\n"),
            active_tool: None,
        };
        let huge_input: String = (0..30)
            .map(|i| format!("input line {i} with wrapping words"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut st = base_state(&prog, &metrics, &[], &huge_stream);
        st.input = &huge_input;
        st.cursor_chars = huge_input.chars().count();

        let (frame, out) = build_live_viewport(&st, 40, 8, &mut modal_cache);
        assert!(frame.rows.len() <= max_h, "height {} > {max_h}", frame.rows.len());
        assert_eq!(out.viewport_height, frame.rows.len());
        for (i, r) in frame.rows.iter().enumerate() {
            assert!(r.width <= 40, "row {i} width {} > 40", r.width);
        }

        // Verify via VirtualTerminal: zero cursor-up overflows even across multiple frames
        let mut sink = BufferSink::new(40, 8);
        let mut renderer = InlineRenderer::new();
        let mut vt = VirtualTerminal::new(40, 8);
        for tick in 0..4u64 {
            st.tick = tick;
            render_inline_frame(&mut renderer, &mut sink, &st, "s1", false, &mut modal_cache)
                .unwrap();
            vt.feed(&sink.take_output());
            assert_eq!(vt.cursor_up_overflows, 0);
            assert_eq!(vt.sync_depth, 0);
        }

        // 2. Huge diff approval modal on 40x8
        let big_old: String = (0..100).map(|i| format!("let old_{i} = {i};\n")).collect();
        let big_new: String = (0..100).map(|i| format!("let new_{i} = {};\n", i + 1)).collect();
        let approve_modal = ActiveModal::ApproveTool {
            prompt: describe_tool_call(
                "edit",
                &json!({
                    "path": "src/main.rs",
                    "edits": [{ "oldText": big_old, "newText": big_new }]
                }),
            ),
        };
        let idle = StreamingView::default();
        let mut st_mod = base_state(&prog, &metrics, &[], &idle);
        st_mod.modal = Some(&approve_modal);
        let (mod_frame, _) = build_live_viewport(&st_mod, 40, 8, &mut modal_cache);
        assert!(mod_frame.rows.len() <= max_h);
        assert!(!mod_frame.cursor.visible);
        for r in &mod_frame.rows {
            assert!(r.width <= 40);
        }

        // 3. LowRam modal (both model and Vision variants) on 40x8
        let check = MemoryCheck {
            mem_total_mib: 27699,
            mem_available_mib: 900,
            swap_free_mib: 0,
            required_mib: 892,
            headroom_mib: 512,
            threshold_mib: 1404,
            shortfall_mib: 504,
            ok: false,
        };
        for for_vision in [false, true] {
            let low_ram = ActiveModal::LowRam {
                check: check.clone(),
                for_vision,
                selected: 1,
            };
            let mut st_ram = base_state(&prog, &metrics, &[], &idle);
            st_ram.modal = Some(&low_ram);
            let (ram_frame, _) = build_live_viewport(&st_ram, 40, 8, &mut modal_cache);
            assert!(ram_frame.rows.len() <= max_h);
            assert!(!ram_frame.cursor.visible);
            for r in &ram_frame.rows {
                assert!(r.width <= 40);
            }
            let joined: String = ram_frame.rows.iter().map(|r| r.ansi.as_str()).collect();
            assert!(joined.contains("Retry"));
            if for_vision {
                assert!(joined.contains("Load Vision anyway"));
            } else {
                assert!(joined.contains("Load anyway"));
            }
            assert!(joined.contains("Cancel"));
        }
    }

    #[test]
    fn ctrl_t_and_ctrl_o_emit_synchronized_clear_and_rerender_scrollback() {
        let prog = LoadProgressSnapshot::default();
        let metrics = default_metrics();
        let idle = StreamingView::default();
        let mut modal_cache = ApprovalModalCache::default();
        let mut sink = BufferSink::new(100, 24);
        let mut renderer = InlineRenderer::new();
        let mut vt = VirtualTerminal::new(100, 24);

        let tool_lines: String = (1..=12)
            .map(|i| format!("TOOL_OUT_LINE_{i:02}"))
            .collect::<Vec<_>>()
            .join("\n");
        let entries = vec![
            SessionEntry::User {
                text: "inspect".into(),
            },
            SessionEntry::Assistant {
                response_id: Some("resp_1".into()),
                reasoning: "DEEP_THOUGHT_LINE_1\nDEEP_THOUGHT_LINE_2\nDEEP_THOUGHT_LINE_3".into(),
                text: "FINAL_ASSISTANT_REPLY".into(),
                tool_calls: vec![],
                stop_reason: "completed".into(),
            },
            SessionEntry::ToolResult {
                call_id: "c1".into(),
                tool_name: "read".into(),
                output_value: Value::String(tool_lines.clone()),
                display_text: tool_lines,
                is_error: false,
            },
        ];

        // Initial render: show_thinking=true, show_tool_output=false
        let mut st = base_state(&prog, &metrics, &entries, &idle);
        render_inline_frame(&mut renderer, &mut sink, &st, "sess-1", false, &mut modal_cache)
            .unwrap();
        let initial = sink.take_output();
        assert!(!initial.contains(CLEAR_ALL_SCROLLBACK_HOME));
        vt.feed(&initial);
        let hist1 = vt.full_history().join("\n");
        assert!(hist1.contains("DEEP_THOUGHT_LINE_1"));
        assert!(hist1.contains("TOOL_OUT_LINE_01"));
        assert!(!hist1.contains("TOOL_OUT_LINE_12"));
        assert!(hist1.contains("more lines · Ctrl+O"));

        // Toggle Ctrl+T (collapse thinking)
        st.show_thinking = false;
        render_inline_frame(&mut renderer, &mut sink, &st, "sess-1", false, &mut modal_cache)
            .unwrap();
        let toggle_t = sink.take_output();
        assert!(toggle_t.starts_with(SYNC_START) && toggle_t.ends_with(SYNC_END));
        assert!(toggle_t.contains(CLEAR_ALL_SCROLLBACK_HOME));
        vt.feed(&toggle_t);
        assert_eq!(vt.clear_scrollback_count, 1);
        let hist2 = vt.full_history().join("\n");
        assert!(!hist2.contains("DEEP_THOUGHT_LINE_1"));
        assert!(hist2.contains("Thinking (3 lines) · Ctrl+T"));
        assert!(hist2.contains("FINAL_ASSISTANT_REPLY"));

        // Toggle Ctrl+O (expand tool outputs)
        st.show_tool_output = true;
        render_inline_frame(&mut renderer, &mut sink, &st, "sess-1", false, &mut modal_cache)
            .unwrap();
        let toggle_o = sink.take_output();
        assert!(toggle_o.starts_with(SYNC_START) && toggle_o.ends_with(SYNC_END));
        assert!(toggle_o.contains(CLEAR_ALL_SCROLLBACK_HOME));
        vt.feed(&toggle_o);
        assert_eq!(vt.clear_scrollback_count, 2);
        let hist3 = vt.full_history().join("\n");
        assert!(hist3.contains("TOOL_OUT_LINE_01"));
        assert!(hist3.contains("TOOL_OUT_LINE_12"));
        assert!(!hist3.contains("more lines · Ctrl+O"));
    }

    #[test]
    fn resize_120x30_to_50x12_clamps_cleanly_with_zero_panics() {
        let prog = LoadProgressSnapshot::default();
        let metrics = default_metrics();
        let streaming = StreamingView {
            active: true,
            reasoning: "a very long reasoning sentence that wraps nicely on resize".into(),
            text: "Streaming markdown:\n\n```rust\nfn demo() { println!(\"hello\"); }\n```".into(),
            active_tool: None,
        };
        let mut modal_cache = ApprovalModalCache::default();
        let mut sink = BufferSink::new(120, 30);
        let mut renderer = InlineRenderer::new();
        let mut vt = VirtualTerminal::new(120, 30);

        let mut st = base_state(&prog, &metrics, &[], &streaming);
        st.input = "Draft multi-word prompt with wide chars 你好世界 that wraps cleanly";
        st.cursor_chars = st.input.chars().count();

        let out1 =
            render_inline_frame(&mut renderer, &mut sink, &st, "s1", false, &mut modal_cache)
                .unwrap();
        assert!(out1.viewport_height <= max_viewport_height(30));
        vt.feed(&sink.take_output());
        assert_eq!(vt.cursor_up_overflows, 0);

        // Resize to 50x12
        sink.set_size(50, 12);
        vt.resize(50, 12);
        let out2 =
            render_inline_frame(&mut renderer, &mut sink, &st, "s1", false, &mut modal_cache)
                .unwrap();
        assert!(out2.viewport_height <= max_viewport_height(12));
        let resized_bytes = sink.take_output();
        assert!(resized_bytes.starts_with(SYNC_START) && resized_bytes.ends_with(SYNC_END));
        vt.feed(&resized_bytes);
        assert_eq!(vt.sync_depth, 0);
        assert!(vt.cursor_x < 50 && vt.cursor_y < 12);
    }

    #[test]
    fn sanitize_blocks_csi_osc_and_cr_injection_in_finalized_and_live_output() {
        let prog = LoadProgressSnapshot::default();
        let metrics = default_metrics();
        let idle = StreamingView::default();
        let mut modal_cache = ApprovalModalCache::default();
        let mut sink = BufferSink::new(90, 24);
        let mut renderer = InlineRenderer::new();
        let mut vt = VirtualTerminal::new(90, 24);

        let entries = vec![
            SessionEntry::ToolResult {
                call_id: "call_bash".into(),
                tool_name: "bash".into(),
                output_value: Value::String("raw".into()),
                display_text: concat!(
                    "\x1b[31mERROR_TAG\x1b[0m\tCOL_TWO\n",
                    "10%\r50%\r100% DONE\n",
                    "\x1b[2A\x1b[2KCLEAN_AFTER_CSI\n",
                    "\x1b]8;;https://example.com\x07LINK_LABEL\x1b]8;;\x07\x07\x08\x7f\u{0085}",
                )
                .into(),
                is_error: false,
            },
            SessionEntry::Assistant {
                response_id: Some("resp_after_bash".into()),
                reasoning: "LATER_THINKING_LINE_1\nLATER_THINKING_LINE_2".into(),
                text: "FINAL_CLEAN_REPLY".into(),
                tool_calls: vec![],
                stop_reason: "completed".into(),
            },
        ];

        let st = base_state(&prog, &metrics, &entries, &idle);
        render_inline_frame(&mut renderer, &mut sink, &st, "s1", false, &mut modal_cache).unwrap();
        let raw_out = sink.take_output();
        // Raw OSC link URL and hostile CSI sequences must never appear in the emitted byte stream
        for forbidden in [
            "https://example.com",
            "\x1b]8;;",
            "\x1b[2A\x1b[2KCLEAN_AFTER_CSI",
            "10%",
            "50%",
        ] {
            assert!(
                !raw_out.contains(forbidden),
                "raw output leaked hostile sequence {forbidden:?}"
            );
        }

        vt.feed(&raw_out);
        assert!(!vt.has_non_default_bg);
        let flat = vt.full_history().join("\n");
        let mut prev_pos = 0usize;
        for needle in [
            "ERROR_TAG",
            "COL_TWO",
            "100% DONE",
            "CLEAN_AFTER_CSI",
            "LINK_LABEL",
            "LATER_THINKING_LINE_1",
            "LATER_THINKING_LINE_2",
            "FINAL_CLEAN_REPLY",
        ] {
            let pos = flat
                .find(needle)
                .unwrap_or_else(|| panic!("missing {needle:?}:\n{flat}"));
            assert!(pos >= prev_pos, "{needle:?} out of order");
            prev_pos = pos;
        }
    }

    #[test]
    fn input_box_auto_expands_wraps_scrolls_and_tracks_utf8_cursor() {
        let prog = LoadProgressSnapshot::default();
        let metrics = default_metrics();
        let idle = StreamingView::default();
        let mut modal_cache = ApprovalModalCache::default();

        // Empty input -> 1 visual row, cursor right after "› " (col 2)
        let mut st = base_state(&prog, &metrics, &[], &idle);
        let (f0, out0) = build_live_viewport(&st, 80, 24, &mut modal_cache);
        assert_eq!(out0.input_visual_rows, 1);
        assert_eq!(f0.cursor.col, 2);
        assert!(f0.cursor.visible);

        // 200-char single-line prompt -> expands vertically & keeps cursor on last row
        let p200 = format!("{}TAIL_VISIBLE_END", "a".repeat(184));
        st.input = &p200;
        st.cursor_chars = p200.chars().count();
        let (f200, out200) = build_live_viewport(&st, 80, 24, &mut modal_cache);
        assert_eq!(out200.input_visual_rows, 3);
        assert!(f200.rows.iter().any(|r| r.ansi.contains("TAIL_VISIBLE_END")));
        assert!(f200.cursor.col >= 2 && f200.cursor.col < 80);

        // Huge 1200-char prompt -> caps height & scrolls internally to cursor / Home
        let huge = format!("START_SENTINEL_{}_END_SENTINEL", "b".repeat(1170));
        st.input = &huge;
        st.cursor_chars = huge.chars().count();
        let (ft, out_t) = build_live_viewport(&st, 80, 24, &mut modal_cache);
        assert!(out_t.input_scroll_row > 0);
        assert!(ft.rows.len() <= max_viewport_height(24));
        assert!(ft.rows.iter().any(|r| r.ansi.contains("END_SENTINEL")));

        st.cursor_chars = 0;
        st.input_scroll_row = out_t.input_scroll_row;
        let (fh, out_h) = build_live_viewport(&st, 80, 24, &mut modal_cache);
        assert_eq!(out_h.input_scroll_row, 0);
        assert!(fh.rows.iter().any(|r| r.ansi.contains("START_SENTINEL_")));
        assert_eq!(fh.cursor.col, 2);

        // UTF-8 wide CJK chars + exact-width wrap + visual-row Up navigation
        let cjk = "你好世界hi";
        let lay = layout_input(cjk, cjk.chars().count(), 5);
        assert_eq!(
            lay.rows.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            vec!["你好", "世界h", "i"]
        );
        assert_eq!((lay.cursor_row, lay.cursor_col), (2, 1));
        let up = move_cursor_row(cjk, cjk.chars().count(), 5, -1).unwrap();
        assert_eq!(layout_input(cjk, up, 5).cursor_row, 1);

        let lay_exact = layout_input("你好", 2, 4);
        assert_eq!(
            (lay_exact.rows.len(), lay_exact.cursor_row, lay_exact.cursor_col),
            (2, 1, 0)
        );
    }
}
