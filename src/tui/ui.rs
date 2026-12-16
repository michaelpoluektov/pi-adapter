use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Clear, List, ListItem, Paragraph, Scrollbar, ScrollbarOrientation,
    ScrollbarState, Wrap,
};
use serde_json::Value;

use crate::client::{ClientMetrics, ClientToolCall};
use crate::manager::{LoadProgressSnapshot, MemoryCheck};
use crate::tools::gate::ApprovalPrompt;
use crate::tui::render::{highlight_bash, render_approval_message, render_diff, render_markdown};
use crate::tui::session::{NoticeLevel, SessionEntry};
use crate::util::{needs_tui_sanitize, sanitize_for_tui, sanitize_for_tui_cow};

const SPINNER: [&str; 8] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"];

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

/// Bottom-anchored scroll state for the transcript pane.
///
/// When `pinned_to_bottom` is true, the viewport always tracks the exact last rendered
/// wrapped visual row across token streaming, completions, and terminal resizes.
/// When scrolled up (`pinned_to_bottom == false`), `offset_from_bottom` is clamped to
/// `last_max_scroll()` immediately so scrolling past the top never accumulates dead debt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptScrollState {
    pub pinned_to_bottom: bool,
    pub offset_from_bottom: usize,
    pub last_total_rows: usize,
    pub last_viewport_h: usize,
    pub last_inner_w: usize,
}

impl Default for TranscriptScrollState {
    fn default() -> Self {
        Self {
            pinned_to_bottom: true,
            offset_from_bottom: 0,
            last_total_rows: 0,
            last_viewport_h: 0,
            last_inner_w: 0,
        }
    }
}

impl TranscriptScrollState {
    pub fn pin_to_bottom(&mut self) {
        self.pinned_to_bottom = true;
        self.offset_from_bottom = 0;
    }

    pub fn last_max_scroll(&self) -> usize {
        self.last_total_rows.saturating_sub(self.last_viewport_h)
    }

    pub fn scroll_up(&mut self, lines: usize) {
        if lines == 0 {
            return;
        }
        if self.last_viewport_h == 0 && self.last_total_rows == 0 {
            // Before first render, record requested offset; first render will clamp.
            self.offset_from_bottom = self.offset_from_bottom.saturating_add(lines);
            self.pinned_to_bottom = false;
            return;
        }
        let max_scroll = self.last_max_scroll();
        if max_scroll == 0 {
            self.pin_to_bottom();
            return;
        }
        let base = if self.pinned_to_bottom {
            0
        } else {
            self.offset_from_bottom.min(max_scroll)
        };
        let next = base.saturating_add(lines).min(max_scroll);
        self.offset_from_bottom = next;
        self.pinned_to_bottom = next == 0;
    }

    pub fn scroll_down(&mut self, lines: usize) {
        if lines == 0 || self.pinned_to_bottom {
            return;
        }
        let base = if self.last_viewport_h > 0 {
            self.offset_from_bottom.min(self.last_max_scroll())
        } else {
            self.offset_from_bottom
        };
        let next = base.saturating_sub(lines);
        self.offset_from_bottom = next;
        if next == 0 {
            self.pinned_to_bottom = true;
        }
    }

    pub fn page_step(&self) -> usize {
        if self.last_viewport_h > 2 {
            self.last_viewport_h - 2
        } else if self.last_viewport_h > 0 {
            self.last_viewport_h
        } else {
            10
        }
    }

    pub fn page_up(&mut self) {
        self.scroll_up(self.page_step());
    }

    pub fn page_down(&mut self) {
        self.scroll_down(self.page_step());
    }

    /// Resolve `(top_row, effective_offset_from_bottom, effective_pinned)` for the current frame.
    pub fn resolve(&self, total_rows: usize, viewport_h: usize, inner_w: usize) -> (usize, usize, bool) {
        let max_scroll = total_rows.saturating_sub(viewport_h);
        if self.pinned_to_bottom || max_scroll == 0 {
            return (max_scroll, 0, true);
        }
        let mut offset = self.offset_from_bottom;
        // Preserve reading anchor when new rows stream below at the same terminal width.
        if self.last_inner_w == inner_w
            && self.last_total_rows > 0
            && total_rows > self.last_total_rows
        {
            offset = offset.saturating_add(total_rows - self.last_total_rows);
        }
        offset = offset.min(max_scroll);
        let pinned = offset == 0;
        let top_row = max_scroll.saturating_sub(offset);
        (top_row, offset, pinned)
    }

    pub fn sync_from_render(&mut self, out: &UiRenderOutcome) {
        self.last_total_rows = out.transcript_total_rows;
        self.last_viewport_h = out.transcript_viewport_h;
        self.last_inner_w = out.transcript_inner_w;
        self.offset_from_bottom = out.transcript_offset_from_bottom;
        self.pinned_to_bottom = out.transcript_pinned;
    }
}

/// Layout and scroll metrics computed during [`render_ui`] so [`TuiRuntime`] stays exact.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UiRenderOutcome {
    pub transcript_total_rows: usize,
    pub transcript_viewport_h: usize,
    pub transcript_inner_w: usize,
    pub transcript_offset_from_bottom: usize,
    pub transcript_pinned: bool,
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
    pub scroll: TranscriptScrollState,
    pub input: &'a str,
    pub cursor_chars: usize,
    pub input_scroll_row: usize,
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

fn push_styled_piece(spans: &mut Vec<Span<'static>>, text: &str, style: Style) {
    if text.is_empty() {
        return;
    }
    let normalized = if style.bg.is_none() {
        style.bg(Color::Reset)
    } else {
        style
    };
    if let Some(last) = spans.last_mut()
        && last.style == normalized
    {
        last.content.to_mut().push_str(text);
        return;
    }
    spans.push(Span::styled(text.to_string(), normalized));
}

fn sanitize_line_spans(line: &Line<'static>) -> Line<'static> {
    let needs = line
        .spans
        .iter()
        .any(|s| needs_tui_sanitize(&s.content) || s.content.contains('\n'));
    if !needs {
        let mut out = line.clone();
        for sp in &mut out.spans {
            if sp.style.bg.is_none() {
                sp.style = sp.style.bg(Color::Reset);
            }
        }
        return out;
    }
    let mut spans = Vec::with_capacity(line.spans.len());
    for sp in &line.spans {
        let clean = sanitize_single_line(&sp.content);
        if !clean.is_empty() {
            push_styled_piece(&mut spans, &clean, sp.style);
        }
    }
    Line::from(spans).style(line.style)
}

#[inline]
fn is_wrap_whitespace(sym: &str) -> bool {
    sym == "\u{200b}" || (sym != "\u{00a0}" && sym.chars().all(char::is_whitespace))
}

/// Single-source-of-truth width-aware wrapper for styled `ratatui` lines.
///
/// Guarantees:
/// - Every returned visual `Line` has display width `<= max_width.max(1)`.
/// - Every returned span is sanitized (zero ANSI escapes, tabs, CR, or control chars)
///   and has explicit `bg` (defaulting to `Color::Reset`).
/// - Word-wraps on whitespace boundaries when words fit, and hard-breaks oversized
///   tokens (URLs/paths/long identifiers) cleanly on Unicode grapheme boundaries.
/// - Every logical input `Line` emits at least 1 visual `Line`.
pub fn wrap_styled_lines(lines: &[Line<'static>], max_width: usize) -> Vec<Line<'static>> {
    let width = max_width.max(1);
    let mut out: Vec<Line<'static>> = Vec::with_capacity(lines.len());

    for raw_line in lines {
        let clean = sanitize_line_spans(raw_line);
        if clean.spans.is_empty() {
            out.push(Line::default());
            continue;
        }
        if clean.width() <= width {
            out.push(clean);
            continue;
        }

        // Tokenize graphemes into alternating Space / Word runs while preserving exact styles.
        struct Run<'a> {
            is_ws: bool,
            items: Vec<(&'a str, Style, usize)>,
            width: usize,
        }

        let mut runs: Vec<Run<'_>> = Vec::new();
        for g in clean.styled_graphemes(Style::default()) {
            let gw = Span::raw(g.symbol).width();
            let ws = is_wrap_whitespace(g.symbol);
            if gw == 0 && !ws {
                continue;
            }
            if gw > width {
                continue;
            }
            if let Some(last) = runs.last_mut()
                && last.is_ws == ws
            {
                last.items.push((g.symbol, g.style, gw));
                last.width += gw;
            } else {
                runs.push(Run {
                    is_ws: ws,
                    items: vec![(g.symbol, g.style, gw)],
                    width: gw,
                });
            }
        }

        if runs.is_empty() {
            out.push(Line::default());
            continue;
        }

        let start_out_len = out.len();
        let mut cur_spans: Vec<Span<'static>> = Vec::new();
        let mut cur_w = 0usize;
        let mut cur_has_word = false;
        let mut pending_ws: Option<Vec<(&str, Style, usize)>> = None;
        let mut pending_ws_w = 0usize;

        for (run_idx, run) in runs.into_iter().enumerate() {
            if run.is_ws {
                if cur_w == 0 {
                    // Preserve leading indentation at the very start of a logical line;
                    // drop whitespace at soft-wrap continuation boundaries.
                    if run_idx == 0 {
                        for (sym, st, gw) in run.items {
                            if gw == 0 {
                                continue;
                            }
                            if cur_w + gw > width && cur_w > 0 {
                                out.push(Line::from(std::mem::take(&mut cur_spans)));
                                cur_w = 0;
                            }
                            push_styled_piece(&mut cur_spans, sym, st);
                            cur_w += gw;
                        }
                    }
                } else {
                    pending_ws = Some(run.items);
                    pending_ws_w = run.width;
                }
                continue;
            }

            // Word run
            if cur_w + pending_ws_w + run.width <= width {
                if let Some(ws_items) = pending_ws.take() {
                    for (sym, st, gw) in ws_items {
                        if gw > 0 {
                            push_styled_piece(&mut cur_spans, sym, st);
                        }
                    }
                    cur_w += pending_ws_w;
                    pending_ws_w = 0;
                }
                for (sym, st, gw) in run.items {
                    push_styled_piece(&mut cur_spans, sym, st);
                    cur_w += gw;
                }
                cur_has_word = true;
            } else if run.width <= width {
                pending_ws = None;
                pending_ws_w = 0;
                if !cur_spans.is_empty() || cur_w > 0 {
                    out.push(Line::from(std::mem::take(&mut cur_spans)));
                    cur_w = 0;
                }
                for (sym, st, gw) in run.items {
                    push_styled_piece(&mut cur_spans, sym, st);
                    cur_w += gw;
                }
                cur_has_word = true;
            } else {
                // Oversized single word (> width): start on fresh row if we already placed a word,
                // or if leading indent leaves no room for the first grapheme.
                pending_ws = None;
                pending_ws_w = 0;
                let first_gw = run.items.first().map(|(_, _, gw)| *gw).unwrap_or(0);
                if cur_has_word || (cur_w > 0 && cur_w + first_gw > width) {
                    out.push(Line::from(std::mem::take(&mut cur_spans)));
                    cur_w = 0;
                    cur_has_word = false;
                }
                for (sym, st, gw) in run.items {
                    if cur_w + gw > width && cur_w > 0 {
                        out.push(Line::from(std::mem::take(&mut cur_spans)));
                        cur_w = 0;
                    }
                    push_styled_piece(&mut cur_spans, sym, st);
                    cur_w += gw;
                    cur_has_word = true;
                }
            }
        }

        if !cur_spans.is_empty() || out.len() == start_out_len {
            out.push(Line::from(cur_spans));
        }
    }

    out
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

        for g in Span::raw(logical_line).styled_graphemes(Style::default()) {
            let g_chars = g.symbol.chars().count();
            let mut disp = input_grapheme_display(g.symbol, row_w);
            let mut gw = Span::raw(disp.as_ref()).width();

            if row_w > 0 && row_w + gw > w {
                rows.push(InputRow {
                    text: std::mem::take(&mut row_text),
                    start_char: row_start_char,
                    end_char: char_idx,
                });
                row_start_char = char_idx;
                row_w = 0;
                if g.symbol == "\t" {
                    disp = input_grapheme_display(g.symbol, 0);
                    gw = Span::raw(disp.as_ref()).width();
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

        // Account for the `\n` separator between logical lines.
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
    for g in Span::raw(slice).styled_graphemes(Style::default()) {
        let g_chars = g.symbol.chars().count();
        let disp = input_grapheme_display(g.symbol, cur_col);
        let gw = Span::raw(disp.as_ref()).width();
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

#[derive(Debug)]
struct CachedApprovalModal {
    prompt: ApprovalPrompt,
    clean_title: String,
    raw_line_count: usize,
    body_width: usize,
    wrapped: Vec<Line<'static>>,
}

/// Incremental render/wrap cache for committed transcript entries and open approval modals.
///
/// Committed `SessionEntry` items are append-only within a session, so their markdown/diff
/// rendering and width-aware line wrapping are reused O(1) across streaming token frames,
/// scroll updates, and spinner ticks. Invalidates automatically on session switch, width
/// change, thinking-visibility toggle, or entry truncation.
#[derive(Debug, Default)]
pub struct TranscriptRenderCache {
    session_id: String,
    inner_width: usize,
    show_thinking: bool,
    cached_entries: usize,
    wrapped_rows: Vec<Line<'static>>,
    cached_modal: Option<CachedApprovalModal>,
    /// Number of committed `SessionEntry` renders performed (useful for cache-hit tests).
    pub entry_render_count: usize,
}

impl TranscriptRenderCache {
    pub fn clear(&mut self) {
        self.session_id.clear();
        self.inner_width = 0;
        self.cached_entries = 0;
        self.wrapped_rows.clear();
        self.cached_modal = None;
    }
}

pub fn render_ui(frame: &mut Frame<'_>, st: &UiViewState<'_>) -> UiRenderOutcome {
    render_ui_cached(frame, st, "", &mut TranscriptRenderCache::default())
}

pub fn render_ui_cached(
    frame: &mut Frame<'_>,
    st: &UiViewState<'_>,
    session_id: &str,
    cache: &mut TranscriptRenderCache,
) -> UiRenderOutcome {
    let area = frame.area();
    let is_loading = st.load_progress.state == "loading";
    let overhead_rows: u16 = 1 + if is_loading { 3 } else { 0 } + 4;
    let avail_for_input = area.height.saturating_sub(overhead_rows).max(3);
    let max_input_inner_h = ((area.height / 3).clamp(3, 8))
        .min(avail_for_input.saturating_sub(2).max(1)) as usize;

    let input_inner_w = area.width.saturating_sub(2).max(1) as usize;
    let input_layout = layout_input(st.input, st.cursor_chars, input_inner_w);
    let desired_input_inner_h = if st.input.is_empty() {
        1
    } else {
        input_layout.rows.len().clamp(1, max_input_inner_h)
    };
    let input_height = desired_input_inner_h as u16 + 2;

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
        .split(area);

    let (header_area, progress_area, chat_area, input_area) = if is_loading {
        (chunks[0], Some(chunks[1]), chunks[2], chunks[3])
    } else {
        (chunks[0], None, chunks[1], chunks[2])
    };

    render_header(frame, header_area, st);
    if let Some(pa) = progress_area {
        render_load_progress(frame, pa, st);
    }
    let (total_rows, viewport_h, inner_w, offset_from_bottom, pinned) =
        render_transcript_cached(frame, chat_area, st, session_id, cache);
    let in_scroll = render_input(frame, input_area, st, &input_layout);

    if let Some(modal) = st.modal {
        render_modal(frame, area, modal, &mut cache.cached_modal);
    } else {
        cache.cached_modal = None;
    }

    UiRenderOutcome {
        transcript_total_rows: total_rows,
        transcript_viewport_h: viewport_h,
        transcript_inner_w: inner_w,
        transcript_offset_from_bottom: offset_from_bottom,
        transcript_pinned: pinned,
        input_visual_rows: input_layout.rows.len(),
        input_inner_w,
        input_scroll_row: in_scroll,
        input_cursor_row: input_layout.cursor_row,
        input_cursor_col: input_layout.cursor_col,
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

fn push_tool_call(lines: &mut Vec<Line<'static>>, tc: &ClientToolCall) {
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
        lines.extend(render_diff(
            clean_old.as_ref(),
            clean_new.as_ref(),
            Some(&clean_path),
            "  ",
            6,
        ));
        return;
    }

    let clean_name = sanitize_single_line(&tc.name);
    let clean_args = sanitize_single_line(&tc.arguments);
    lines.push(Line::from(vec![
        Span::styled(
            format!("{} {clean_name} ", tool_icon(&tc.name)),
            fg_bold(Color::Magenta),
        ),
        Span::styled(
            truncate_with_ellipsis(&clean_args, 120),
            fg(Color::DarkGray),
        ),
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
    push_indented(lines, "  ", clean.as_ref(), fg(Color::Reset));
}

fn render_single_entry(entry: &SessionEntry, show_thinking: bool, lines: &mut Vec<Line<'static>>) {
    match entry {
        SessionEntry::User { text } => {
            push_user_entry(lines, text);
            lines.push(Line::from(""));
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
                push_tool_call(lines, tc);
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
            let clean_name = sanitize_single_line(tool_name);
            lines.push(Line::from(Span::styled(
                format!("  {tag} result:{clean_name}"),
                fg_bold(color),
            )));
            let clean = sanitize_for_tui_cow(display_text);
            let mut line_iter = clean.lines();
            for l in line_iter.by_ref().take(10) {
                lines.push(Line::from(Span::styled(format!("    {l}"), fg(Color::Gray))));
            }
            let remaining = line_iter.count();
            if remaining > 0 {
                lines.push(Line::from(Span::styled(
                    format!("    … (+{remaining} more lines)"),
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
            let clean = sanitize_for_tui_cow(summary);
            for l in clean.lines().take(6) {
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
            lines.push(Line::from(""));
        }
    }
}

fn render_transcript_cached(
    frame: &mut Frame<'_>,
    area: Rect,
    st: &UiViewState<'_>,
    session_id: &str,
    cache: &mut TranscriptRenderCache,
) -> (usize, usize, usize, usize, bool) {
    let inner_width = area.width.saturating_sub(2).max(1) as usize;
    let visible_h = area.height.saturating_sub(2) as usize;

    if cache.session_id != session_id
        || cache.inner_width != inner_width
        || cache.show_thinking != st.show_thinking
        || cache.cached_entries > st.entries.len()
    {
        cache.session_id.clear();
        cache.session_id.push_str(session_id);
        cache.inner_width = inner_width;
        cache.show_thinking = st.show_thinking;
        cache.cached_entries = 0;
        cache.wrapped_rows.clear();
    }

    if cache.cached_entries < st.entries.len() {
        let mut new_lines: Vec<Line<'static>> = Vec::new();
        for entry in &st.entries[cache.cached_entries..] {
            render_single_entry(entry, st.show_thinking, &mut new_lines);
            cache.entry_render_count += 1;
        }
        cache
            .wrapped_rows
            .extend(wrap_styled_lines(&new_lines, inner_width));
        cache.cached_entries = st.entries.len();
    }

    let mut tail_lines: Vec<Line<'static>> = Vec::new();
    if st.entries.is_empty() && !st.streaming.active {
        tail_lines.push(Line::from(Span::styled(
            "Ready. Type a prompt, or /help for commands and keybindings.",
            fg(Color::DarkGray),
        )));
    }
    if st.streaming.active {
        let spinner = SPINNER[(st.tick as usize) % SPINNER.len()];
        push_thinking(
            &mut tail_lines,
            &st.streaming.reasoning,
            st.show_thinking,
            Some(spinner),
        );
        if !st.streaming.text.is_empty() {
            push_assistant_text(&mut tail_lines, &st.streaming.text, Some(spinner));
        } else if let Some(tool) = &st.streaming.active_tool {
            let clean_tool = sanitize_single_line(tool);
            if let Some(cmd) = clean_tool.strip_prefix('!') {
                let mut spans = vec![Span::styled("$ running ", fg_bold(Color::Magenta))];
                spans.extend(highlight_bash(&truncate_with_ellipsis(cmd, 80)));
                spans.push(Span::styled(format!(" {spinner}"), fg_bold(Color::Magenta)));
                tail_lines.push(Line::from(spans));
            } else {
                tail_lines.push(Line::from(Span::styled(
                    format!("{} running {clean_tool} {spinner}", tool_icon(&clean_tool)),
                    fg_bold(Color::Magenta),
                )));
            }
        } else if st.streaming.reasoning.is_empty() {
            tail_lines.push(Line::from(Span::styled(
                format!("{spinner} Generating…"),
                fg(Color::Yellow),
            )));
        }
    }

    let tail_wrapped = if tail_lines.is_empty() {
        Vec::new()
    } else {
        wrap_styled_lines(&tail_lines, inner_width)
    };

    let committed_len = cache.wrapped_rows.len();
    let total_rows = committed_len + tail_wrapped.len();
    let max_scroll = total_rows.saturating_sub(visible_h);
    let (top_row, effective_offset, effective_pinned) =
        st.scroll.resolve(total_rows, visible_h, inner_width);

    let mut block = bordered_block(Color::DarkGray);
    if !effective_pinned && effective_offset > 0 {
        let suffix = if effective_offset == 1 { "line" } else { "lines" };
        block = block
            .title(Line::from(Span::styled(
                format!(" ↑{effective_offset} {suffix} · PgDn to bottom "),
                fg(Color::Yellow),
            )))
            .title_alignment(Alignment::Right);
    }
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if inner.width > 0 && inner.height > 0 {
        frame.buffer_mut().set_style(inner, reset_bg());
        let end_row = (top_row + visible_h).min(total_rows);
        for (row_idx, abs_row) in (top_row..end_row).enumerate() {
            let line = if abs_row < committed_len {
                &cache.wrapped_rows[abs_row]
            } else {
                &tail_wrapped[abs_row - committed_len]
            };
            let row_rect = Rect {
                x: inner.x,
                y: inner.y + row_idx as u16,
                width: inner.width,
                height: 1,
            };
            frame.render_widget(line, row_rect);
        }
    }

    if max_scroll > 0 && inner.height > 0 && area.width >= 3 {
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .track_symbol(Some("│"))
            .thumb_symbol("┃")
            .track_style(fg(Color::DarkGray))
            .thumb_style(fg(if effective_pinned {
                Color::Gray
            } else {
                Color::Yellow
            }));
        let mut sb_state = ScrollbarState::new(max_scroll.saturating_add(1))
            .position(top_row)
            .viewport_content_length(visible_h);
        let sb_area = Rect {
            x: area.x,
            y: inner.y,
            width: area.width,
            height: inner.height,
        };
        frame.render_stateful_widget(scrollbar, sb_area, &mut sb_state);
    }

    (
        total_rows,
        visible_h,
        inner_width,
        effective_offset,
        effective_pinned,
    )
}

fn render_input(
    frame: &mut Frame<'_>,
    area: Rect,
    st: &UiViewState<'_>,
    input_layout: &InputLayout,
) -> usize {
    let visible_h = area.height.saturating_sub(2) as usize;
    let max_in_scroll = input_layout.rows.len().saturating_sub(visible_h);
    let mut in_scroll = st.input_scroll_row.min(max_in_scroll);
    if input_layout.cursor_row < in_scroll {
        in_scroll = input_layout.cursor_row;
    } else if visible_h > 0 && input_layout.cursor_row >= in_scroll + visible_h {
        in_scroll = input_layout.cursor_row + 1 - visible_h;
    }

    let base_title = if st.streaming.active {
        "Prompt (generating)"
    } else {
        "Prompt"
    };
    let title = if !st.input.is_empty() && input_layout.rows.len() > visible_h {
        format!(
            " {base_title} [{}/{}] ",
            input_layout.cursor_row + 1,
            input_layout.rows.len()
        )
    } else {
        format!(" {base_title} ")
    };

    let border_color = if st.modal.is_some() {
        Color::DarkGray
    } else if st.streaming.active {
        Color::Yellow
    } else {
        Color::Cyan
    };

    let block = bordered_block(border_color).title(title);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if inner.width > 0 && inner.height > 0 {
        frame.buffer_mut().set_style(inner, reset_bg());
        if st.input.is_empty() {
            let placeholder = Line::from(Span::styled(
                "Ask chardx to inspect files, run commands, or edit code…",
                fg(Color::DarkGray),
            ));
            frame.render_widget(
                placeholder,
                Rect {
                    x: inner.x,
                    y: inner.y,
                    width: inner.width,
                    height: 1,
                },
            );
        } else {
            let end_row = (in_scroll + visible_h).min(input_layout.rows.len());
            for (row_idx, row) in input_layout.rows[in_scroll..end_row].iter().enumerate() {
                let line = Line::from(Span::styled(row.text.as_str(), fg(Color::Reset)));
                frame.render_widget(
                    line,
                    Rect {
                        x: inner.x,
                        y: inner.y + row_idx as u16,
                        width: inner.width,
                        height: 1,
                    },
                );
            }
        }

        if st.modal.is_none() {
            let rel_y = input_layout.cursor_row.saturating_sub(in_scroll);
            let cx = input_layout
                .cursor_col
                .min(inner.width.saturating_sub(1) as usize) as u16;
            let cy = rel_y.min(inner.height.saturating_sub(1) as usize) as u16;
            frame.set_cursor_position((inner.x + cx, inner.y + cy));
        }
    }

    in_scroll
}

fn render_modal(
    frame: &mut Frame<'_>,
    area: Rect,
    modal: &ActiveModal,
    cached_modal: &mut Option<CachedApprovalModal>,
) {
    match modal {
        ActiveModal::LowRam {
            check,
            for_vision,
            selected,
        } => {
            *cached_modal = None;
            let avail = fmt_gib_mib(check.mem_available_mib);
            let need = fmt_gib_mib(check.threshold_mib);
            let model = fmt_gib_mib(check.required_mib);
            let headroom = fmt_gib_mib(check.headroom_mib);
            let shortfall = fmt_gib_mib(check.shortfall_mib);
            let (title, detail, choices) = if *for_vision {
                (
                    format!(
                        " Insufficient RAM to load Vision encoder ({avail} GiB free / {need} GiB needed · free ~{shortfall} GiB) "
                    ),
                    format!(
                        "Need {need} GiB ({model} GiB vision + {headroom} GiB headroom); {avail} GiB available."
                    ),
                    ["Retry", "Load Vision anyway", "Cancel"],
                )
            } else {
                (
                    format!(
                        " Insufficient RAM to load Qwen4 ({avail} GiB free / {need} GiB needed · free ~{shortfall} GiB) "
                    ),
                    format!(
                        "Need {need} GiB ({model} GiB model + {headroom} GiB headroom); {avail} GiB available."
                    ),
                    ["Retry", "Load anyway (ignore RAM check)", "Cancel"],
                )
            };

            let popup = centered_rect(88, 11, area);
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
            let needs_rebuild = match cached_modal {
                Some(c) if c.prompt == *prompt => {
                    let height = (c.raw_line_count as u16 + 6).clamp(9, 26);
                    let popup = centered_rect(76, height, area);
                    let body_w = popup.width.saturating_sub(2) as usize;
                    c.body_width != body_w
                }
                _ => true,
            };

            if needs_rebuild {
                let clean_prompt = ApprovalPrompt {
                    tool_name: sanitize_single_line(&prompt.tool_name),
                    title: sanitize_single_line(&prompt.title),
                    message: sanitize_for_tui(&prompt.message),
                };
                let body = render_approval_message(&clean_prompt);
                let raw_line_count = body.lines.len();
                let height = (raw_line_count as u16 + 6).clamp(9, 26);
                let popup = centered_rect(76, height, area);
                let body_width = popup.width.saturating_sub(2) as usize;
                let wrapped = if body_width > 0 {
                    wrap_styled_lines(&body.lines, body_width)
                } else {
                    Vec::new()
                };
                *cached_modal = Some(CachedApprovalModal {
                    prompt: prompt.clone(),
                    clean_title: clean_prompt.title,
                    raw_line_count,
                    body_width,
                    wrapped,
                });
            }

            let entry = cached_modal.as_ref().unwrap();
            let height = (entry.raw_line_count as u16 + 6).clamp(9, 26);
            let popup = centered_rect(76, height, area);
            frame.render_widget(Clear, popup);
            let block = bordered_block(Color::Magenta).title(format!(" {} ", entry.clean_title));
            let inner = block.inner(popup);
            frame.render_widget(block, popup);

            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(2)])
                .split(inner);

            if rows[0].width > 0 && rows[0].height > 0 {
                frame.buffer_mut().set_style(rows[0], reset_bg());
                for (row_idx, line) in entry
                    .wrapped
                    .iter()
                    .take(rows[0].height as usize)
                    .enumerate()
                {
                    frame.render_widget(
                        line,
                        Rect {
                            x: rows[0].x,
                            y: rows[0].y + row_idx as u16,
                            width: rows[0].width,
                            height: 1,
                        },
                    );
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn buf_rows(buf: &Buffer) -> Vec<String> {
        (0..buf.area.height)
            .map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect())
            .collect()
    }

    fn join_inner_cols(buf: &Buffer) -> String {
        let iw = buf.area.width.saturating_sub(2) as usize;
        buf_rows(buf)
            .iter()
            .map(|r| r.chars().skip(1).take(iw).collect::<String>())
            .map(|s| s.trim_end().to_string())
            .collect()
    }

    fn assert_clean_buffer(buf: &Buffer) {
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                let cell = &buf[(x, y)];
                assert_eq!(cell.bg, Color::Reset, "non-Reset bg at ({x},{y})");
                for ch in cell.symbol().chars() {
                    assert!(
                        !ch.is_control(),
                        "control char U+{:04X} leaked at ({x},{y})",
                        ch as u32
                    );
                }
            }
        }
    }

    fn draw_frame(
        size: (u16, u16),
        entries: &[SessionEntry],
        streaming: &StreamingView,
        scroll: &mut TranscriptScrollState,
        input: &str,
        cursor_chars: usize,
        input_scroll_row: usize,
    ) -> (UiRenderOutcome, (u16, u16), Buffer) {
        let (w, h) = size;
        let prog = LoadProgressSnapshot::default();
        let metrics = ClientMetrics {
            max_ctx: 32768,
            ..ClientMetrics::default()
        };
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        let mut out = UiRenderOutcome::default();
        term.draw(|f| {
            let st = UiViewState {
                model_id: "qwen4-test",
                thinking_level: "high",
                engine_loaded: true,
                load_progress: &prog,
                metrics: &metrics,
                max_ctx: 32768,
                entries,
                streaming,
                show_thinking: true,
                scroll: *scroll,
                input,
                cursor_chars,
                input_scroll_row,
                modal: None,
                tick: 0,
            };
            out = render_ui(f, &st);
        })
        .unwrap();
        scroll.sync_from_render(&out);
        let pos = term.get_cursor_position().unwrap();
        (out, (pos.x, pos.y), term.backend().buffer().clone())
    }

    fn make_long_thinking_entries() -> Vec<SessionEntry> {
        let para = (0..18)
            .map(|i| format!("reasoningtok{i:02}"))
            .collect::<Vec<_>>()
            .join(" ");
        let reasoning = (0..18)
            .map(|p| format!("step{p:02}: {para}"))
            .collect::<Vec<_>>()
            .join("\n");
        vec![
            SessionEntry::User {
                text: "Analyze the architecture thoroughly.".into(),
            },
            SessionEntry::Assistant {
                response_id: Some("resp_long".into()),
                reasoning,
                text: "Final summary:\n\nFINAL_ANSWER_SENTINEL: task complete.".into(),
                tool_calls: vec![],
                stop_reason: "completed".into(),
            },
        ]
    }

    #[test]
    fn long_thinking_trace_and_final_assistant_response_always_visible_at_bottom() {
        let entries = make_long_thinking_entries();
        let streaming = StreamingView::default();
        for size in [(50, 24), (120, 30)] {
            let mut scroll = TranscriptScrollState::default();
            let (out, _, buf) = draw_frame(size, &entries, &streaming, &mut scroll, "", 0, 0);
            assert!(out.transcript_pinned && out.transcript_offset_from_bottom == 0);
            assert_clean_buffer(&buf);
            let flat = buf_rows(&buf).join("\n");
            assert!(
                flat.contains("FINAL_ANSWER_SENTINEL: task complete."),
                "final output missing at {size:?} (rows={}):\n{flat}",
                out.transcript_total_rows
            );
        }
    }

    #[test]
    fn terminal_resize_pinned_and_scrolled_up_keeps_bottom_reachable() {
        let entries = make_long_thinking_entries();
        let streaming = StreamingView::default();
        let mut scroll = TranscriptScrollState::default();

        // Pinned across aggressive resizes: final assistant response stays visible at bottom.
        for size in [(120, 35), (48, 20), (80, 30), (140, 40), (42, 16)] {
            let (_, _, buf) = draw_frame(size, &entries, &streaming, &mut scroll, "", 0, 0);
            assert!(scroll.pinned_to_bottom);
            assert!(buf_rows(&buf).join("\n").contains("FINAL_ANSWER_SENTINEL"));
        }

        // Scrolled up across resizes: clamps cleanly and always reaches bottom on PgDn.
        scroll.page_up();
        scroll.page_up();
        assert!(!scroll.pinned_to_bottom);
        for size in [(80, 26), (48, 20), (140, 40)] {
            draw_frame(size, &entries, &streaming, &mut scroll, "", 0, 0);
            assert!(scroll.offset_from_bottom <= scroll.last_max_scroll());
        }
        let mut last_buf = Buffer::empty(Rect::default());
        for _ in 0..40 {
            scroll.page_down();
            let (_, _, buf) = draw_frame((48, 20), &entries, &streaming, &mut scroll, "", 0, 0);
            last_buf = buf;
            if scroll.pinned_to_bottom {
                break;
            }
        }
        assert!(scroll.pinned_to_bottom);
        assert!(buf_rows(&last_buf).join("\n").contains("FINAL_ANSWER_SENTINEL"));
    }

    #[test]
    fn scroll_overshoot_has_zero_dead_debt_and_streaming_preserves_reading_anchor() {
        let entries = make_long_thinking_entries();
        let mut streaming = StreamingView::default();
        let mut scroll = TranscriptScrollState::default();

        draw_frame((80, 22), &entries, &streaming, &mut scroll, "", 0, 0);
        let max_scroll = scroll.last_max_scroll();
        assert!(max_scroll > 20);

        // Overshoot PgUp 50x: clamped immediately so the very first Down moves viewport.
        for _ in 0..50 {
            scroll.page_up();
        }
        assert_eq!(scroll.offset_from_bottom, max_scroll);
        let (_, _, at_top_buf) = draw_frame((80, 22), &entries, &streaming, &mut scroll, "", 0, 0);
        scroll.scroll_down(2);
        assert_eq!(scroll.offset_from_bottom, max_scroll - 2);
        let (_, _, after_down_buf) =
            draw_frame((80, 22), &entries, &streaming, &mut scroll, "", 0, 0);
        let at_top = buf_rows(&at_top_buf);
        let after_down = buf_rows(&after_down_buf);
        assert_ne!(at_top[2], after_down[2]);

        // Streaming new lines while scrolled up keeps inner reading rows rock-solid.
        let inner_slice = |rows: &[String]| -> Vec<String> {
            rows[2..17]
                .iter()
                .map(|r| r.chars().skip(1).take(78).collect())
                .collect()
        };
        let before = inner_slice(&after_down);
        streaming.active = true;
        streaming.reasoning = (0..10)
            .map(|i| format!("live_stream_token_line_{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let (_, _, during_buf) = draw_frame((80, 22), &entries, &streaming, &mut scroll, "", 0, 0);
        let during = buf_rows(&during_buf);
        assert!(!scroll.pinned_to_bottom);
        assert_eq!(inner_slice(&during), before);
        assert!(during[1].contains("PgDn to bottom"));
    }

    #[test]
    fn bash_output_with_ansi_osc_tabs_and_cr_has_zero_control_chars_and_clean_thinking() {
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

        let streaming = StreamingView::default();
        let mut scroll = TranscriptScrollState::default();
        let (_, _, buf) = draw_frame((90, 30), &entries, &streaming, &mut scroll, "", 0, 0);
        assert_clean_buffer(&buf);
        let flat = buf_rows(&buf).join("\n");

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
        for leaked in ["[31m", "[2A", "[2K", "https://example.com", "10%", "50%"] {
            assert!(!flat.contains(leaked), "leaked artifact {leaked:?}:\n{flat}");
        }
    }

    #[test]
    fn input_box_auto_expands_wraps_scrolls_and_tracks_utf8_cursor_across_resizes() {
        let streaming = StreamingView::default();
        let mut scroll = TranscriptScrollState::default();

        // Empty input -> 1 visual row, cursor at (1, 22).
        let (out0, c0, buf0) = draw_frame((80, 24), &[], &streaming, &mut scroll, "", 0, 0);
        assert_clean_buffer(&buf0);
        assert_eq!(out0.input_visual_rows, 1);
        assert_eq!(c0, (1, 22));

        // 200-char single-line prompt (no '\n') -> auto-expands & keeps tail + cursor visible.
        let p200 = format!("{}TAIL_VISIBLE_END", "a".repeat(184));
        let (out200, c200, buf200) =
            draw_frame((80, 24), &[], &streaming, &mut scroll, &p200, p200.len(), 0);
        assert_clean_buffer(&buf200);
        assert_eq!(out200.input_visual_rows, 3);
        assert!(buf_rows(&buf200).join("\n").contains("TAIL_VISIBLE_END"));
        assert!(c200.0 >= 1 && c200.0 < 79 && c200.1 == 22);

        // Narrow resize (40x24) -> expands further, zero truncation.
        let (out_n, c_n, buf_n) =
            draw_frame((40, 24), &[], &streaming, &mut scroll, &p200, p200.len(), 0);
        assert_clean_buffer(&buf_n);
        assert!(out_n.input_visual_rows >= 6 && c_n.0 >= 1 && c_n.0 < 39);
        assert!(join_inner_cols(&buf_n).contains("TAIL_VISIBLE_END"));

        // Huge 1200-char prompt -> caps height (transcript >=4 rows) & scrolls to cursor/Home.
        let huge = format!("START_SENTINEL_{}_END_SENTINEL", "b".repeat(1170));
        let (out_t, c_t, buf_t) =
            draw_frame((80, 24), &[], &streaming, &mut scroll, &huge, huge.len(), 0);
        assert_clean_buffer(&buf_t);
        assert!(out_t.transcript_viewport_h >= 4 && out_t.input_scroll_row > 0);
        assert!(join_inner_cols(&buf_t).contains("END_SENTINEL"));
        assert!(c_t.0 >= 1 && c_t.0 < 79 && c_t.1 == 22);

        let (out_h, c_h, buf_h) = draw_frame(
            (80, 24),
            &[],
            &streaming,
            &mut scroll,
            &huge,
            0,
            out_t.input_scroll_row,
        );
        assert_eq!(out_h.input_scroll_row, 0);
        assert!(buf_rows(&buf_h).join("\n").contains("START_SENTINEL_"));
        assert_eq!(c_h.0, 1);

        // UTF-8 wide CJK chars + exact-width wrap + visual-row Up navigation.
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
        assert_eq!((lay_exact.rows.len(), lay_exact.cursor_row, lay_exact.cursor_col), (2, 1, 0));
    }

    #[test]
    fn transcript_render_cache_reuses_committed_entries_and_invalidates_cleanly() {
        let mut entries = make_long_thinking_entries();
        let mut streaming = StreamingView {
            active: true,
            reasoning: "streaming thought...".into(),
            text: "streaming reply".into(),
            active_tool: None,
        };
        let mut cache = TranscriptRenderCache::default();
        let prog = LoadProgressSnapshot::default();
        let metrics = ClientMetrics {
            max_ctx: 32768,
            ..ClientMetrics::default()
        };

        let draw_cached = |size: (u16, u16),
                           ents: &[SessionEntry],
                           st_view: &StreamingView,
                           show_thinking: bool,
                           sid: &str,
                           tick: u64,
                           c: &mut TranscriptRenderCache|
         -> (UiRenderOutcome, Buffer) {
            let mut term = Terminal::new(TestBackend::new(size.0, size.1)).unwrap();
            let mut out = UiRenderOutcome::default();
            term.draw(|f| {
                let view = UiViewState {
                    model_id: "qwen4-test",
                    thinking_level: "high",
                    engine_loaded: true,
                    load_progress: &prog,
                    metrics: &metrics,
                    max_ctx: 32768,
                    entries: ents,
                    streaming: st_view,
                    show_thinking,
                    scroll: TranscriptScrollState::default(),
                    input: "",
                    cursor_chars: 0,
                    input_scroll_row: 0,
                    modal: None,
                    tick,
                };
                out = render_ui_cached(f, &view, sid, c);
            })
            .unwrap();
            (out, term.backend().buffer().clone())
        };

        // Initial render renders all 2 committed entries once.
        let (out1, buf1) = draw_cached((80, 24), &entries, &streaming, true, "sess-1", 0, &mut cache);
        assert_eq!(cache.entry_render_count, 2);

        // Streaming delta + spinner tick redraws MUST NOT re-render committed entries.
        streaming.text.push_str(" more tokens");
        let (out2, buf2) = draw_cached((80, 24), &entries, &streaming, true, "sess-1", 3, &mut cache);
        assert_eq!(cache.entry_render_count, 2);
        assert!(out2.transcript_total_rows >= out1.transcript_total_rows);

        // Cached output matches fresh uncached render byte-for-byte.
        let mut fresh = TranscriptRenderCache::default();
        let (_, buf2_fresh) =
            draw_cached((80, 24), &entries, &streaming, true, "sess-1", 3, &mut fresh);
        assert_eq!(buf_rows(&buf2), buf_rows(&buf2_fresh));
        assert_clean_buffer(&buf1);
        assert_clean_buffer(&buf2);

        // Appending 1 entry renders only the newly appended entry (+1, not +3).
        entries.push(SessionEntry::User {
            text: "Follow up".into(),
        });
        draw_cached((80, 24), &entries, &streaming, true, "sess-1", 4, &mut cache);
        assert_eq!(cache.entry_render_count, 3);

        // Toggling show_thinking, changing width, or switching session invalidates & rebuilds.
        draw_cached((80, 24), &entries, &streaming, false, "sess-1", 4, &mut cache);
        assert_eq!(cache.entry_render_count, 6);
        draw_cached((60, 24), &entries, &streaming, false, "sess-1", 4, &mut cache);
        assert_eq!(cache.entry_render_count, 9);
        draw_cached((60, 24), &entries, &streaming, false, "sess-2", 4, &mut cache);
        assert_eq!(cache.entry_render_count, 12);
    }
}
