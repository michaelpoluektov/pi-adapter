//! `pi-tui`-style inline differential ANSI terminal renderer and lifecycle guard.
//!
//! Operates strictly in the terminal's normal buffer (never AlternateScreen or mouse capture):
//! - Finalized transcript blocks are committed once to native terminal scrollback.
//! - The live bottom viewport (streaming preview, modals, input composer, status bar) is
//!   clamped to `H <= term_rows.saturating_sub(1).max(1)` and updated differentially line-by-line
//!   inside DEC Mode 2026 Synchronized Output (`\x1b[?2026h ... \x1b[?2026l`).
//! - Inline toggles (`Ctrl+T` / `Ctrl+O`), `/new`, `/clear`, and `/resume` perform a clean
//!   synchronized scrollback + screen rebuild (`\x1b[3J\x1b[2J\x1b[H`).

use std::fmt::Write as _;
use std::io::{self, Write as _};

use crossterm::terminal::{disable_raw_mode, enable_raw_mode};

pub const SYNC_START: &str = "\x1b[?2026h";
pub const SYNC_END: &str = "\x1b[?2026l";
pub const CLEAR_ALL_SCROLLBACK_HOME: &str = "\x1b[3J\x1b[2J\x1b[H";
pub const BRACKETED_PASTE_ENABLE: &str = "\x1b[?2004h";
pub const BRACKETED_PASTE_DISABLE: &str = "\x1b[?2004l";
pub const CURSOR_HIDE: &str = "\x1b[?25l";
pub const CURSOR_SHOW: &str = "\x1b[?25h";
pub const SGR_RESET: &str = "\x1b[0m";

/// Maximum allowed live bottom viewport height so cursor-up (`\x1b[NA`) never attempts to move
/// above row 1 of the visible terminal screen.
#[inline]
pub fn max_viewport_height(term_rows: u16) -> usize {
    (term_rows as usize).saturating_sub(1).max(1)
}

/// Output target abstraction for real stdout and headless virtual-terminal tests.
pub trait RenderSink {
    fn size(&self) -> (u16, u16);
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()>;
    fn flush(&mut self) -> io::Result<()>;
}

/// Real stdout sink tracking the latest `(cols, rows)` terminal dimensions.
pub struct StdoutSink {
    stdout: io::Stdout,
    cols: u16,
    rows: u16,
}

impl StdoutSink {
    pub fn new() -> Self {
        let (cols, rows) = crossterm::terminal::size().unwrap_or((80, 24));
        Self {
            stdout: io::stdout(),
            cols: cols.max(1),
            rows: rows.max(1),
        }
    }

    pub fn set_size(&mut self, cols: u16, rows: u16) {
        self.cols = cols.max(1);
        self.rows = rows.max(1);
    }
}

impl Default for StdoutSink {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderSink for StdoutSink {
    fn size(&self) -> (u16, u16) {
        (self.cols, self.rows)
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.stdout.write_all(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stdout.flush()
    }
}

/// In-memory headless sink for deterministic virtual-terminal testing.
#[derive(Debug, Clone)]
pub struct BufferSink {
    cols: u16,
    rows: u16,
    buf: Vec<u8>,
}

impl BufferSink {
    pub fn new(cols: u16, rows: u16) -> Self {
        Self {
            cols: cols.max(1),
            rows: rows.max(1),
            buf: Vec::new(),
        }
    }

    pub fn set_size(&mut self, cols: u16, rows: u16) {
        self.cols = cols.max(1);
        self.rows = rows.max(1);
    }

    pub fn output(&self) -> &str {
        std::str::from_utf8(&self.buf).unwrap_or("")
    }

    pub fn take_output(&mut self) -> String {
        let bytes = std::mem::take(&mut self.buf);
        String::from_utf8(bytes).unwrap_or_default()
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

impl RenderSink for BufferSink {
    fn size(&self) -> (u16, u16) {
        (self.cols, self.rows)
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Restores terminal state unconditionally (used by both normal exit and panic hook).
fn restore_terminal_best_effort() {
    let mut out = io::stdout();
    let _ = out.write_all(
        concat!(
            "\x1b[?2026l",
            "\x1b[?2004l",
            "\x1b[?25h",
            "\x1b[0m",
            "\r\n"
        )
        .as_bytes(),
    );
    let _ = out.flush();
    let _ = disable_raw_mode();
}

/// RAII terminal guard for normal-buffer raw mode + bracketed paste + panic restoration.
pub struct InlineTerminalGuard {
    restored: bool,
}

impl InlineTerminalGuard {
    pub fn enter() -> Result<Self, String> {
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal_best_effort();
            prev_hook(info);
        }));

        enable_raw_mode().map_err(|e| format!("Failed to enable raw mode: {e}"))?;
        let mut out = io::stdout();
        if let Err(e) = out
            .write_all(concat!("\x1b[?2004h", "\x1b[0m").as_bytes())
            .and_then(|()| out.flush())
        {
            let _ = disable_raw_mode();
            return Err(format!("Failed to initialize inline terminal: {e}"));
        }
        Ok(Self { restored: false })
    }

    pub fn restore(&mut self) {
        if self.restored {
            return;
        }
        self.restored = true;
        let mut out = io::stdout();
        let _ = out.write_all(
            concat!("\x1b[?2026l", "\x1b[?2004l", "\x1b[?25h", "\x1b[0m").as_bytes(),
        );
        let _ = out.flush();
        let _ = disable_raw_mode();
    }
}

impl Drop for InlineTerminalGuard {
    fn drop(&mut self) {
        if !self.restored {
            self.restored = true;
            restore_terminal_best_effort();
        }
    }
}

/// Hardware cursor target inside the live bottom viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ViewportCursor {
    /// 0-based row index inside the live viewport (`0..rows.len()`).
    pub row: usize,
    /// 0-based display column (`0..term_cols`).
    pub col: usize,
    /// Whether the hardware cursor should be visible (hidden while a modal is active).
    pub visible: bool,
}

/// A single pre-clamped, ANSI-encoded viewport row plus its exact terminal display width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedRow {
    pub ansi: String,
    pub width: usize,
}

/// Complete live bottom viewport frame returned by `ui::build_live_viewport`.
#[derive(Debug, Clone)]
pub struct ViewportFrame {
    pub rows: Vec<EncodedRow>,
    pub cursor: ViewportCursor,
}

fn compute_reflow_cursor_up(
    prev_rows: &[EncodedRow],
    prev_cursor_row: usize,
    prev_cursor_col: usize,
    new_cols: usize,
) -> usize {
    let w = new_cols.max(1);
    let mut up = 0usize;
    for row in prev_rows.iter().take(prev_cursor_row) {
        let phys = if row.width == 0 {
            1
        } else {
            row.width.div_ceil(w)
        };
        up = up.saturating_add(phys);
    }
    up.saturating_add(prev_cursor_col / w)
}

fn emit_fresh_viewport(
    buf: &mut String,
    rows: &[EncodedRow],
    target_cursor_row: usize,
    target_cursor_col: usize,
    cursor_visible: bool,
) {
    for (idx, row) in rows.iter().enumerate() {
        if idx > 0 {
            buf.push_str("\r\n");
        }
        buf.push_str("\x1b[2K");
        buf.push_str(&row.ansi);
    }
    let last_row = rows.len().saturating_sub(1);
    buf.push('\r');
    if last_row > target_cursor_row {
        let _ = write!(buf, "\x1b[{}A", last_row - target_cursor_row);
    }
    if target_cursor_col > 0 {
        let _ = write!(buf, "\x1b[{}C", target_cursor_col);
    }
    if cursor_visible {
        buf.push_str(CURSOR_SHOW);
    }
}

fn move_to_viewport_row(
    buf: &mut String,
    cur_row: &mut usize,
    allocated: &mut usize,
    target: usize,
) {
    if target == *cur_row {
        return;
    }
    if target < *cur_row {
        buf.push('\r');
        let _ = write!(buf, "\x1b[{}A", *cur_row - target);
        *cur_row = target;
    } else if target < *allocated {
        buf.push('\r');
        let _ = write!(buf, "\x1b[{}B", target - *cur_row);
        *cur_row = target;
    } else if *allocated > 0 {
        let last_alloc = *allocated - 1;
        if *cur_row < last_alloc {
            buf.push('\r');
            let _ = write!(buf, "\x1b[{}B", last_alloc - *cur_row);
            *cur_row = last_alloc;
        }
        for _ in 0..(target - *cur_row) {
            buf.push_str("\r\n");
        }
        *cur_row = target;
        *allocated = target + 1;
    } else {
        for _ in 0..target {
            buf.push_str("\r\n");
        }
        *cur_row = target;
        *allocated = target + 1;
    }
}

/// Stateful inline differential ANSI renderer tracking committed scrollback entries
/// and the live bottom viewport.
#[derive(Debug, Default)]
pub struct InlineRenderer {
    initialized: bool,
    prev_rows: Vec<EncodedRow>,
    prev_cursor_row: usize,
    prev_cursor_col: usize,
    prev_cursor_visible: bool,
    last_size: (u16, u16),
    committed_entries: usize,
    committed_session_id: String,
    committed_show_thinking: bool,
    committed_show_tool_output: bool,
}

impl InlineRenderer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn committed_entries(&self) -> usize {
        self.committed_entries
    }

    pub fn prev_viewport_height(&self) -> usize {
        self.prev_rows.len()
    }

    /// Renders the current state into `sink` using synchronized output, commit-once finalized
    /// scrollback lines, differential bottom-viewport updates, and inline toggle rebuilds.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame<S, FFinal, FView>(
        &mut self,
        sink: &mut S,
        session_id: &str,
        total_entries: usize,
        show_thinking: bool,
        show_tool_output: bool,
        force_full_rebuild: bool,
        render_entries: FFinal,
        render_viewport: FView,
    ) -> io::Result<()>
    where
        S: RenderSink,
        FFinal: FnOnce(usize, usize) -> Vec<String>,
        FView: FnOnce(u16, u16, usize) -> ViewportFrame,
    {
        let (raw_cols, raw_rows) = sink.size();
        let cols = raw_cols.max(1);
        let rows = raw_rows.max(1);
        let max_h = max_viewport_height(rows);

        let mut frame = render_viewport(cols, rows, max_h);
        if frame.rows.is_empty() {
            frame.rows.push(EncodedRow {
                ansi: String::new(),
                width: 0,
            });
        } else if frame.rows.len() > max_h {
            frame.rows.truncate(max_h);
        }

        let target_cursor_row = if frame.cursor.visible {
            frame.cursor.row.min(frame.rows.len() - 1)
        } else {
            frame.rows.len() - 1
        };
        let target_cursor_col = if frame.cursor.visible {
            frame.cursor.col.min((cols as usize).saturating_sub(1))
        } else {
            0
        };

        let size_changed = self.initialized && self.last_size != (cols, rows);
        let full_rebuild = force_full_rebuild
            || (self.initialized
                && (self.committed_session_id != session_id
                    || self.committed_show_thinking != show_thinking
                    || self.committed_show_tool_output != show_tool_output
                    || total_entries < self.committed_entries));

        if full_rebuild {
            let finalized = render_entries(0, total_entries);
            let mut buf = String::with_capacity(512 + finalized.len() * 64);
            buf.push_str(SYNC_START);
            buf.push_str(CURSOR_HIDE);
            buf.push_str(CLEAR_ALL_SCROLLBACK_HOME);
            for line in &finalized {
                buf.push_str(line);
                buf.push_str("\r\n");
            }
            emit_fresh_viewport(
                &mut buf,
                &frame.rows,
                target_cursor_row,
                target_cursor_col,
                frame.cursor.visible,
            );
            buf.push_str(SYNC_END);
            sink.write_all(buf.as_bytes())?;
            sink.flush()?;

            self.initialized = true;
            self.last_size = (cols, rows);
            self.committed_entries = total_entries;
            self.committed_session_id.clear();
            self.committed_session_id.push_str(session_id);
            self.committed_show_thinking = show_thinking;
            self.committed_show_tool_output = show_tool_output;
            self.prev_rows = frame.rows;
            self.prev_cursor_row = target_cursor_row;
            self.prev_cursor_col = target_cursor_col;
            self.prev_cursor_visible = frame.cursor.visible;
            return Ok(());
        }

        let has_new_commits = total_entries > self.committed_entries;
        if !self.initialized || has_new_commits || size_changed || self.prev_rows.is_empty() {
            let finalized = if has_new_commits {
                render_entries(self.committed_entries, total_entries)
            } else {
                Vec::new()
            };

            let mut buf = String::with_capacity(512 + finalized.len() * 64);
            buf.push_str(SYNC_START);
            buf.push_str(CURSOR_HIDE);

            if !self.prev_rows.is_empty() {
                let up = if size_changed {
                    compute_reflow_cursor_up(
                        &self.prev_rows,
                        self.prev_cursor_row,
                        self.prev_cursor_col,
                        cols as usize,
                    )
                } else {
                    self.prev_cursor_row
                }
                .min((rows as usize).saturating_sub(1));
                buf.push('\r');
                if up > 0 {
                    let _ = write!(buf, "\x1b[{up}A");
                }
                buf.push_str("\r\x1b[J");
            } else {
                buf.push_str("\r\x1b[J");
            }

            for line in &finalized {
                buf.push_str(line);
                buf.push_str("\r\n");
            }

            emit_fresh_viewport(
                &mut buf,
                &frame.rows,
                target_cursor_row,
                target_cursor_col,
                frame.cursor.visible,
            );
            buf.push_str(SYNC_END);
            sink.write_all(buf.as_bytes())?;
            sink.flush()?;

            self.initialized = true;
            self.last_size = (cols, rows);
            self.committed_entries = total_entries;
            self.committed_session_id.clear();
            self.committed_session_id.push_str(session_id);
            self.committed_show_thinking = show_thinking;
            self.committed_show_tool_output = show_tool_output;
            self.prev_rows = frame.rows;
            self.prev_cursor_row = target_cursor_row;
            self.prev_cursor_col = target_cursor_col;
            self.prev_cursor_visible = frame.cursor.visible;
            return Ok(());
        }

        // Differential live-viewport update (zero scrollback writes).
        let rows_identical = self.prev_rows.len() == frame.rows.len()
            && self
                .prev_rows
                .iter()
                .zip(&frame.rows)
                .all(|(a, b)| a.ansi == b.ansi);
        let cursor_identical = self.prev_cursor_row == target_cursor_row
            && self.prev_cursor_col == target_cursor_col
            && self.prev_cursor_visible == frame.cursor.visible;
        if rows_identical && cursor_identical {
            return Ok(());
        }

        let mut buf = String::with_capacity(512);
        buf.push_str(SYNC_START);

        if rows_identical {
            if self.prev_cursor_row != target_cursor_row {
                buf.push('\r');
                if target_cursor_row < self.prev_cursor_row {
                    let _ = write!(buf, "\x1b[{}A", self.prev_cursor_row - target_cursor_row);
                } else {
                    let _ = write!(buf, "\x1b[{}B", target_cursor_row - self.prev_cursor_row);
                }
                if target_cursor_col > 0 {
                    let _ = write!(buf, "\x1b[{}C", target_cursor_col);
                }
            } else if self.prev_cursor_col != target_cursor_col {
                buf.push('\r');
                if target_cursor_col > 0 {
                    let _ = write!(buf, "\x1b[{}C", target_cursor_col);
                }
            }
            if self.prev_cursor_visible != frame.cursor.visible {
                buf.push_str(if frame.cursor.visible {
                    CURSOR_SHOW
                } else {
                    CURSOR_HIDE
                });
            }
            buf.push_str(SYNC_END);
            sink.write_all(buf.as_bytes())?;
            sink.flush()?;

            self.prev_cursor_row = target_cursor_row;
            self.prev_cursor_col = target_cursor_col;
            self.prev_cursor_visible = frame.cursor.visible;
            return Ok(());
        }

        buf.push_str(CURSOR_HIDE);
        let prev_len = self.prev_rows.len();
        let next_len = frame.rows.len();
        let mut cur_row = self.prev_cursor_row;
        let mut allocated = prev_len;

        for (r, next_row) in frame.rows.iter().enumerate() {
            let unchanged = r < prev_len && self.prev_rows[r].ansi == next_row.ansi;
            if unchanged {
                continue;
            }
            move_to_viewport_row(&mut buf, &mut cur_row, &mut allocated, r);
            buf.push_str("\r\x1b[2K");
            buf.push_str(&next_row.ansi);
        }

        if next_len < prev_len {
            move_to_viewport_row(&mut buf, &mut cur_row, &mut allocated, next_len);
            buf.push_str("\r\x1b[J");
        }

        move_to_viewport_row(&mut buf, &mut cur_row, &mut allocated, target_cursor_row);
        buf.push('\r');
        if target_cursor_col > 0 {
            let _ = write!(buf, "\x1b[{}C", target_cursor_col);
        }
        if frame.cursor.visible {
            buf.push_str(CURSOR_SHOW);
        }
        buf.push_str(SYNC_END);

        sink.write_all(buf.as_bytes())?;
        sink.flush()?;

        self.prev_rows = frame.rows;
        self.prev_cursor_row = target_cursor_row;
        self.prev_cursor_col = target_cursor_col;
        self.prev_cursor_visible = frame.cursor.visible;
        Ok(())
    }

    /// Parks the cursor cleanly on a new line below the live viewport before exiting the TUI.
    pub fn finish<S: RenderSink>(&mut self, sink: &mut S) -> io::Result<()> {
        let mut buf = String::new();
        if !self.prev_rows.is_empty() {
            let last = self.prev_rows.len() - 1;
            if last > self.prev_cursor_row {
                buf.push('\r');
                let _ = write!(buf, "\x1b[{}B", last - self.prev_cursor_row);
            }
            buf.push_str("\r\n");
        }
        buf.push_str(CURSOR_SHOW);
        buf.push_str(SGR_RESET);
        sink.write_all(buf.as_bytes())?;
        sink.flush()?;
        self.prev_rows.clear();
        self.prev_cursor_row = 0;
        self.prev_cursor_col = 0;
        self.prev_cursor_visible = true;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod vterm {
    //! Minimal ANSI/VT100 virtual terminal emulator for verifying cursor bounds, scrollback,
    //! synchronized output, differential redraws, and SGR invariants in headless tests.

    use crate::tui::style::char_display_width;

    #[derive(Debug, Clone)]
    pub struct VirtualTerminal {
        pub cols: usize,
        pub rows: usize,
        pub scrollback: Vec<String>,
        pub screen: Vec<Vec<char>>,
        pub cursor_x: usize,
        pub cursor_y: usize,
        pub cursor_visible: bool,
        pub sync_depth: i32,
        pub sync_frames: usize,
        pub cursor_up_overflows: usize,
        pub has_non_default_bg: bool,
        pub cur_bg_non_default: bool,
        pub clear_scrollback_count: usize,
    }

    impl VirtualTerminal {
        pub fn new(cols: usize, rows: usize) -> Self {
            Self {
                cols: cols.max(1),
                rows: rows.max(1),
                scrollback: Vec::new(),
                screen: vec![vec![' '; cols.max(1)]; rows.max(1)],
                cursor_x: 0,
                cursor_y: 0,
                cursor_visible: true,
                sync_depth: 0,
                sync_frames: 0,
                cursor_up_overflows: 0,
                has_non_default_bg: false,
                cur_bg_non_default: false,
                clear_scrollback_count: 0,
            }
        }

        pub fn resize(&mut self, new_cols: usize, new_rows: usize) {
            self.cols = new_cols.max(1);
            self.rows = new_rows.max(1);
            self.screen = vec![vec![' '; self.cols]; self.rows];
            self.cursor_x = self.cursor_x.min(self.cols - 1);
            self.cursor_y = self.cursor_y.min(self.rows - 1);
        }

        fn scroll_up_one(&mut self) {
            let top = self.screen.remove(0);
            let line: String = top.into_iter().collect::<String>().trim_end().to_string();
            self.scrollback.push(line);
            self.screen.push(vec![' '; self.cols]);
        }

        fn newline(&mut self) {
            if self.cursor_y + 1 >= self.rows {
                self.scroll_up_one();
            } else {
                self.cursor_y += 1;
            }
        }

        pub fn feed(&mut self, data: &str) {
            let bytes = data.as_bytes();
            let n = bytes.len();
            let mut i = 0usize;
            while i < n {
                if bytes[i] == 0x1b && i + 1 < n && bytes[i + 1] == b'[' {
                    let mut j = i + 2;
                    while j < n && !(0x40..=0x7E).contains(&bytes[j]) {
                        j += 1;
                    }
                    if j < n {
                        let params = &data[i + 2..j];
                        let final_b = bytes[j];
                        self.handle_csi(params, final_b);
                        i = j + 1;
                        continue;
                    }
                }
                let ch = data[i..].chars().next().unwrap();
                i += ch.len_utf8();
                match ch {
                    '\r' => self.cursor_x = 0,
                    '\n' => self.newline(),
                    c if c.is_control() => {}
                    c => {
                        let w = char_display_width(c);
                        if w == 0 {
                            continue;
                        }
                        if self.cursor_x + w > self.cols {
                            self.cursor_x = 0;
                            self.newline();
                        }
                        if self.cursor_x < self.cols {
                            self.screen[self.cursor_y][self.cursor_x] = c;
                            if w == 2 && self.cursor_x + 1 < self.cols {
                                self.screen[self.cursor_y][self.cursor_x + 1] = '\0';
                            }
                            self.cursor_x += w;
                            if self.cur_bg_non_default {
                                self.has_non_default_bg = true;
                            }
                        }
                    }
                }
            }
        }

        fn handle_csi(&mut self, params: &str, final_b: u8) {
            if let Some(priv_p) = params.strip_prefix('?') {
                match (priv_p, final_b) {
                    ("2026", b'h') => {
                        self.sync_depth += 1;
                        self.sync_frames += 1;
                    }
                    ("2026", b'l') => self.sync_depth -= 1,
                    ("25", b'h') => self.cursor_visible = true,
                    ("25", b'l') => self.cursor_visible = false,
                    _ => {}
                }
                return;
            }
            let num = |default: usize| -> usize {
                params
                    .split(';')
                    .next()
                    .and_then(|s| if s.is_empty() { None } else { s.parse().ok() })
                    .unwrap_or(default)
            };
            match final_b {
                b'A' => {
                    let k = num(1);
                    if k > self.cursor_y {
                        self.cursor_up_overflows += 1;
                    }
                    self.cursor_y = self.cursor_y.saturating_sub(k);
                }
                b'B' => {
                    let k = num(1);
                    self.cursor_y = (self.cursor_y + k).min(self.rows - 1);
                }
                b'C' => {
                    let k = num(1);
                    self.cursor_x = (self.cursor_x + k).min(self.cols - 1);
                }
                b'G' => {
                    let c = num(1).saturating_sub(1);
                    self.cursor_x = c.min(self.cols - 1);
                }
                b'H' => {
                    let mut parts = params.split(';');
                    let r = parts
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1)
                        .saturating_sub(1);
                    let c = parts
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1)
                        .saturating_sub(1);
                    self.cursor_y = r.min(self.rows - 1);
                    self.cursor_x = c.min(self.cols - 1);
                }
                b'J' => match num(0) {
                    0 => {
                        for x in self.cursor_x..self.cols {
                            self.screen[self.cursor_y][x] = ' ';
                        }
                        for y in (self.cursor_y + 1)..self.rows {
                            self.screen[y].fill(' ');
                        }
                    }
                    2 => {
                        for row in &mut self.screen {
                            row.fill(' ');
                        }
                    }
                    3 => {
                        self.scrollback.clear();
                        self.clear_scrollback_count += 1;
                    }
                    _ => {}
                },
                b'K' => match num(0) {
                    0 => {
                        for x in self.cursor_x..self.cols {
                            self.screen[self.cursor_y][x] = ' ';
                        }
                    }
                    2 => {
                        self.screen[self.cursor_y].fill(' ');
                    }
                    _ => {}
                },
                b'm' => {
                    let codes: Vec<u16> = if params.is_empty() {
                        vec![0]
                    } else {
                        params
                            .split(';')
                            .filter_map(|s| s.parse::<u16>().ok())
                            .collect()
                    };
                    let mut idx = 0;
                    while idx < codes.len() {
                        match codes[idx] {
                            0 | 49 => self.cur_bg_non_default = false,
                            40..=47 | 100..=107 => self.cur_bg_non_default = true,
                            48 => {
                                self.cur_bg_non_default = true;
                                if codes.get(idx + 1) == Some(&5) {
                                    idx += 2;
                                } else if codes.get(idx + 1) == Some(&2) {
                                    idx += 4;
                                }
                            }
                            38 => {
                                if codes.get(idx + 1) == Some(&5) {
                                    idx += 2;
                                } else if codes.get(idx + 1) == Some(&2) {
                                    idx += 4;
                                }
                            }
                            _ => {}
                        }
                        idx += 1;
                    }
                }
                _ => {}
            }
        }

        pub fn screen_lines(&self) -> Vec<String> {
            self.screen
                .iter()
                .map(|r| {
                    r.iter()
                        .copied()
                        .filter(|&c| c != '\0')
                        .collect::<String>()
                        .trim_end()
                        .to_string()
                })
                .collect()
        }

        pub fn full_history(&self) -> Vec<String> {
            let mut all = self.scrollback.clone();
            all.extend(self.screen_lines());
            all
        }
    }
}

#[cfg(test)]
mod tests {
    use super::vterm::VirtualTerminal;
    use super::*;

    fn row(s: &str) -> EncodedRow {
        EncodedRow {
            ansi: s.to_string(),
            width: crate::tui::style::str_display_width(s),
        }
    }

    #[test]
    fn differential_redraw_skips_unchanged_lines_and_clears_shrunk_tail() {
        let mut sink = BufferSink::new(60, 12);
        let mut renderer = InlineRenderer::new();
        let mut vt = VirtualTerminal::new(60, 12);

        // Frame 1: 4-row viewport
        renderer
            .render_frame(
                &mut sink,
                "s1",
                0,
                true,
                false,
                false,
                |_, _| Vec::new(),
                |_, _, _| ViewportFrame {
                    rows: vec![row("line0"), row("line1"), row("> hi"), row("status0")],
                    cursor: ViewportCursor {
                        row: 2,
                        col: 4,
                        visible: true,
                    },
                },
            )
            .unwrap();
        let f1 = sink.take_output();
        assert!(f1.starts_with(SYNC_START) && f1.ends_with(SYNC_END));
        vt.feed(&f1);
        assert_eq!(vt.sync_depth, 0);
        assert_eq!(vt.cursor_up_overflows, 0);
        assert_eq!((vt.cursor_x, vt.cursor_y), (4, 2));

        // Frame 2: only row 3 (status) changes -> rows 0,1,2 MUST NOT be rewritten!
        renderer
            .render_frame(
                &mut sink,
                "s1",
                0,
                true,
                false,
                false,
                |_, _| Vec::new(),
                |_, _, _| ViewportFrame {
                    rows: vec![row("line0"), row("line1"), row("> hi"), row("status1")],
                    cursor: ViewportCursor {
                        row: 2,
                        col: 4,
                        visible: true,
                    },
                },
            )
            .unwrap();
        let f2 = sink.take_output();
        assert!(!f2.contains("line0"));
        assert!(!f2.contains("line1"));
        assert!(!f2.contains("> hi"));
        assert!(f2.contains("status1"));
        vt.feed(&f2);
        assert_eq!(vt.sync_depth, 0);
        assert_eq!(vt.cursor_up_overflows, 0);
        assert_eq!((vt.cursor_x, vt.cursor_y), (4, 2));
        let lines = vt.screen_lines();
        assert_eq!(lines[0], "line0");
        assert_eq!(lines[1], "line1");
        assert_eq!(lines[2], "> hi");
        assert_eq!(lines[3], "status1");

        // Frame 3: no-op frame writes 0 bytes!
        renderer
            .render_frame(
                &mut sink,
                "s1",
                0,
                true,
                false,
                false,
                |_, _| Vec::new(),
                |_, _, _| ViewportFrame {
                    rows: vec![row("line0"), row("line1"), row("> hi"), row("status1")],
                    cursor: ViewportCursor {
                        row: 2,
                        col: 4,
                        visible: true,
                    },
                },
            )
            .unwrap();
        assert!(sink.take_output().is_empty());

        // Frame 4: viewport shrinks from 4 rows down to 2 rows -> trailing rows 2..4 MUST clear!
        renderer
            .render_frame(
                &mut sink,
                "s1",
                0,
                true,
                false,
                false,
                |_, _| Vec::new(),
                |_, _, _| ViewportFrame {
                    rows: vec![row("> hi"), row("status2")],
                    cursor: ViewportCursor {
                        row: 0,
                        col: 4,
                        visible: true,
                    },
                },
            )
            .unwrap();
        let f4 = sink.take_output();
        assert!(f4.contains("\x1b[J"), "expected ED clear on shrink: {f4:?}");
        vt.feed(&f4);
        assert_eq!(vt.sync_depth, 0);
        assert_eq!(vt.cursor_up_overflows, 0);
        let lines4 = vt.screen_lines();
        assert_eq!(lines4[0], "> hi");
        assert_eq!(lines4[1], "status2");
        assert_eq!(lines4[2], "");
        assert_eq!(lines4[3], "");
    }

    #[test]
    fn finalized_commits_emit_once_and_never_overflow_cursor_up() {
        let mut sink = BufferSink::new(50, 8);
        let mut renderer = InlineRenderer::new();
        let mut vt = VirtualTerminal::new(50, 8);

        // Initial viewport
        renderer
            .render_frame(
                &mut sink,
                "s1",
                0,
                true,
                false,
                false,
                |_, _| Vec::new(),
                |_, _, _| ViewportFrame {
                    rows: vec![row("⠋ Generating…"), row("> "), row("status")],
                    cursor: ViewportCursor {
                        row: 1,
                        col: 2,
                        visible: true,
                    },
                },
            )
            .unwrap();
        vt.feed(&sink.take_output());

        // Commit entry #1: spinner vanishes from scrollback, finalized text appears once
        renderer
            .render_frame(
                &mut sink,
                "s1",
                1,
                true,
                false,
                false,
                |start, end| {
                    assert_eq!((start, end), (0, 1));
                    vec!["◆ Assistant".into(), "  FINAL_REPLY_1".into(), String::new()]
                },
                |_, _, _| ViewportFrame {
                    rows: vec![row("> "), row("status")],
                    cursor: ViewportCursor {
                        row: 0,
                        col: 2,
                        visible: true,
                    },
                },
            )
            .unwrap();
        let c1 = sink.take_output();
        vt.feed(&c1);
        assert_eq!(vt.cursor_up_overflows, 0);

        // Next frame without new entries MUST NOT re-emit FINAL_REPLY_1
        renderer
            .render_frame(
                &mut sink,
                "s1",
                1,
                true,
                false,
                false,
                |_, _| panic!("should not re-render committed entries"),
                |_, _, _| ViewportFrame {
                    rows: vec![row("> hello"), row("status")],
                    cursor: ViewportCursor {
                        row: 0,
                        col: 7,
                        visible: true,
                    },
                },
            )
            .unwrap();
        let f_next = sink.take_output();
        assert!(!f_next.contains("FINAL_REPLY_1"));
        vt.feed(&f_next);

        let full = vt.full_history().join("\n");
        assert_eq!(full.matches("FINAL_REPLY_1").count(), 1, "history:\n{full}");
        assert!(!full.contains("⠋ Generating…"), "spinner leaked into scrollback:\n{full}");
    }

    #[test]
    fn viewport_growth_and_shrink_at_bottom_of_screen_has_zero_ghosts_or_overflows() {
        let mut sink = BufferSink::new(50, 10);
        let mut renderer = InlineRenderer::new();
        let mut vt = VirtualTerminal::new(50, 10);

        // Fill scrollback past screen height so viewport sits anchored at bottom margin
        renderer
            .render_frame(
                &mut sink,
                "s1",
                1,
                true,
                false,
                false,
                |_, _| (0..14).map(|i| format!("HISTORY_LINE_{i:02}")).collect(),
                |_, _, _| ViewportFrame {
                    rows: vec![row("--- Prompt ---"), row("> first"), row("status")],
                    cursor: ViewportCursor {
                        row: 1,
                        col: 7,
                        visible: true,
                    },
                },
            )
            .unwrap();
        vt.feed(&sink.take_output());
        assert_eq!(vt.cursor_up_overflows, 0);
        assert_eq!(vt.cursor_y, 8);
        assert_eq!(vt.cursor_x, 7);

        // Grow viewport at bottom margin from 3 -> 5 rows (must scroll cleanly via \r\n)
        renderer
            .render_frame(
                &mut sink,
                "s1",
                1,
                true,
                false,
                false,
                |_, _| panic!("should not re-emit history"),
                |_, _, _| ViewportFrame {
                    rows: vec![
                        row("--- Prompt ---"),
                        row("> first"),
                        row("  second"),
                        row("  third"),
                        row("status"),
                    ],
                    cursor: ViewportCursor {
                        row: 3,
                        col: 7,
                        visible: true,
                    },
                },
            )
            .unwrap();
        vt.feed(&sink.take_output());
        assert_eq!(vt.cursor_up_overflows, 0);
        assert_eq!(vt.sync_depth, 0);
        let screen = vt.screen_lines();
        assert_eq!(screen[5], "--- Prompt ---");
        assert_eq!(screen[6], "> first");
        assert_eq!(screen[7], "  second");
        assert_eq!(screen[8], "  third");
        assert_eq!(screen[9], "status");
        assert_eq!((vt.cursor_x, vt.cursor_y), (7, 8));

        // Shrink viewport from 5 -> 3 rows and verify no ghost lines remain below status
        renderer
            .render_frame(
                &mut sink,
                "s1",
                1,
                true,
                false,
                false,
                |_, _| panic!("should not re-emit history"),
                |_, _, _| ViewportFrame {
                    rows: vec![row("--- Prompt ---"), row("> "), row("status")],
                    cursor: ViewportCursor {
                        row: 1,
                        col: 2,
                        visible: true,
                    },
                },
            )
            .unwrap();
        vt.feed(&sink.take_output());
        assert_eq!(vt.cursor_up_overflows, 0);
        let screen2 = vt.screen_lines();
        assert_eq!(screen2[5], "--- Prompt ---");
        assert_eq!(screen2[6], ">");
        assert_eq!(screen2[7], "status");
        assert_eq!(screen2[8], "");
        assert_eq!(screen2[9], "");

        // Finish parks cursor cleanly on a new line below viewport with cursor visible
        renderer.finish(&mut sink).unwrap();
        vt.feed(&sink.take_output());
        assert!(vt.cursor_visible);
        assert_eq!(vt.cursor_x, 0);
        assert_eq!(vt.cursor_y, 8);
    }
}
