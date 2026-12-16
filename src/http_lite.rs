use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_HEADER_LINES: usize = 128;
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_TRAILER_BYTES: usize = 16 * 1024;
pub const MAX_TRAILER_LINES: usize = 64;
pub const DEFAULT_MAX_CONNECTIONS: usize = 64;
pub const DEFAULT_HEADER_TIMEOUT: Duration = Duration::from_secs(15);
pub const DEFAULT_BODY_TIMEOUT: Duration = Duration::from_secs(60);
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_SSE_KEEP_ALIVE: Duration = Duration::from_secs(15);

// ---------------------------------------------------------------------------
// Cancellation token with instant TCP socket shutdown
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct CancelToken {
    aborted: Arc<AtomicBool>,
    socket: Arc<Mutex<Option<TcpStream>>>,
    wake: Arc<(Mutex<bool>, Condvar)>,
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelToken {
    pub fn new() -> Self {
        Self::from_flag(Arc::new(AtomicBool::new(false)))
    }

    pub fn from_flag(aborted: Arc<AtomicBool>) -> Self {
        let already = aborted.load(Ordering::Acquire);
        Self {
            aborted,
            socket: Arc::new(Mutex::new(None)),
            wake: Arc::new((Mutex::new(already), Condvar::new())),
        }
    }

    pub fn aborted_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.aborted)
    }

    pub fn is_cancelled(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    pub fn cancel(&self) {
        self.aborted.store(true, Ordering::Release);
        if let Some(sock) = self.socket.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = sock.shutdown(Shutdown::Both);
        }
        let (lock, cv) = &*self.wake;
        let mut fired = lock.lock().unwrap_or_else(|e| e.into_inner());
        *fired = true;
        cv.notify_all();
    }

    pub fn attach_socket(&self, stream: &TcpStream) -> SocketCancelGuard {
        let cloned = stream.try_clone().ok();
        {
            let mut slot = self.socket.lock().unwrap_or_else(|e| e.into_inner());
            *slot = cloned;
        }
        if self.is_cancelled() {
            let _ = stream.shutdown(Shutdown::Both);
            if let Some(sock) = self.socket.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = sock.shutdown(Shutdown::Both);
            }
        }
        SocketCancelGuard {
            socket: Arc::clone(&self.socket),
        }
    }

    /// Sleep up to `dur`, waking immediately if `cancel()` is invoked. Returns `true` if cancelled.
    pub fn sleep_interruptible(&self, dur: Duration) -> bool {
        if self.is_cancelled() {
            return true;
        }
        let (lock, cv) = &*self.wake;
        let deadline = Instant::now() + dur;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*guard && !self.is_cancelled() {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, res) = cv.wait_timeout(guard, rem).unwrap_or_else(|e| e.into_inner());
            guard = next;
            if res.timed_out() {
                break;
            }
        }
        *guard || self.is_cancelled()
    }
}

pub struct SocketCancelGuard {
    socket: Arc<Mutex<Option<TcpStream>>>,
}

impl Drop for SocketCancelGuard {
    fn drop(&mut self) {
        *self.socket.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

// ---------------------------------------------------------------------------
// Async-signal-safe SIGINT / SIGTERM shutdown helper (Unix)
// ---------------------------------------------------------------------------

#[cfg(unix)]
static SIGNAL_WAKE_FD: AtomicI32 = AtomicI32::new(-1);
#[cfg(unix)]
static SIGNAL_RECEIVED: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
static SIGNAL_KIND: AtomicI32 = AtomicI32::new(0);

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(sig: libc::c_int) {
    SIGNAL_KIND.store(sig, Ordering::Relaxed);
    SIGNAL_RECEIVED.store(true, Ordering::SeqCst);
    let fd = SIGNAL_WAKE_FD.load(Ordering::Acquire);
    if fd >= 0 {
        let b: u8 = 1;
        unsafe {
            let _ = libc::write(fd, (&b as *const u8).cast::<libc::c_void>(), 1);
        }
    }
}

#[cfg(unix)]
pub struct SignalShutdownGuard {
    pipe_w: libc::c_int,
    old_int: libc::sigaction,
    old_term: libc::sigaction,
    watcher: Option<thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl SignalShutdownGuard {
    pub fn install(
        target: Arc<AtomicBool>,
        on_signal: Option<Box<dyn FnOnce(i32) + Send>>,
    ) -> io::Result<Self> {
        let mut fds = [0 as libc::c_int; 2];
        #[cfg(target_os = "linux")]
        let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
        #[cfg(not(target_os = "linux"))]
        let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        let (pipe_r, pipe_w) = (fds[0], fds[1]);
        unsafe {
            let wflags = libc::fcntl(pipe_w, libc::F_GETFL);
            if wflags >= 0 {
                libc::fcntl(pipe_w, libc::F_SETFL, wflags | libc::O_NONBLOCK);
            }
            #[cfg(not(target_os = "linux"))]
            {
                libc::fcntl(pipe_r, libc::F_SETFD, libc::FD_CLOEXEC);
                libc::fcntl(pipe_w, libc::F_SETFD, libc::FD_CLOEXEC);
            }
        }

        SIGNAL_RECEIVED.store(false, Ordering::SeqCst);
        SIGNAL_KIND.store(0, Ordering::SeqCst);
        SIGNAL_WAKE_FD.store(pipe_w, Ordering::Release);

        let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
        sa.sa_sigaction = handle_shutdown_signal as *const () as usize;
        sa.sa_flags = 0;
        unsafe {
            libc::sigemptyset(&mut sa.sa_mask);
        }
        let mut old_int: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut old_term: libc::sigaction = unsafe { std::mem::zeroed() };
        unsafe {
            if libc::sigaction(libc::SIGINT, &sa, &mut old_int) != 0 {
                let err = io::Error::last_os_error();
                SIGNAL_WAKE_FD.store(-1, Ordering::Release);
                libc::close(pipe_r);
                libc::close(pipe_w);
                return Err(err);
            }
            if libc::sigaction(libc::SIGTERM, &sa, &mut old_term) != 0 {
                let err = io::Error::last_os_error();
                libc::sigaction(libc::SIGINT, &old_int, std::ptr::null_mut());
                SIGNAL_WAKE_FD.store(-1, Ordering::Release);
                libc::close(pipe_r);
                libc::close(pipe_w);
                return Err(err);
            }
        }

        let watcher = thread::Builder::new()
            .name("chardx-signal-watch".to_string())
            .spawn(move || {
                let mut buf = [0u8; 16];
                loop {
                    let n = unsafe {
                        libc::read(pipe_r, buf.as_mut_ptr().cast::<libc::c_void>(), buf.len())
                    };
                    if n < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        break;
                    }
                    if n == 0 {
                        break;
                    }
                    if SIGNAL_RECEIVED.load(Ordering::Acquire) {
                        target.store(true, Ordering::Release);
                        if let Some(cb) = on_signal {
                            cb(SIGNAL_KIND.load(Ordering::Relaxed));
                        }
                        break;
                    }
                    // Sentinel byte written by Drop -> exit cleanly.
                    break;
                }
                unsafe {
                    libc::close(pipe_r);
                }
            })
            .ok();

        Ok(Self {
            pipe_w,
            old_int,
            old_term,
            watcher,
        })
    }
}

#[cfg(unix)]
impl Drop for SignalShutdownGuard {
    fn drop(&mut self) {
        unsafe {
            libc::sigaction(libc::SIGINT, &self.old_int, std::ptr::null_mut());
            libc::sigaction(libc::SIGTERM, &self.old_term, std::ptr::null_mut());
        }
        SIGNAL_WAKE_FD.store(-1, Ordering::Release);
        unsafe {
            let b: u8 = 0;
            let _ = libc::write(self.pipe_w, (&b as *const u8).cast::<libc::c_void>(), 1);
        }
        if let Some(h) = self.watcher.take() {
            let _ = h.join();
        }
        unsafe {
            libc::close(self.pipe_w);
        }
    }
}

// ---------------------------------------------------------------------------
// Percent-decoding & URL parsing
// ---------------------------------------------------------------------------

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn percent_decode_bytes(raw: &str, plus_as_space: bool) -> Result<Vec<u8>, String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err("truncated percent-encoding".to_string());
                }
                let hi = hex_val(bytes[i + 1])
                    .ok_or_else(|| "invalid hex digit in percent-encoding".to_string())?;
                let lo = hex_val(bytes[i + 2])
                    .ok_or_else(|| "invalid hex digit in percent-encoding".to_string())?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b'+' if plus_as_space => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Ok(out)
}

pub fn percent_decode_segment(raw: &str) -> Result<String, String> {
    let bytes = percent_decode_bytes(raw, false)?;
    String::from_utf8(bytes).map_err(|_| "invalid UTF-8 in percent-encoded path segment".to_string())
}

pub fn parse_query_string(raw: &str) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    if raw.is_empty() {
        return Ok(map);
    }
    for pair in raw.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (rk, rv) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        let k = String::from_utf8(percent_decode_bytes(rk, true)?)
            .map_err(|_| "invalid UTF-8 in query key".to_string())?;
        let v = String::from_utf8(percent_decode_bytes(rv, true)?)
            .map_err(|_| "invalid UTF-8 in query value".to_string())?;
        map.insert(k, v);
    }
    Ok(map)
}

#[derive(Debug, Clone)]
pub struct ParsedUrl {
    pub base_url: String,
    pub connect_addr: String,
    pub host_header: String,
    pub base_path: String,
}

impl ParsedUrl {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim().trim_end_matches('/').to_string();
        let Some(rest) = trimmed.strip_prefix("http://") else {
            return Err(format!(
                "Unsupported daemon URL scheme in '{trimmed}' (expected http://)"
            ));
        };
        if rest.is_empty() || rest.bytes().any(|b| b <= 0x20 || b == 0x7f) {
            return Err(format!("Invalid daemon URL '{trimmed}'"));
        }
        let split_idx = rest.find(['/', '?']).unwrap_or(rest.len());
        let authority = &rest[..split_idx];
        let tail = &rest[split_idx..];
        let path_part = tail.split_once('?').map(|(p, _)| p).unwrap_or(tail);
        if authority.is_empty() || authority.contains('@') {
            return Err(format!("Daemon URL missing host: '{trimmed}'"));
        }

        let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
            let Some(close) = after_bracket.find(']') else {
                return Err(format!("Invalid IPv6 host in daemon URL '{trimmed}'"));
            };
            let ipv6 = &after_bracket[..close];
            if ipv6.is_empty() {
                return Err(format!("Daemon URL missing host: '{trimmed}'"));
            }
            let rem = &after_bracket[close + 1..];
            let port = if rem.is_empty() {
                80u16
            } else if let Some(pstr) = rem.strip_prefix(':') {
                pstr.parse::<u16>()
                    .map_err(|_| format!("Invalid port in daemon URL '{trimmed}'"))?
            } else {
                return Err(format!("Invalid authority in daemon URL '{trimmed}'"));
            };
            (format!("[{ipv6}]"), port)
        } else if let Some((h, pstr)) = authority.rsplit_once(':') {
            if h.is_empty() {
                return Err(format!("Daemon URL missing host: '{trimmed}'"));
            }
            let port = pstr
                .parse::<u16>()
                .map_err(|_| format!("Invalid port in daemon URL '{trimmed}'"))?;
            (h.to_string(), port)
        } else {
            (authority.to_string(), 80u16)
        };

        let connect_addr = format!("{host}:{port}");
        let host_header = authority.to_string();
        let base_path = path_part.trim_end_matches('/').to_string();

        Ok(Self {
            base_url: trimmed,
            connect_addr,
            host_header,
            base_path,
        })
    }
}

// ---------------------------------------------------------------------------
// HTTP/1.1 framing primitives
// ---------------------------------------------------------------------------

fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn is_valid_header_value(val: &str) -> bool {
    !val.bytes()
        .any(|b| (b < 0x20 && b != b'\t') || b == 0x7f)
}

pub fn reason_phrase(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        304 => "Not Modified",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        417 => "Expectation Failed",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        507 => "Insufficient Storage",
        _ => "Unknown",
    }
}

fn json_error_response(status: u16, msg: impl Into<String>, code: &'static str) -> HttpResponse {
    let err_type = if status < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    HttpResponse::json(
        status,
        &json!({
            "error": {
                "message": msg.into(),
                "type": err_type,
                "code": code,
            }
        }),
    )
}

#[derive(Debug)]
enum ParseError {
    CleanEof,
    Timeout,
    Http(u16, String, &'static str),
}

impl ParseError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self::Http(400, msg.into(), "invalid_request_error")
    }

    fn payload_too_large(msg: impl Into<String>) -> Self {
        Self::Http(413, msg.into(), "payload_too_large")
    }

    fn headers_too_large(msg: impl Into<String>) -> Self {
        Self::Http(431, msg.into(), "request_header_fields_too_large")
    }
}

struct ConnBuf {
    stream: TcpStream,
    buf: Vec<u8>,
    pos: usize,
}

impl ConnBuf {
    fn new(stream: TcpStream) -> Self {
        Self {
            stream,
            buf: Vec::with_capacity(4096),
            pos: 0,
        }
    }

    fn buffered(&self) -> &[u8] {
        &self.buf[self.pos..]
    }

    fn consume(&mut self, n: usize) {
        self.pos += n;
        if self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        } else if self.pos >= 8192 && self.pos * 2 >= self.buf.len() {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
    }

    fn read_more(&mut self, deadline: Option<Instant>) -> io::Result<usize> {
        if let Some(dl) = deadline {
            let Some(rem) = dl.checked_duration_since(Instant::now()) else {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "read deadline exceeded"));
            };
            let _ = self.stream.set_read_timeout(Some(rem));
        }
        let mut tmp = [0u8; 8192];
        loop {
            match self.stream.read(&mut tmp) {
                Ok(n) => {
                    if n > 0 {
                        self.buf.extend_from_slice(&tmp[..n]);
                    }
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn find_header_end(&self) -> Option<usize> {
        let data = self.buffered();
        data.windows(4).position(|w| w == b"\r\n\r\n")
    }

    fn read_header_block(
        &mut self,
        max_bytes: usize,
        deadline: Option<Instant>,
    ) -> Result<Vec<u8>, ParseError> {
        loop {
            if let Some(end) = self.find_header_end() {
                if end + 4 > max_bytes {
                    return Err(ParseError::headers_too_large(format!(
                        "HTTP header block exceeds {max_bytes} byte limit"
                    )));
                }
                let block = self.buffered()[..end].to_vec();
                self.consume(end + 4);
                return Ok(block);
            }
            if self.buffered().len() > max_bytes {
                return Err(ParseError::headers_too_large(format!(
                    "HTTP header block exceeds {max_bytes} byte limit"
                )));
            }
            match self.read_more(deadline) {
                Ok(0) => {
                    if self.buffered().is_empty() {
                        return Err(ParseError::CleanEof);
                    }
                    return Err(ParseError::bad_request(
                        "Unexpected EOF while reading HTTP headers",
                    ));
                }
                Ok(_) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    return Err(ParseError::Timeout);
                }
                Err(e) => {
                    return Err(ParseError::bad_request(format!("Socket read error: {e}")));
                }
            }
        }
    }

    fn read_line_crlf(
        &mut self,
        max_len: usize,
        deadline: Option<Instant>,
    ) -> Result<Vec<u8>, ParseError> {
        loop {
            if let Some(idx) = self.buffered().windows(2).position(|w| w == b"\r\n") {
                if idx + 2 > max_len {
                    return Err(ParseError::bad_request("HTTP line exceeds maximum length"));
                }
                let line = self.buffered()[..idx].to_vec();
                self.consume(idx + 2);
                return Ok(line);
            }
            if self.buffered().len() > max_len {
                return Err(ParseError::bad_request("HTTP line exceeds maximum length"));
            }
            match self.read_more(deadline) {
                Ok(0) => {
                    return Err(ParseError::bad_request(
                        "Unexpected EOF while reading HTTP line",
                    ));
                }
                Ok(_) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    return Err(ParseError::Timeout);
                }
                Err(e) => {
                    return Err(ParseError::bad_request(format!("Socket read error: {e}")));
                }
            }
        }
    }

    fn read_exact_vec(
        &mut self,
        dst: &mut Vec<u8>,
        mut needed: usize,
        deadline: Option<Instant>,
    ) -> Result<(), ParseError> {
        dst.reserve(needed.min(1024 * 1024));
        while needed > 0 {
            let avail = self.buffered().len();
            if avail > 0 {
                let take = avail.min(needed);
                dst.extend_from_slice(&self.buffered()[..take]);
                self.consume(take);
                needed -= take;
                continue;
            }
            match self.read_more(deadline) {
                Ok(0) => {
                    return Err(ParseError::bad_request(
                        "Unexpected EOF while reading HTTP body",
                    ));
                }
                Ok(_) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    return Err(ParseError::Timeout);
                }
                Err(e) => {
                    return Err(ParseError::bad_request(format!("Socket read error: {e}")));
                }
            }
        }
        Ok(())
    }

    fn expect_crlf(&mut self, deadline: Option<Instant>) -> Result<(), ParseError> {
        while self.buffered().len() < 2 {
            match self.read_more(deadline) {
                Ok(0) => {
                    return Err(ParseError::bad_request(
                        "Unexpected EOF expecting CRLF after chunk",
                    ));
                }
                Ok(_) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    return Err(ParseError::Timeout);
                }
                Err(e) => {
                    return Err(ParseError::bad_request(format!("Socket read error: {e}")));
                }
            }
        }
        if &self.buffered()[..2] != b"\r\n" {
            return Err(ParseError::bad_request("Missing CRLF after chunk payload"));
        }
        self.consume(2);
        Ok(())
    }

    fn read_some(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let avail = self.buffered().len();
        if avail > 0 {
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&self.buffered()[..take]);
            self.consume(take);
            return Ok(take);
        }
        loop {
            match self.stream.read(dst) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }
}

fn parse_header_lines(
    raw_lines: &[&[u8]],
    max_lines: usize,
) -> Result<Vec<(String, String)>, ParseError> {
    if raw_lines.len() > max_lines {
        return Err(ParseError::headers_too_large(format!(
            "Too many HTTP headers (limit {max_lines})"
        )));
    }
    let mut headers = Vec::with_capacity(raw_lines.len());
    for &line in raw_lines {
        if line.is_empty() {
            return Err(ParseError::bad_request("Empty header line"));
        }
        if line[0] == b' ' || line[0] == b'\t' {
            return Err(ParseError::bad_request("Obsolete header line folding is not allowed"));
        }
        if line.contains(&b'\r') || line.contains(&b'\n') || line.contains(&0) {
            return Err(ParseError::bad_request("Invalid control character in header"));
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            return Err(ParseError::bad_request("Malformed HTTP header (missing ':')"));
        };
        let name_bytes = &line[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_tchar(b)) {
            return Err(ParseError::bad_request("Invalid HTTP header name"));
        }
        let val_str = std::str::from_utf8(&line[colon + 1..])
            .map_err(|_| ParseError::bad_request("Non-UTF-8 HTTP header value"))?;
        let trimmed = val_str.trim_matches(|c| c == ' ' || c == '\t');
        if !is_valid_header_value(trimmed) {
            return Err(ParseError::bad_request("Invalid control character in header value"));
        }
        let name = std::str::from_utf8(name_bytes)
            .unwrap()
            .to_ascii_lowercase();
        headers.push((name, trimmed.to_string()));
    }
    Ok(headers)
}

fn parse_content_length_headers(headers: &[(String, String)]) -> Result<Option<usize>, ParseError> {
    let mut resolved: Option<usize> = None;
    for (k, v) in headers {
        if k != "content-length" {
            continue;
        }
        if v.is_empty() {
            return Err(ParseError::bad_request("Empty Content-Length header"));
        }
        for part in v.split(',') {
            let digits = part.trim_matches(|c| c == ' ' || c == '\t');
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ParseError::bad_request(format!(
                    "Invalid Content-Length value '{digits}'"
                )));
            }
            let parsed = digits
                .parse::<usize>()
                .map_err(|_| ParseError::bad_request("Content-Length overflow"))?;
            if let Some(prev) = resolved
                && prev != parsed
            {
                return Err(ParseError::bad_request(
                    "Conflicting duplicate Content-Length headers",
                ));
            }
            resolved = Some(parsed);
        }
    }
    Ok(resolved)
}

fn parse_transfer_encoding_headers(headers: &[(String, String)]) -> Result<Option<bool>, ParseError> {
    let mut codings: Vec<String> = Vec::new();
    for (k, v) in headers {
        if k != "transfer-encoding" {
            continue;
        }
        for part in v.split(',') {
            let c = part.trim_matches(|ch| ch == ' ' || ch == '\t').to_ascii_lowercase();
            if !c.is_empty() {
                codings.push(c);
            }
        }
    }
    if codings.is_empty() {
        // Check if header existed with empty value
        if headers.iter().any(|(k, _)| k == "transfer-encoding") {
            return Err(ParseError::bad_request("Empty Transfer-Encoding header"));
        }
        return Ok(None);
    }
    if codings.len() == 1 && codings[0] == "chunked" {
        Ok(Some(true))
    } else {
        Err(ParseError::bad_request(format!(
            "Unsupported or malformed Transfer-Encoding: {}",
            codings.join(", ")
        )))
    }
}

fn parse_chunk_size_line(line: &[u8]) -> Result<usize, ParseError> {
    if line.is_empty() || line.contains(&b'\r') || line.contains(&b'\n') || line.contains(&0) {
        return Err(ParseError::bad_request("Malformed chunk size line"));
    }
    let size_part = match line.iter().position(|&b| b == b';') {
        Some(idx) => {
            // Optional BWS before ';' is permitted; validate extension contains no controls.
            let ext = &line[idx + 1..];
            if ext.iter().any(|&b| (b < 0x20 && b != b'\t') || b == 0x7f) {
                return Err(ParseError::bad_request("Invalid control character in chunk extension"));
            }
            let mut end = idx;
            while end > 0 && (line[end - 1] == b' ' || line[end - 1] == b'\t') {
                end -= 1;
            }
            &line[..end]
        }
        None => line,
    };
    if size_part.is_empty() || size_part.len() > 16 || !size_part.iter().all(|b| b.is_ascii_hexdigit()) {
        return Err(ParseError::bad_request("Invalid chunk size hex value"));
    }
    let s = std::str::from_utf8(size_part).unwrap();
    usize::from_str_radix(s, 16).map_err(|_| ParseError::bad_request("Chunk size overflow"))
}

fn read_chunked_trailers(conn: &mut ConnBuf, deadline: Option<Instant>) -> Result<(), ParseError> {
    let mut total_bytes = 0usize;
    let mut lines = 0usize;
    loop {
        let line = conn.read_line_crlf(MAX_TRAILER_BYTES, deadline)?;
        if line.is_empty() {
            return Ok(());
        }
        lines += 1;
        total_bytes += line.len() + 2;
        if lines > MAX_TRAILER_LINES || total_bytes > MAX_TRAILER_BYTES {
            return Err(ParseError::bad_request("Chunked trailers exceed limit"));
        }
        // Validate syntax of trailer line
        let _ = parse_header_lines(&[line.as_slice()], 1)?;
    }
}

fn read_chunked_body_all(
    conn: &mut ConnBuf,
    max_body_bytes: usize,
    deadline: Option<Instant>,
) -> Result<Vec<u8>, ParseError> {
    let mut body = Vec::new();
    loop {
        let size_line = conn.read_line_crlf(4096, deadline)?;
        let chunk_size = parse_chunk_size_line(&size_line)?;
        if chunk_size == 0 {
            read_chunked_trailers(conn, deadline)?;
            return Ok(body);
        }
        let next_len = body
            .len()
            .checked_add(chunk_size)
            .ok_or_else(|| ParseError::payload_too_large("Request body exceeds maximum size"))?;
        if next_len > max_body_bytes {
            return Err(ParseError::payload_too_large(format!(
                "Request body exceeds {max_body_bytes} byte limit"
            )));
        }
        conn.read_exact_vec(&mut body, chunk_size, deadline)?;
        conn.expect_crlf(deadline)?;
    }
}

// ---------------------------------------------------------------------------
// HTTP/1.1 Server
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub raw_path: String,
    pub query: HashMap<String, String>,
    pub version: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k == &lower)
            .map(|(_, v)| v.as_str())
    }

    pub fn path_segments(&self) -> Vec<&str> {
        self.raw_path
            .strip_prefix('/')
            .unwrap_or(&self.raw_path)
            .split('/')
            .filter(|s| !s.is_empty())
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

impl SseEvent {
    pub fn named(event: impl Into<String>, data: impl Into<String>) -> Self {
        Self {
            event: Some(event.into()),
            data: data.into(),
        }
    }

    pub fn data_only(data: impl Into<String>) -> Self {
        Self {
            event: None,
            data: data.into(),
        }
    }
}

pub enum SseItem {
    Event(SseEvent),
    PreStreamError(HttpResponse),
}

pub struct SseResponse {
    pub rx: mpsc::Receiver<SseItem>,
    pub cancel: Arc<AtomicBool>,
    pub on_cancel: Option<Box<dyn FnOnce() + Send>>,
    pub keep_alive: Duration,
    pub cancel_on_shutdown: bool,
}

pub enum HttpResponse {
    Static {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    },
    Sse(SseResponse),
}

impl HttpResponse {
    pub fn json(status: u16, value: &Value) -> Self {
        let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
        Self::Static {
            status,
            headers: vec![("Content-Type".to_string(), "application/json".to_string())],
            body,
        }
    }

    pub fn empty(status: u16) -> Self {
        Self::Static {
            status,
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        if let Self::Static { headers, .. } = &mut self {
            headers.push((name.into(), value.into()));
        }
        self
    }
}

pub type HttpHandler = Arc<dyn Fn(HttpRequest) -> HttpResponse + Send + Sync>;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub max_connections: usize,
    pub max_header_bytes: usize,
    pub max_header_lines: usize,
    pub max_body_bytes: usize,
    pub header_timeout: Duration,
    pub body_timeout: Duration,
    pub write_timeout: Duration,
    pub sse_keep_alive: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_header_bytes: MAX_HEADER_BYTES,
            max_header_lines: MAX_HEADER_LINES,
            max_body_bytes: MAX_BODY_BYTES,
            header_timeout: DEFAULT_HEADER_TIMEOUT,
            body_timeout: DEFAULT_BODY_TIMEOUT,
            write_timeout: DEFAULT_WRITE_TIMEOUT,
            sse_keep_alive: DEFAULT_SSE_KEEP_ALIVE,
        }
    }
}

struct ActiveConnGuard(Arc<AtomicUsize>);

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_conn_slot(counter: &Arc<AtomicUsize>, limit: usize) -> Option<ActiveConnGuard> {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        if cur >= limit {
            return None;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(ActiveConnGuard(Arc::clone(counter))),
            Err(next) => cur = next,
        }
    }
}

#[cfg(unix)]
pub fn is_peer_closed(stream: &TcpStream) -> bool {
    use std::os::unix::io::AsRawFd;
    let fd = stream.as_raw_fd();
    #[cfg(target_os = "linux")]
    let events = libc::POLLIN | libc::POLLRDHUP;
    #[cfg(not(target_os = "linux"))]
    let events = libc::POLLIN;

    let mut pfd = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
    if rc <= 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    if (pfd.revents & (libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0 {
        return true;
    }
    #[cfg(not(target_os = "linux"))]
    if (pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0 {
        return true;
    }
    if (pfd.revents & libc::POLLIN) != 0 {
        let mut b = 0u8;
        let n = unsafe {
            libc::recv(
                fd,
                (&mut b as *mut u8).cast::<libc::c_void>(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if n == 0 {
            return true;
        }
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::WouldBlock && err.kind() != io::ErrorKind::Interrupted {
                return true;
            }
        }
    }
    false
}

#[cfg(not(unix))]
pub fn is_peer_closed(_stream: &TcpStream) -> bool {
    false
}

#[cfg(unix)]
fn poll_listener_readable(listener: &TcpListener, timeout_ms: i32) -> io::Result<bool> {
    use std::os::unix::io::AsRawFd;
    let mut pfd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if rc < 0 {
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(err);
    }
    Ok(rc > 0 && (pfd.revents & libc::POLLIN) != 0)
}

#[cfg(not(unix))]
fn poll_listener_readable(_listener: &TcpListener, timeout_ms: i32) -> io::Result<bool> {
    thread::sleep(Duration::from_millis(timeout_ms.max(1) as u64));
    Ok(true)
}

fn parse_request_target(target: &str) -> Result<(String, HashMap<String, String>), ParseError> {
    if target.is_empty()
        || target.bytes().any(|b| b <= 0x20 || b == 0x7f)
        || target.contains('#')
    {
        return Err(ParseError::bad_request("Malformed request target"));
    }
    let origin_target = if let Some(rest) = target.strip_prefix("http://") {
        let idx = rest.find(['/', '?']).unwrap_or(rest.len());
        let tail = &rest[idx..];
        if tail.is_empty() || tail.starts_with('?') {
            // Absolute-form with empty path defaults to "/"
            let mut s = String::with_capacity(1 + tail.len());
            s.push('/');
            s.push_str(tail);
            return split_origin_target(&s);
        }
        tail
    } else if target.starts_with('/') {
        target
    } else {
        return Err(ParseError::bad_request(
            "Request target must be origin-form starting with '/'",
        ));
    };
    split_origin_target(origin_target)
}

fn split_origin_target(target: &str) -> Result<(String, HashMap<String, String>), ParseError> {
    let (raw_path, raw_query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    let query = parse_query_string(raw_query)
        .map_err(|e| ParseError::bad_request(format!("Invalid query string: {e}")))?;
    Ok((raw_path.to_string(), query))
}

fn read_http_request(conn: &mut ConnBuf, cfg: &ServerConfig) -> Result<HttpRequest, ParseError> {
    let header_deadline = Some(Instant::now() + cfg.header_timeout);
    let block = conn.read_header_block(cfg.max_header_bytes, header_deadline)?;

    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    while start <= block.len() {
        let rel = block[start..].windows(2).position(|w| w == b"\r\n");
        let end = match rel {
            Some(r) => start + r,
            None => block.len(),
        };
        lines.push(&block[start..end]);
        match rel {
            Some(r) => start = start + r + 2,
            None => break,
        }
    }
    if lines.is_empty() || lines[0].is_empty() {
        return Err(ParseError::bad_request("Empty HTTP request line"));
    }

    let req_line = std::str::from_utf8(lines[0])
        .map_err(|_| ParseError::bad_request("Non-UTF-8 HTTP request line"))?;
    if req_line.contains('\r') || req_line.contains('\n') || req_line.contains('\0') {
        return Err(ParseError::bad_request("Invalid control char in request line"));
    }
    let mut parts = req_line.split(' ');
    let method = parts
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(is_tchar))
        .ok_or_else(|| ParseError::bad_request("Malformed HTTP method"))?;
    let target = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ParseError::bad_request("Missing HTTP request target"))?;
    let version = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ParseError::bad_request("Missing HTTP version"))?;
    if parts.next().is_some() {
        return Err(ParseError::bad_request("Extra tokens in HTTP request line"));
    }
    match version {
        "HTTP/1.1" | "HTTP/1.0" => {}
        v if v.starts_with("HTTP/") => {
            return Err(ParseError::Http(
                505,
                format!("Unsupported HTTP version '{v}'"),
                "http_version_not_supported",
            ));
        }
        _ => return Err(ParseError::bad_request("Malformed HTTP version")),
    }

    let (raw_path, query) = parse_request_target(target)?;
    let headers = parse_header_lines(&lines[1..], cfg.max_header_lines)?;

    // RFC 9112 §3.2: HTTP/1.1 requires exactly one Host header.
    let host_count = headers.iter().filter(|(k, _)| k == "host").count();
    if version == "HTTP/1.1" && host_count != 1 {
        return Err(ParseError::bad_request(
            "HTTP/1.1 request must contain exactly one Host header",
        ));
    }

    // Validate Transfer-Encoding vs Content-Length (anti-smuggling)
    let te_chunked = parse_transfer_encoding_headers(&headers)?;
    let content_length = parse_content_length_headers(&headers)?;
    if te_chunked.is_some() && content_length.is_some() {
        return Err(ParseError::bad_request(
            "Conflicting Transfer-Encoding and Content-Length headers",
        ));
    }
    if let Some(len) = content_length
        && len > cfg.max_body_bytes
    {
        return Err(ParseError::payload_too_large(format!(
            "Request body ({len} bytes) exceeds {} byte limit",
            cfg.max_body_bytes
        )));
    }

    // Validate Expect header before sending 100 Continue
    let mut expect_100 = false;
    for (k, v) in &headers {
        if k == "expect" {
            if v.eq_ignore_ascii_case("100-continue") {
                expect_100 = true;
            } else {
                return Err(ParseError::Http(
                    417,
                    format!("Unsupported Expect header '{v}'"),
                    "expectation_failed",
                ));
            }
        }
    }

    let needs_body_read = te_chunked == Some(true) || content_length.unwrap_or(0) > 0;
    if expect_100 && version == "HTTP/1.1" && (needs_body_read || content_length.is_some()) {
        let _ = conn.stream.set_write_timeout(Some(cfg.write_timeout));
        conn.stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .and_then(|()| conn.stream.flush())
            .map_err(|e| ParseError::bad_request(format!("Failed to write 100 Continue: {e}")))?;
    }

    let body_deadline = Some(Instant::now() + cfg.body_timeout);
    let body = if te_chunked == Some(true) {
        read_chunked_body_all(conn, cfg.max_body_bytes, body_deadline)?
    } else if let Some(len) = content_length {
        if len == 0 {
            Vec::new()
        } else {
            let mut buf = Vec::new();
            conn.read_exact_vec(&mut buf, len, body_deadline)?;
            buf
        }
    } else {
        Vec::new()
    };

    Ok(HttpRequest {
        method: method.to_string(),
        raw_path,
        query,
        version: version.to_string(),
        headers,
        body,
    })
}

fn write_static_response(
    stream: &mut TcpStream,
    req_method: &str,
    status: u16,
    headers: &[(String, String)],
    body: &[u8],
    write_timeout: Duration,
) -> io::Result<()> {
    let _ = stream.set_write_timeout(Some(write_timeout));
    let mut head = String::with_capacity(256);
    head.push_str(&format!("HTTP/1.1 {status} {}\r\n", reason_phrase(status)));
    let mut has_cl = false;
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("content-length") {
            has_cl = true;
        } else if k.eq_ignore_ascii_case("connection") {
            continue;
        }
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    if !has_cl {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("Connection: close\r\n\r\n");

    stream.write_all(head.as_bytes())?;
    if req_method != "HEAD" && !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn write_chunked_bytes(stream: &mut TcpStream, payload: &[u8]) -> io::Result<()> {
    if payload.is_empty() {
        return Ok(());
    }
    let prefix = format!("{:x}\r\n", payload.len());
    stream.write_all(prefix.as_bytes())?;
    stream.write_all(payload)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn format_sse_frame(ev: &SseEvent) -> Vec<u8> {
    let mut out = String::with_capacity(ev.data.len() + 32);
    if let Some(name) = &ev.event
        && !name.is_empty()
    {
        out.push_str("event: ");
        for ch in name.chars() {
            if ch != '\r' && ch != '\n' {
                out.push(ch);
            }
        }
        out.push('\n');
    }
    for line in ev.data.split('\n') {
        out.push_str("data: ");
        out.push_str(line.trim_end_matches('\r'));
        out.push('\n');
    }
    out.push('\n');
    out.into_bytes()
}

fn fire_sse_cancel(cancel: &AtomicBool, on_cancel: &mut Option<Box<dyn FnOnce() + Send>>) {
    cancel.store(true, Ordering::Release);
    if let Some(cb) = on_cancel.take() {
        cb();
    }
}

fn write_sse_response(
    stream: &mut TcpStream,
    req_method: &str,
    mut sse: SseResponse,
    shutdown: &AtomicBool,
    cfg: &ServerConfig,
) {
    let _ = stream.set_write_timeout(Some(cfg.write_timeout));

    // Phase 1: wait for first item before committing 200 text/event-stream headers so
    // pre-flight errors (400 / 404 / 507) return proper HTTP JSON error responses.
    let first_ev = loop {
        if sse.cancel_on_shutdown && shutdown.load(Ordering::Acquire) {
            fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
            return;
        }
        match sse.rx.recv_timeout(Duration::from_millis(100)) {
            Ok(SseItem::PreStreamError(HttpResponse::Static {
                status,
                headers,
                body,
            })) => {
                let _ =
                    write_static_response(stream, req_method, status, &headers, &body, cfg.write_timeout);
                return;
            }
            Ok(SseItem::PreStreamError(HttpResponse::Sse(_))) => {
                let HttpResponse::Static {
                    status,
                    headers,
                    body,
                } = json_error_response(500, "Invalid nested SSE error", "internal_error")
                else {
                    return;
                };
                let _ =
                    write_static_response(stream, req_method, status, &headers, &body, cfg.write_timeout);
                return;
            }
            Ok(SseItem::Event(ev)) => break ev,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if is_peer_closed(stream) {
                    fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
                    return;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let HttpResponse::Static {
                    status,
                    headers,
                    body,
                } = json_error_response(500, "Response stream ended unexpectedly", "internal_error")
                else {
                    return;
                };
                let _ =
                    write_static_response(stream, req_method, status, &headers, &body, cfg.write_timeout);
                return;
            }
        }
    };

    // Commit HTTP 200 SSE headers
    let sse_head = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream; charset=utf-8\r\n",
        "Cache-Control: no-cache\r\n",
        "Connection: close\r\n",
        "Transfer-Encoding: chunked\r\n",
        "\r\n",
    );
    if stream.write_all(sse_head.as_bytes()).is_err() || stream.flush().is_err() {
        fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
        return;
    }
    if req_method == "HEAD" {
        fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
        return;
    }

    let first_bytes = format_sse_frame(&first_ev);
    if write_chunked_bytes(stream, &first_bytes).is_err() {
        fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
        return;
    }
    let mut last_write = Instant::now();
    let keep_alive = if sse.keep_alive.is_zero() {
        cfg.sse_keep_alive
    } else {
        sse.keep_alive
    };

    loop {
        if sse.cancel_on_shutdown && shutdown.load(Ordering::Acquire) {
            fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
            break;
        }
        match sse.rx.recv_timeout(Duration::from_millis(100)) {
            Ok(SseItem::Event(ev)) => {
                let bytes = format_sse_frame(&ev);
                if write_chunked_bytes(stream, &bytes).is_err() {
                    fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
                    return;
                }
                last_write = Instant::now();
            }
            Ok(SseItem::PreStreamError(HttpResponse::Static { body, .. })) => {
                let ev = SseEvent::named("error", String::from_utf8_lossy(&body).into_owned());
                let bytes = format_sse_frame(&ev);
                if write_chunked_bytes(stream, &bytes).is_err() {
                    fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
                    return;
                }
                last_write = Instant::now();
            }
            Ok(SseItem::PreStreamError(HttpResponse::Sse(_))) => {}
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if is_peer_closed(stream) {
                    fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
                    return;
                }
                if last_write.elapsed() >= keep_alive {
                    if write_chunked_bytes(stream, b": keep-alive\n\n").is_err() {
                        fire_sse_cancel(&sse.cancel, &mut sse.on_cancel);
                        return;
                    }
                    last_write = Instant::now();
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let _ = stream.write_all(b"0\r\n\r\n").and_then(|()| stream.flush());
                return;
            }
        }
    }
}

fn handle_connection(
    stream: TcpStream,
    handler: &HttpHandler,
    shutdown: &AtomicBool,
    cfg: &ServerConfig,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);

    let mut conn = ConnBuf::new(stream);
    let req = match read_http_request(&mut conn, cfg) {
        Ok(r) => r,
        Err(ParseError::CleanEof) => return,
        Err(ParseError::Timeout) => {
            let HttpResponse::Static {
                status,
                headers,
                body,
            } = json_error_response(408, "Request timed out", "request_timeout")
            else {
                return;
            };
            let _ = write_static_response(&mut conn.stream, "GET", status, &headers, &body, cfg.write_timeout);
            return;
        }
        Err(ParseError::Http(status, msg, code)) => {
            let HttpResponse::Static {
                status,
                headers,
                body,
            } = json_error_response(status, msg, code)
            else {
                return;
            };
            let _ = write_static_response(&mut conn.stream, "GET", status, &headers, &body, cfg.write_timeout);
            return;
        }
    };

    let req_method = req.method.clone();
    let mut stream = conn.stream;
    let resp = handler(req);
    match resp {
        HttpResponse::Static {
            status,
            headers,
            body,
        } => {
            let _ = write_static_response(&mut stream, &req_method, status, &headers, &body, cfg.write_timeout);
        }
        HttpResponse::Sse(sse) => {
            write_sse_response(&mut stream, &req_method, sse, shutdown, cfg);
        }
    }
}

fn send_503_busy(mut stream: TcpStream) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let HttpResponse::Static {
        status,
        headers,
        body,
    } = json_error_response(503, "Too many concurrent connections", "server_busy")
    else {
        return;
    };
    let _ = write_static_response(
        &mut stream,
        "GET",
        status,
        &headers,
        &body,
        Duration::from_millis(200),
    );
}

pub fn serve_blocking(
    listener: TcpListener,
    handler: HttpHandler,
    shutdown: Arc<AtomicBool>,
    cfg: ServerConfig,
) -> io::Result<()> {
    listener.set_nonblocking(true)?;
    let active = Arc::new(AtomicUsize::new(0));
    let max_conns = cfg.max_connections.max(1);
    let cfg = Arc::new(cfg);

    while !shutdown.load(Ordering::Acquire) {
        if !poll_listener_readable(&listener, 25)? {
            continue;
        }
        loop {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            match listener.accept() {
                Ok((stream, _peer)) => {
                    let Some(guard) = try_acquire_conn_slot(&active, max_conns) else {
                        send_503_busy(stream);
                        continue;
                    };
                    let h = Arc::clone(&handler);
                    let sh = Arc::clone(&shutdown);
                    let c = Arc::clone(&cfg);
                    let spawn_res = thread::Builder::new()
                        .name("chardx-http-conn".to_string())
                        .spawn(move || {
                            let _guard = guard;
                            handle_connection(stream, &h, &sh, &c);
                        });
                    if spawn_res.is_err() {
                        // Guard already dropped inside closure if moved, or dropped before move?
                        // If spawn returns Err, the closure (and guard) is dropped here.
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    log::warn!("HTTP accept error: {e}");
                    thread::sleep(Duration::from_millis(10));
                    break;
                }
            }
        }
    }

    // Brief grace wait for active connections (e.g. idle SSE streams cancelling on shutdown)
    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while active.load(Ordering::Acquire) > 0 && Instant::now() < wait_deadline {
        thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}

pub struct ServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<io::Result<()>>>,
}

impl ServerHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn stop(mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

pub fn spawn_server(
    listener: TcpListener,
    handler: HttpHandler,
    cfg: ServerConfig,
) -> io::Result<ServerHandle> {
    let addr = listener.local_addr()?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let sh = Arc::clone(&shutdown);
    let handle = thread::Builder::new()
        .name("chardx-http-accept".to_string())
        .spawn(move || serve_blocking(listener, handler, sh, cfg))?;
    Ok(ServerHandle {
        addr,
        shutdown,
        thread: Some(handle),
    })
}

// ---------------------------------------------------------------------------
// HTTP/1.1 Blocking & Streaming Client
// ---------------------------------------------------------------------------

pub struct ClientResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

pub struct StreamingClientResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: HttpBodyReader,
    _cancel_guard: Option<SocketCancelGuard>,
}

pub struct HttpBodyReader(HttpBodyReaderInner);

enum HttpBodyReaderInner {
    Empty,
    ContentLength {
        conn: ConnBuf,
        remaining: usize,
    },
    Chunked {
        conn: ConnBuf,
        chunk_remaining: usize,
        done: bool,
    },
    UntilEof {
        conn: ConnBuf,
    },
}

impl HttpBodyReader {
    fn is_empty(&self) -> bool {
        matches!(self.0, HttpBodyReaderInner::Empty)
    }

    fn set_read_timeout(&self, dur: Option<Duration>) {
        let _ = match &self.0 {
            HttpBodyReaderInner::Empty => Ok(()),
            HttpBodyReaderInner::ContentLength { conn, .. }
            | HttpBodyReaderInner::Chunked { conn, .. }
            | HttpBodyReaderInner::UntilEof { conn } => conn.stream.set_read_timeout(dur),
        };
    }

    pub fn read_all_capped(self, max_bytes: usize) -> io::Result<Vec<u8>> {
        self.read_all_capped_until(max_bytes, None)
    }

    pub fn read_all_capped_until(
        mut self,
        max_bytes: usize,
        deadline: Option<Instant>,
    ) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            if let Some(dl) = deadline {
                let Some(rem) = dl.checked_duration_since(Instant::now()) else {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "HTTP response read timed out",
                    ));
                };
                self.set_read_timeout(Some(rem));
            }
            let n = self.read(&mut buf)?;
            if n == 0 {
                return Ok(out);
            }
            if out.len().saturating_add(n) > max_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("HTTP response body exceeds {max_bytes} byte limit"),
                ));
            }
            out.extend_from_slice(&buf[..n]);
        }
    }
}

impl Read for HttpBodyReader {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        match &mut self.0 {
            HttpBodyReaderInner::Empty => Ok(0),
            HttpBodyReaderInner::ContentLength { conn, remaining } => {
                if *remaining == 0 {
                    return Ok(0);
                }
                let want = dst.len().min(*remaining);
                let n = conn.read_some(&mut dst[..want])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "Unexpected EOF before Content-Length completed",
                    ));
                }
                *remaining -= n;
                Ok(n)
            }
            HttpBodyReaderInner::UntilEof { conn } => conn.read_some(dst),
            HttpBodyReaderInner::Chunked {
                conn,
                chunk_remaining,
                done,
            } => {
                if *done {
                    return Ok(0);
                }
                while *chunk_remaining == 0 {
                    let line = conn
                        .read_line_crlf(4096, None)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?;
                    let sz = parse_chunk_size_line(&line)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?;
                    if sz == 0 {
                        read_chunked_trailers(conn, None).map_err(|e| {
                            io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}"))
                        })?;
                        *done = true;
                        return Ok(0);
                    }
                    *chunk_remaining = sz;
                }
                let want = dst.len().min(*chunk_remaining);
                let n = conn.read_some(&mut dst[..want])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "Unexpected EOF inside HTTP chunk",
                    ));
                }
                *chunk_remaining -= n;
                if *chunk_remaining == 0 {
                    conn.expect_crlf(None).map_err(|e| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}"))
                    })?;
                }
                Ok(n)
            }
        }
    }
}

fn connect_with_timeout(addr_str: &str, timeout: Duration) -> Result<TcpStream, String> {
    let addrs: Vec<SocketAddr> = addr_str
        .to_socket_addrs()
        .map_err(|e| format!("resolve {addr_str}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("resolve {addr_str}: no addresses found"));
    }
    let mut last_err = None;
    for sa in addrs {
        match TcpStream::connect_timeout(&sa, timeout) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                return Ok(stream);
            }
            Err(e) => last_err = Some(e),
        }
    }
    Err(format!(
        "connect {addr_str}: {}",
        last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "connection failed".to_string())
    ))
}

fn parse_response_status_and_headers(
    block: &[u8],
) -> Result<(u16, Vec<(String, String)>), ParseError> {
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    while start <= block.len() {
        let rel = block[start..].windows(2).position(|w| w == b"\r\n");
        let end = match rel {
            Some(r) => start + r,
            None => block.len(),
        };
        lines.push(&block[start..end]);
        match rel {
            Some(r) => start = start + r + 2,
            None => break,
        }
    }
    if lines.is_empty() || lines[0].is_empty() {
        return Err(ParseError::bad_request("Empty HTTP status line"));
    }
    let status_line = std::str::from_utf8(lines[0])
        .map_err(|_| ParseError::bad_request("Non-UTF-8 HTTP status line"))?;
    let mut parts = status_line.splitn(3, ' ');
    let version = parts
        .next()
        .ok_or_else(|| ParseError::bad_request("Missing HTTP version in response"))?;
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return Err(ParseError::bad_request(format!(
            "Unsupported response HTTP version '{version}'"
        )));
    }
    let code_str = parts
        .next()
        .ok_or_else(|| ParseError::bad_request("Missing HTTP status code"))?;
    if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ParseError::bad_request(format!(
            "Invalid HTTP status code '{code_str}'"
        )));
    }
    let status = code_str
        .parse::<u16>()
        .map_err(|_| ParseError::bad_request("Invalid HTTP status code"))?;
    let headers = parse_header_lines(&lines[1..], MAX_HEADER_LINES)?;
    Ok((status, headers))
}

#[allow(clippy::too_many_arguments)]
pub fn send_request_streaming(
    connect_addr: &str,
    host_header: &str,
    method: &str,
    path: &str,
    body: Option<(&str, &[u8])>,
    connect_timeout: Duration,
    read_timeout: Option<Duration>,
    cancel: Option<&CancelToken>,
) -> Result<StreamingClientResponse, String> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err("cancelled".to_string());
    }
    let mut stream = connect_with_timeout(connect_addr, connect_timeout)?;
    let cancel_guard = cancel.map(|c| c.attach_socket(&stream));
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err("cancelled".to_string());
    }

    let write_to = read_timeout.unwrap_or(Duration::from_secs(30));
    let _ = stream.set_write_timeout(Some(write_to));
    let _ = stream.set_read_timeout(read_timeout);

    let mut req_head = String::with_capacity(256);
    req_head.push_str(&format!("{method} {path} HTTP/1.1\r\n"));
    req_head.push_str(&format!("Host: {host_header}\r\n"));
    req_head.push_str(&format!("User-Agent: chardx/{}\r\n", env!("CARGO_PKG_VERSION")));
    req_head.push_str("Connection: close\r\n");
    if let Some((ct, bytes)) = body {
        req_head.push_str(&format!("Content-Type: {ct}\r\n"));
        req_head.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
    }
    req_head.push_str("\r\n");

    stream
        .write_all(req_head.as_bytes())
        .map_err(|e| format!("HTTP write error: {e}"))?;
    if let Some((_, bytes)) = body
        && !bytes.is_empty()
    {
        stream
            .write_all(bytes)
            .map_err(|e| format!("HTTP body write error: {e}"))?;
    }
    stream
        .flush()
        .map_err(|e| format!("HTTP flush error: {e}"))?;

    let mut conn = ConnBuf::new(stream);
    let header_deadline = read_timeout.map(|d| Instant::now() + d);

    // Skip any 1xx interim responses (e.g., 100 Continue)
    let (status, headers) = loop {
        let block = conn
            .read_header_block(MAX_HEADER_BYTES, header_deadline)
            .map_err(|e| match e {
                ParseError::Timeout => "HTTP response timed out".to_string(),
                ParseError::CleanEof => "Connection closed before HTTP response".to_string(),
                ParseError::Http(_, m, _) => format!("Malformed HTTP response: {m}"),
            })?;
        let (st, hdrs) = parse_response_status_and_headers(&block).map_err(|e| match e {
            ParseError::Http(_, m, _) => format!("Malformed HTTP response: {m}"),
            _ => "Malformed HTTP response".to_string(),
        })?;
        if (100..200).contains(&st) {
            continue;
        }
        break (st, hdrs);
    };

    // Reset socket read timeout to caller's requested streaming read_timeout (None for SSE)
    let _ = conn.stream.set_read_timeout(read_timeout);

    let te_chunked = parse_transfer_encoding_headers(&headers).map_err(|e| match e {
        ParseError::Http(_, m, _) => format!("Malformed response framing: {m}"),
        _ => "Malformed response framing".to_string(),
    })?;
    let content_length = parse_content_length_headers(&headers).map_err(|e| match e {
        ParseError::Http(_, m, _) => format!("Malformed response framing: {m}"),
        _ => "Malformed response framing".to_string(),
    })?;

    let body_reader = HttpBodyReader(if method.eq_ignore_ascii_case("HEAD") || matches!(status, 204 | 304) {
        HttpBodyReaderInner::Empty
    } else if te_chunked == Some(true) {
        HttpBodyReaderInner::Chunked {
            conn,
            chunk_remaining: 0,
            done: false,
        }
    } else if let Some(len) = content_length {
        if len == 0 {
            HttpBodyReaderInner::Empty
        } else {
            HttpBodyReaderInner::ContentLength {
                conn,
                remaining: len,
            }
        }
    } else {
        HttpBodyReaderInner::UntilEof { conn }
    });

    Ok(StreamingClientResponse {
        status,
        headers,
        body: body_reader,
        _cancel_guard: cancel_guard,
    })
}

pub fn send_request(
    connect_addr: &str,
    host_header: &str,
    method: &str,
    path: &str,
    body: Option<(&str, &[u8])>,
    timeout: Duration,
) -> Result<ClientResponse, String> {
    let deadline = Instant::now() + timeout;
    let resp = send_request_streaming(
        connect_addr,
        host_header,
        method,
        path,
        body,
        timeout,
        Some(timeout),
        None,
    )?;
    if Instant::now() > deadline && !resp.body.is_empty() {
        return Err(format!("request timed out after {}ms", timeout.as_millis()));
    }
    let body_bytes = resp
        .body
        .read_all_capped_until(MAX_BODY_BYTES, Some(deadline))
        .map_err(|e| format!("HTTP read error: {e}"))?;
    Ok(ClientResponse {
        status: resp.status,
        headers: resp.headers,
        body: body_bytes,
    })
}

// ---------------------------------------------------------------------------
// Incremental SSE line decoder
// ---------------------------------------------------------------------------

pub struct SseLineDecoder {
    buf: Vec<u8>,
    event: String,
}

impl Default for SseLineDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SseLineDecoder {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            event: String::new(),
        }
    }

    pub fn push(&mut self, bytes: &[u8], mut on_data: impl FnMut(&str, &str) -> bool) -> bool {
        self.buf.extend_from_slice(bytes);
        let mut start = 0usize;
        let mut keep_going = true;
        while let Some(rel_nl) = self.buf[start..].iter().position(|&b| b == b'\n') {
            let nl = start + rel_nl;
            let mut end = nl;
            if end > start && self.buf[end - 1] == b'\r' {
                end -= 1;
            }
            let slice = &self.buf[start..end];
            start = nl + 1;
            let line_cow = match std::str::from_utf8(slice) {
                Ok(s) => std::borrow::Cow::Borrowed(s),
                Err(_) => String::from_utf8_lossy(slice),
            };
            let line = line_cow.as_ref();
            if line.is_empty() {
                self.event.clear();
            } else if let Some(ev) = line.strip_prefix("event:") {
                self.event.clear();
                self.event.push_str(ev.trim());
            } else if let Some(data) = line.strip_prefix("data:")
                && !on_data(&self.event, data.trim())
            {
                keep_going = false;
                break;
            }
        }
        if start == self.buf.len() {
            self.buf.clear();
        } else if start > 0 {
            self.buf.drain(..start);
        }
        keep_going
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_exchange(addr: SocketAddr, req_bytes: &[u8]) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        s.write_all(req_bytes).unwrap();
        s.flush().unwrap();
        let mut out = Vec::new();
        let _ = s.read_to_end(&mut out);
        String::from_utf8_lossy(&out).into_owned()
    }

    #[test]
    fn url_parser_handles_ipv4_ipv6_ports_and_rejects_non_http() {
        let u1 = ParsedUrl::parse("http://127.0.0.1:8787/v1/").unwrap();
        assert_eq!(u1.connect_addr, "127.0.0.1:8787");
        assert_eq!(u1.host_header, "127.0.0.1:8787");
        assert_eq!(u1.base_path, "/v1");

        let u2 = ParsedUrl::parse("http://[::1]:9000/api").unwrap();
        assert_eq!(u2.connect_addr, "[::1]:9000");
        assert_eq!(u2.host_header, "[::1]:9000");
        assert_eq!(u2.base_path, "/api");

        let u3 = ParsedUrl::parse("http://localhost").unwrap();
        assert_eq!(u3.connect_addr, "localhost:80");
        assert_eq!(u3.base_path, "");

        assert!(ParsedUrl::parse("https://127.0.0.1:8787/v1").is_err());
        assert!(ParsedUrl::parse("http://").is_err());
        assert!(ParsedUrl::parse("http://127.0.0.1:99999").is_err());
    }

    #[test]
    fn percent_decode_and_query_parsing_handle_special_chars_and_errors() {
        assert_eq!(percent_decode_segment("resp%2F1%202").unwrap(), "resp/1 2");
        assert!(percent_decode_segment("bad%2").is_err());
        assert!(percent_decode_segment("bad%ZZ").is_err());

        let q = parse_query_string("immediate=true&name=hello+world%21&empty").unwrap();
        assert_eq!(q.get("immediate").map(String::as_str), Some("true"));
        assert_eq!(q.get("name").map(String::as_str), Some("hello world!"));
        assert_eq!(q.get("empty").map(String::as_str), Some(""));
    }

    #[test]
    fn server_handles_chunked_100_continue_framing_errors_413_head_and_percent_ids() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let handler: HttpHandler = Arc::new(|req| {
            let segs = req.path_segments();
            if segs.as_slice() == ["echo"] {
                return HttpResponse::json(
                    200,
                    &json!({
                        "method": req.method,
                        "body": String::from_utf8_lossy(&req.body),
                        "q": req.query.get("k"),
                    }),
                );
            }
            if segs.len() == 2 && segs[0] == "id" {
                match percent_decode_segment(segs[1]) {
                    Ok(id) => HttpResponse::json(200, &json!({ "id": id })),
                    Err(e) => json_error_response(400, e, "invalid_request_error"),
                }
            } else {
                json_error_response(404, "not found", "not_found")
            }
        });
        let cfg = ServerConfig {
            max_body_bytes: 1024,
            ..ServerConfig::default()
        };
        let srv = spawn_server(listener, handler, cfg).unwrap();
        let addr = srv.addr();

        // 1. Chunked request body with chunk extension & trailer
        let chunked_req = concat!(
            "POST /echo?k=v%201 HTTP/1.1\r\n",
            "Host: localhost\r\n",
            "Transfer-Encoding: chunked\r\n",
            "\r\n",
            "5;ext=foo\r\n",
            "hello\r\n",
            "6\r\n",
            " world\r\n",
            "0;last=1\r\n",
            "X-Trailer: ok\r\n",
            "\r\n",
        );
        let resp = raw_exchange(addr, chunked_req.as_bytes());
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp}");
        assert!(resp.contains("Connection: close\r\n"));
        assert!(resp.contains("\"body\":\"hello world\""), "got: {resp}");
        assert!(resp.contains("\"q\":\"v 1\""), "got: {resp}");

        // 2. Expect: 100-continue handshake before reading body
        {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            s.write_all(
                b"POST /echo HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 4\r\n\r\n",
            )
            .unwrap();
            s.flush().unwrap();
            let mut interim = [0u8; 64];
            let n = s.read(&mut interim).unwrap();
            let interim_str = String::from_utf8_lossy(&interim[..n]);
            assert!(
                interim_str.starts_with("HTTP/1.1 100 Continue\r\n\r\n"),
                "expected 100 Continue, got: {interim_str:?}"
            );
            s.write_all(b"ping").unwrap();
            s.flush().unwrap();
            let mut rest = Vec::new();
            let _ = s.read_to_end(&mut rest);
            let final_str = String::from_utf8_lossy(&rest);
            assert!(final_str.starts_with("HTTP/1.1 200 OK\r\n"), "got: {final_str}");
            assert!(final_str.contains("\"body\":\"ping\""), "got: {final_str}");
        }

        // 3. Conflicting Transfer-Encoding + Content-Length -> 400
        let cl_te = raw_exchange(
            addr,
            b"POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        );
        assert!(cl_te.starts_with("HTTP/1.1 400 Bad Request\r\n"), "got: {cl_te}");

        // 4. Conflicting duplicate Content-Length -> 400
        let dup_cl = raw_exchange(
            addr,
            b"POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\nContent-Length: 5\r\n\r\n1234",
        );
        assert!(dup_cl.starts_with("HTTP/1.1 400 Bad Request\r\n"), "got: {dup_cl}");

        // 5. Malformed chunk framing -> 400
        let bad_chunk = raw_exchange(
            addr,
            b"POST /echo HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\n",
        );
        assert!(bad_chunk.starts_with("HTTP/1.1 400 Bad Request\r\n"), "got: {bad_chunk}");

        // 6. Oversized Content-Length -> 413 Payload Too Large (without sending 100 Continue!)
        let too_big_cl = raw_exchange(
            addr,
            b"POST /echo HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 2048\r\n\r\n",
        );
        assert!(
            too_big_cl.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "got: {too_big_cl}"
        );

        // 7. Oversized chunked body -> 413 Payload Too Large
        let big_chunk = format!(
            "POST /echo HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
            2048
        );
        let too_big_chunk = raw_exchange(addr, big_chunk.as_bytes());
        assert!(
            too_big_chunk.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "got: {too_big_chunk}"
        );

        // 8. HEAD returns full headers including Content-Length > 0 with EMPTY body
        let head_resp = raw_exchange(addr, b"HEAD /echo HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (head_part, body_part) = head_resp.split_once("\r\n\r\n").unwrap();
        assert!(head_part.starts_with("HTTP/1.1 200 OK\r\n"), "got: {head_part}");
        assert!(head_part.contains("Content-Length: "));
        assert!(!head_part.contains("Content-Length: 0"));
        assert!(body_part.is_empty(), "HEAD body must be empty, got: {body_part:?}");

        // 9. Percent-encoded path segment including %2F stays single segment
        let enc_resp = send_request(
            &addr.to_string(),
            &addr.to_string(),
            "GET",
            "/id/foo%2Fbar%20baz",
            None,
            Duration::from_secs(2),
        )
        .unwrap();
        assert_eq!(enc_resp.status, 200);
        let v: Value = serde_json::from_slice(&enc_resp.body).unwrap();
        assert_eq!(v["id"], "foo/bar baz");

        // 10. >128 header lines -> 431 Request Header Fields Too Large
        let mut many_hdrs = String::from("GET /echo HTTP/1.1\r\nHost: localhost\r\n");
        for i in 0..130 {
            many_hdrs.push_str(&format!("X-H-{i}: v\r\n"));
        }
        many_hdrs.push_str("\r\n");
        let resp_431 = raw_exchange(addr, many_hdrs.as_bytes());
        assert!(
            resp_431.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"),
            "got: {resp_431}"
        );

        srv.stop();
    }

    #[test]
    fn server_returns_503_when_max_connections_exceeded() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let rel_h = Arc::clone(&release);
        let ent_h = Arc::clone(&entered);

        let handler: HttpHandler = Arc::new(move |_req| {
            {
                let (l, cv) = &*ent_h;
                *l.lock().unwrap() = true;
                cv.notify_all();
            }
            let (l, cv) = &*rel_h;
            let mut g = l.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
            HttpResponse::json(200, &json!({ "ok": true }))
        });
        let cfg = ServerConfig {
            max_connections: 1,
            ..ServerConfig::default()
        };
        let srv = spawn_server(listener, handler, cfg).unwrap();
        let addr = srv.addr().to_string();

        // Hold the sole connection slot in a background thread
        let addr_bg = addr.clone();
        let t1 = thread::spawn(move || {
            send_request(&addr_bg, &addr_bg, "GET", "/slow", None, Duration::from_secs(5)).unwrap()
        });
        {
            let (l, cv) = &*entered;
            let mut g = l.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }

        // Second concurrent connection must immediately receive 503 Service Unavailable
        let r2 = send_request(&addr, &addr, "GET", "/slow", None, Duration::from_secs(2)).unwrap();
        assert_eq!(r2.status, 503);
        let v2: Value = serde_json::from_slice(&r2.body).unwrap();
        assert_eq!(v2["error"]["code"], "server_busy");

        // Release first connection
        {
            let (l, cv) = &*release;
            *l.lock().unwrap() = true;
            cv.notify_all();
        }
        assert_eq!(t1.join().unwrap().status, 200);
        srv.stop();
    }

    #[test]
    fn idle_sse_peer_disconnect_triggers_server_cancel_and_client_cancel_token_aborts_fast() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server_cancelled = Arc::new(AtomicBool::new(false));
        let sc_handler = Arc::clone(&server_cancelled);

        let handler: HttpHandler = Arc::new(move |_req| {
            let (tx, rx) = mpsc::sync_channel(8);
            let cancel = Arc::clone(&sc_handler);
            let cancel_bg = Arc::clone(&cancel);
            thread::spawn(move || {
                let _ = tx.send(SseItem::Event(SseEvent::named("ping", r#"{"ok":true}"#)));
                let deadline = Instant::now() + Duration::from_secs(5);
                while !cancel_bg.load(Ordering::Acquire) && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(10));
                }
            });
            HttpResponse::Sse(SseResponse {
                rx,
                cancel,
                on_cancel: None,
                keep_alive: Duration::from_secs(15),
                cancel_on_shutdown: true,
            })
        });
        let srv = spawn_server(listener, handler, ServerConfig::default()).unwrap();
        let addr = srv.addr().to_string();

        // Client connects, reads first SSE event, then triggers CancelToken while stream is idle.
        let cancel_tok = CancelToken::new();
        let mut resp = send_request_streaming(
            &addr,
            &addr,
            "GET",
            "/sse",
            None,
            Duration::from_secs(2),
            None,
            Some(&cancel_tok),
        )
        .unwrap();
        assert_eq!(resp.status, 200);

        // Read initial event
        let mut buf = [0u8; 256];
        let n = resp.body.read(&mut buf).unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).contains("event: ping"));

        // Spawn reader that blocks waiting for next (nonexistent) SSE event, then abort via CancelToken
        let tok_bg = cancel_tok.clone();
        let t0 = Instant::now();
        let aborter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            tok_bg.cancel();
        });
        let read_res = resp.body.read(&mut buf);
        let elapsed = t0.elapsed();
        aborter.join().unwrap();
        // Should unblock immediately upon cancel() (~30ms sleep + <20ms wakeup, well under 250ms)
        assert!(
            elapsed < Duration::from_millis(250),
            "CancelToken took too long to unblock SSE read: {elapsed:?} (res={read_res:?})"
        );
        drop(resp);

        // Server must detect idle peer disconnect via POLLRDHUP/MSG_PEEK and set server_cancelled!
        let wait_dl = Instant::now() + Duration::from_secs(2);
        while !server_cancelled.load(Ordering::Acquire) && Instant::now() < wait_dl {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            server_cancelled.load(Ordering::Acquire),
            "server did not detect idle SSE client disconnect"
        );

        srv.stop();
    }
}
