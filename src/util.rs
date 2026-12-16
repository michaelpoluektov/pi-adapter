use std::borrow::Cow;
use std::fs::File;
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn rand_bytes(n: usize) -> Vec<u8> {
    let mut buf = vec![0u8; n];
    #[cfg(target_os = "linux")]
    {
        let mut filled = 0usize;
        while filled < n {
            let ret = unsafe {
                libc::getrandom(
                    buf[filled..].as_mut_ptr().cast::<libc::c_void>(),
                    n - filled,
                    0,
                )
            };
            if ret > 0 {
                filled += ret as usize;
            } else if ret < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            } else {
                break;
            }
        }
        if filled == n {
            return buf;
        }
    }
    if let Ok(mut f) = File::open("/dev/urandom")
        && f.read_exact(&mut buf).is_ok()
    {
        return buf;
    }

    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut state = nanos
        ^ ((std::process::id() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ COUNTER.fetch_add(1, Ordering::Relaxed);
    for chunk in buf.chunks_mut(8) {
        // SplitMix64 mixing step
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let bytes = z.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    buf
}

fn push_hex(out: &mut String, bytes: &[u8]) {
    for &b in bytes {
        out.push(HEX_LOWER[(b >> 4) as usize] as char);
        out.push(HEX_LOWER[(b & 0x0f) as usize] as char);
    }
}

/// Generate `n_bytes` random bytes encoded as `2 * n_bytes` lowercase hex characters.
pub fn rand_hex(n_bytes: usize) -> String {
    let bytes = rand_bytes(n_bytes);
    let mut out = String::with_capacity(n_bytes * 2);
    push_hex(&mut out, &bytes);
    out
}

/// Generate an RFC 4122 version-4 UUID (`xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx`).
pub fn new_uuid_v4() -> String {
    let mut b = rand_bytes(16);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let mut out = String::with_capacity(36);
    push_hex(&mut out, &b[0..4]);
    out.push('-');
    push_hex(&mut out, &b[4..6]);
    out.push('-');
    push_hex(&mut out, &b[6..8]);
    out.push('-');
    push_hex(&mut out, &b[8..10]);
    out.push('-');
    push_hex(&mut out, &b[10..16]);
    out
}

/// Local wall-clock timestamp formatted as `YYYY-MM-DD HH:MM:SS`.
pub fn local_timestamp() -> String {
    unsafe {
        let mut now: libc::time_t = 0;
        libc::time(&mut now);
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            return "1970-01-01 00:00:00".to_string();
        }
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec,
        )
    }
}

/// Percent-encode UTF-8 bytes except ASCII alphanumerics and bytes listed in `safe_extra`.
pub fn percent_encode(s: &str, safe_extra: &[u8]) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || safe_extra.contains(&b) {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX_UPPER[(b >> 4) as usize] as char);
            out.push(HEX_UPPER[(b & 0x0f) as usize] as char);
        }
    }
    out
}

/// Percent-encode a URL path segment (encodes everything except ASCII alphanumerics).
pub fn percent_encode_segment(s: &str) -> String {
    percent_encode(s, b"")
}

/// Percent-encode a filesystem path matching Python `urllib.parse.quote(s, safe="/:@.-_~")`.
pub fn percent_encode_path(s: &str) -> String {
    percent_encode(s, b"/:@.-_~")
}

/// Standard RFC 4648 base64 encoder with `=` padding.
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHA[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHA[((n >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_ALPHA[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ALPHA[(n & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Standard RFC 4648 base64 decoder (ignores ASCII whitespace).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_string());
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    let last_idx = clean.len() - 4;
    for (idx, chunk) in clean.as_chunks::<4>().0.iter().enumerate() {
        let byte_pos = idx * 4;
        let a = b64_val(chunk[0]).ok_or_else(|| "invalid base64 character".to_string())?;
        let b = b64_val(chunk[1]).ok_or_else(|| "invalid base64 character".to_string())?;
        if chunk[2] == b'=' {
            if chunk[3] != b'=' || byte_pos != last_idx {
                return Err("invalid base64 padding".to_string());
            }
            out.push((a << 2) | (b >> 4));
            break;
        }
        let c = b64_val(chunk[2]).ok_or_else(|| "invalid base64 character".to_string())?;
        if chunk[3] == b'=' {
            if byte_pos != last_idx {
                return Err("invalid base64 padding".to_string());
            }
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            break;
        }
        let d = b64_val(chunk[3]).ok_or_else(|| "invalid base64 character".to_string())?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
    }
    Ok(out)
}

pub fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

pub fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

#[inline]
fn is_forbidden_tui_char(c: char) -> bool {
    let cp = c as u32;
    (c.is_control() && c != '\n') || (0xFFF9..=0xFFFB).contains(&cp)
}

/// Fast check for whether `s` contains ANSI escapes, CR, tabs, or control characters
/// that could desynchronize terminal cursor tracking in `ratatui`.
pub fn needs_tui_sanitize(s: &str) -> bool {
    s.chars().any(is_forbidden_tui_char)
}

/// Sanitize arbitrary text (bash stdout/stderr, tool output, model output, pasted text) for safe
/// rendering into `ratatui`'s `Buffer`:
/// - Strips ANSI CSI (`\x1b[...`), OSC (`\x1b]...BEL/ST`), DCS/SOS/PM/APC, 3-byte charset, and
///   2-byte ESC sequences.
/// - Normalizes `\r\n` to `\n` and applies carriage-return overwrite semantics for bare `\r`
///   progress lines (retaining the last non-empty `\r`-delimited segment per line).
/// - Expands `\t` to 4-column tab stops using ASCII spaces so `Buffer` never stores raw `0x09`.
/// - Drops all remaining C0/C1/DEL control characters (except `\n`) and Unicode annotation controls.
///
/// Postcondition: every char `c` in the returned string satisfies `c == '\n' || !c.is_control()`.
pub fn sanitize_for_tui(s: &str) -> String {
    if !needs_tui_sanitize(s) {
        return s.to_string();
    }

    // Pass 1: strip ANSI escape sequences, collapse CRLF -> LF, drop non-(\n,\r,\t) controls.
    let mut stripped = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    // CSI: ESC [ params intermediates final (@..=~)
                    chars.next();
                    while let Some(&ch) = chars.peek() {
                        if ch == '\n' {
                            break;
                        }
                        chars.next();
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    // OSC: ESC ] ... (BEL | ESC \ | C1 ST)
                    chars.next();
                    while let Some(&ch) = chars.peek() {
                        if ch == '\n' {
                            break;
                        }
                        chars.next();
                        if ch == '\x07' || ch == '\u{009c}' {
                            break;
                        }
                        if ch == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some('P' | 'X' | '^' | '_') => {
                    // DCS / SOS / PM / APC: terminated by ST (ESC \ or C1 ST)
                    chars.next();
                    while let Some(&ch) = chars.peek() {
                        if ch == '\n' {
                            break;
                        }
                        chars.next();
                        if ch == '\u{009c}' {
                            break;
                        }
                        if ch == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some('(' | ')' | '*' | '+' | '#' | ' ') => {
                    // 3-byte charset/designate sequence
                    chars.next();
                    if let Some(&ch) = chars.peek()
                        && ch != '\n'
                    {
                        chars.next();
                    }
                }
                Some(ch) if ('0'..='~').contains(&ch) => {
                    // 2-byte Fe/Fp/Fs ESC sequence
                    chars.next();
                }
                _ => {}
            }
            continue;
        }
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                // CRLF -> LF (handled on next iteration)
                continue;
            }
            stripped.push('\r');
            continue;
        }
        if c == '\n' || c == '\t' {
            stripped.push(c);
            continue;
        }
        if !is_forbidden_tui_char(c) {
            stripped.push(c);
        }
    }

    // Pass 2: resolve bare CR overwrites and expand tabs to 4-column stops per line.
    if !stripped.contains('\r') && !stripped.contains('\t') {
        return stripped;
    }

    let mut out = String::with_capacity(stripped.len());
    for (idx, raw_line) in stripped.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let resolved = if raw_line.contains('\r') {
            raw_line
                .rsplit('\r')
                .find(|seg| !seg.is_empty())
                .unwrap_or("")
        } else {
            raw_line
        };
        if resolved.contains('\t') {
            let mut col = 0usize;
            for ch in resolved.chars() {
                if ch == '\t' {
                    let spaces = 4 - (col % 4);
                    for _ in 0..spaces {
                        out.push(' ');
                    }
                    col += spaces;
                } else {
                    out.push(ch);
                    col += 1;
                }
            }
        } else {
            out.push_str(resolved);
        }
    }
    out
}

/// Zero-allocation wrapper around [`sanitize_for_tui`] when `s` is already clean.
pub fn sanitize_for_tui_cow(s: &str) -> Cow<'_, str> {
    if needs_tui_sanitize(s) {
        Cow::Owned(sanitize_for_tui(s))
    } else {
        Cow::Borrowed(s)
    }
}

/// Tiny RAII temporary directory for unit/integration tests (zero external deps).
pub struct TestTempDir {
    path: std::path::PathBuf,
}

impl TestTempDir {
    pub fn new() -> std::io::Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("chardx-test-{pid}-{seq}"));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to create unique TestTempDir",
        ))
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn util_primitives_work() {
        let h1 = rand_hex(12);
        let h2 = rand_hex(12);
        assert_eq!(h1.len(), 24);
        assert_ne!(h1, h2);
        assert!(h1.chars().all(|c| c.is_ascii_hexdigit()));

        let u = new_uuid_v4();
        assert_eq!(u.len(), 36);
        assert_eq!(&u[14..15], "4");
        assert!(matches!(&u[19..20], "8" | "9" | "a" | "b"));

        let ts = local_timestamp();
        assert_eq!(ts.len(), 19);
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[10..11], " ");

        assert_eq!(percent_encode_segment("a-b/c 1"), "a%2Db%2Fc%201");
        assert_eq!(percent_encode_path("/tmp/my file+1.png"), "/tmp/my%20file%2B1.png");

        for (raw, enc) in [
            (b"".as_slice(), ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foob", "Zm9vYg=="),
            (b"fooba", "Zm9vYmE="),
            (b"foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64_encode(raw), enc);
            assert_eq!(base64_decode(enc).unwrap(), raw);
        }
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        assert_eq!(base64_decode(&base64_encode(&all_bytes)).unwrap(), all_bytes);
        assert!(base64_decode("abc").is_err());
        assert!(base64_decode("ab!d").is_err());
        assert!(base64_decode("Zg==AAAA").is_err());

        // Terminal sanitizer: CSI, OSC (BEL & ST), DCS, 2/3-byte ESC, CRLF, bare CR, tabs, C0/C1
        assert_eq!(
            sanitize_for_tui("\x1b[32mhi\x1b[0m\tthere\r\n10%\r50%\r100%\n\x1b]8;;url\x07lbl\x1b]8;;\x1b\\\x1b(B\x1b7\x07\x08\x7f\u{0085}ok"),
            "hi  there\n100%\nlblok"
        );
    }
}
