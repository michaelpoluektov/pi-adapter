use std::path::Path;

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use similar::{ChangeTag, TextDiff};

use crate::tools::gate::ApprovalPrompt;
use crate::tui::style::{Color, Line, Modifier, Span, Style, Text};

const MAX_HIGHLIGHT_BYTES: usize = 256 * 1024;
const MAX_HIGHLIGHT_LINES: usize = 4_000;
const MAX_HIGHLIGHT_LINE_BYTES: usize = 4 * 1024;

// Base16-ocean.dark inspired RGB palette (all styles strictly enforce Color::Reset bg).
const COL_KEYWORD: Color = Color::Rgb(180, 142, 173); // #b48ead purple
const COL_TYPE: Color = Color::Rgb(235, 203, 139); // #ebcb8b warm yellow
const COL_STRING: Color = Color::Rgb(163, 190, 140); // #a3be8c sage green
const COL_NUMBER: Color = Color::Rgb(208, 135, 112); // #d08770 coral orange
const COL_COMMENT: Color = Color::Rgb(101, 115, 126); // #65737e slate
const COL_FUNC: Color = Color::Rgb(143, 161, 179); // #8fa1b3 ocean blue
const COL_ATTR: Color = Color::Rgb(150, 181, 180); // #96b5b4 cyan
const COL_VAR: Color = Color::Rgb(191, 97, 106); // #bf616a soft red

fn plain_style() -> Style {
    Style::default().fg(Color::Reset).bg(Color::Reset)
}

fn fg(color: Color) -> Style {
    Style::default().fg(color).bg(Color::Reset)
}

fn fg_bold(color: Color) -> Style {
    fg(color).add_modifier(Modifier::BOLD)
}

fn comment_style() -> Style {
    fg(COL_COMMENT).add_modifier(Modifier::ITALIC)
}

fn exceeds_highlight_limits(code: &str) -> bool {
    if code.len() > MAX_HIGHLIGHT_BYTES {
        return true;
    }
    let mut lines = 0usize;
    for line in code.split('\n') {
        lines += 1;
        if lines > MAX_HIGHLIGHT_LINES || line.len() > MAX_HIGHLIGHT_LINE_BYTES {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lang {
    Rust,
    Nix,
    Cpp,
    Python,
    Bash,
    Json,
    Toml,
    Yaml,
    JsTs,
    Go,
    Sql,
    Markdown,
    Diff,
}

fn resolve_lang(lang_or_ext: &str) -> Option<Lang> {
    let trimmed = lang_or_ext.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Handle file paths (e.g. "src/main.rs", "Makefile", "foo.py") as well as fence info strings
    // (e.g. "rust,no_run", "bash title=demo").
    let raw_token = if trimmed.contains('/') || trimmed.contains('\\') {
        let p = Path::new(trimmed);
        p.extension()
            .and_then(|e| e.to_str())
            .or_else(|| p.file_name().and_then(|n| n.to_str()))
            .unwrap_or(trimmed)
    } else {
        let first = trimmed
            .split(|c: char| c.is_whitespace() || c == ',' || c == '{')
            .next()
            .unwrap_or("");
        if let Some((_, ext)) = first.rsplit_once('.') {
            if !ext.is_empty() && !first.starts_with('.') {
                ext
            } else {
                first.trim_start_matches('.')
            }
        } else {
            first
        }
    };

    if raw_token.is_empty() {
        return None;
    }

    match raw_token.to_ascii_lowercase().as_str() {
        "rs" | "rust" => Some(Lang::Rust),
        "nix" => Some(Lang::Nix),
        "c" | "h" | "cpp" | "c++" | "cc" | "cxx" | "hpp" | "hh" | "hxx" | "cu" | "cuh"
        | "hip" | "cuda" => Some(Lang::Cpp),
        "py" | "python" | "python3" | "pyi" => Some(Lang::Python),
        "sh" | "bash" | "zsh" | "shell" | "shellscript" | "console" | "fish" | "dockerfile"
        | "makefile" | "mk" => Some(Lang::Bash),
        "json" | "jsonc" | "jsonl" => Some(Lang::Json),
        "toml" | "ini" | "cfg" => Some(Lang::Toml),
        "yml" | "yaml" => Some(Lang::Yaml),
        "js" | "javascript" | "jsx" | "mjs" | "cjs" | "ts" | "typescript" | "tsx" => {
            Some(Lang::JsTs)
        }
        "go" | "golang" => Some(Lang::Go),
        "sql" => Some(Lang::Sql),
        "md" | "markdown" => Some(Lang::Markdown),
        "diff" | "patch" => Some(Lang::Diff),
        _ => None,
    }
}

fn push_merged_span(spans: &mut Vec<Span<'static>>, text: &str, style: Style) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = spans.last_mut()
        && last.style == style
    {
        last.content.to_mut().push_str(text);
        return;
    }
    spans.push(Span::styled(text.to_string(), style));
}

fn plain_code_lines(code: &str) -> Vec<Vec<Span<'static>>> {
    if code.is_empty() {
        return Vec::new();
    }
    let st = plain_style();
    code.lines()
        .map(|l| {
            let clean = l.trim_end_matches('\r');
            if clean.is_empty() {
                Vec::new()
            } else {
                vec![Span::styled(clean.to_string(), st)]
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// In-Tree Allocation-Light Syntax Highlighter
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum LexState {
    Normal,
    BlockComment { depth: u16 },
    TripleDoubleStr,
    TripleSingleStr,
    NixIndentedStr,
    BacktickStr,
    RustRawStr { hashes: usize },
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_word_in(word: &str, list: &[&str]) -> bool {
    list.contains(&word)
}

fn is_word_in_icase(word: &str, list: &[&str]) -> bool {
    list.iter().any(|&kw| word.eq_ignore_ascii_case(kw))
}

fn lang_keywords(lang: Lang) -> &'static [&'static str] {
    match lang {
        Lang::Rust => &[
            "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
            "extern", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move",
            "mut", "pub", "ref", "return", "self", "static", "struct", "super", "trait", "type",
            "unsafe", "use", "where", "while",
        ],
        Lang::Nix => &[
            "assert", "else", "if", "in", "inherit", "let", "or", "rec", "then", "with",
        ],
        Lang::Cpp => &[
            "alignas", "alignof", "auto", "break", "case", "catch", "class", "co_await",
            "co_return", "co_yield", "concept", "const", "consteval", "constexpr", "constinit",
            "continue", "decltype", "default", "delete", "do", "else", "enum", "explicit",
            "export", "extern", "for", "friend", "goto", "if", "inline", "mutable", "namespace",
            "new", "noexcept", "operator", "override", "private", "protected", "public",
            "register", "requires", "restrict", "return", "sizeof", "static", "static_assert",
            "struct", "switch", "template", "this", "throw", "try", "typedef", "typename", "union",
            "using", "virtual", "volatile", "while", "__global__", "__device__", "__host__",
            "__shared__", "__constant__", "__forceinline__", "__restrict__", "__launch_bounds__",
        ],
        Lang::Python => &[
            "and", "as", "assert", "async", "await", "break", "case", "class", "continue", "def",
            "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
            "in", "is", "lambda", "match", "nonlocal", "not", "or", "pass", "raise", "return",
            "try", "while", "with", "yield",
        ],
        Lang::JsTs => &[
            "abstract", "as", "async", "await", "break", "case", "catch", "class", "const",
            "continue", "debugger", "declare", "default", "delete", "do", "else", "enum", "export",
            "extends", "finally", "for", "from", "function", "get", "if", "implements", "import",
            "in", "instanceof", "interface", "keyof", "let", "module", "namespace", "new", "of",
            "private", "protected", "public", "readonly", "return", "satisfies", "set", "static",
            "super", "switch", "this", "throw", "try", "type", "typeof", "var", "void", "while",
            "with", "yield",
        ],
        Lang::Go => &[
            "break", "case", "chan", "const", "continue", "default", "defer", "else",
            "fallthrough", "for", "func", "go", "goto", "if", "import", "interface", "map",
            "package", "range", "return", "select", "struct", "switch", "type", "var",
        ],
        Lang::Sql => &[
            "ADD", "ALL", "ALTER", "AND", "AS", "ASC", "BEGIN", "BETWEEN", "BY", "CASE", "CAST",
            "CHECK", "COLUMN", "COMMIT", "CONSTRAINT", "CREATE", "CROSS", "DEFAULT", "DELETE",
            "DESC", "DISTINCT", "DROP", "ELSE", "END", "EXCEPT", "EXISTS", "FOREIGN", "FROM",
            "FULL", "GROUP", "HAVING", "IN", "INDEX", "INNER", "INSERT", "INTERSECT", "INTO", "IS",
            "JOIN", "KEY", "LEFT", "LIKE", "LIMIT", "NOT", "NULL", "OFFSET", "ON", "OR", "ORDER",
            "OUTER", "PRIMARY", "REFERENCES", "RETURNING", "RIGHT", "ROLLBACK", "SELECT", "SET",
            "TABLE", "THEN", "TRANSACTION", "UNION", "UNIQUE", "UPDATE", "USING", "VALUES", "VIEW",
            "WHEN", "WHERE", "WITH",
        ],
        _ => &[],
    }
}

fn lang_types(lang: Lang) -> &'static [&'static str] {
    match lang {
        Lang::Rust => &[
            "bool", "char", "str", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32",
            "u64", "u128", "usize", "f32", "f64", "Self", "String", "Vec", "Option", "Result",
            "Box", "Arc", "Rc", "Cow", "HashMap", "HashSet", "Path", "PathBuf", "Ok", "Err",
            "Some", "None",
        ],
        Lang::Cpp => &[
            "void", "bool", "char", "short", "int", "long", "float", "double", "signed",
            "unsigned", "size_t", "ssize_t", "ptrdiff_t", "int8_t", "int16_t", "int32_t",
            "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "half", "bfloat16",
            "__half", "__hip_bfloat16", "dim3", "float2", "float4", "int4", "string", "vector",
            "unique_ptr", "shared_ptr", "span", "optional",
        ],
        Lang::Python => &[
            "int", "float", "str", "bytes", "bool", "list", "dict", "set", "tuple", "object",
            "type", "Any", "Optional", "Union", "Callable", "Sequence", "Mapping", "Self",
            "Exception", "ValueError", "TypeError", "RuntimeError", "KeyError",
        ],
        Lang::JsTs => &[
            "any", "boolean", "bigint", "never", "number", "object", "string", "symbol",
            "unknown", "Array", "Map", "Set", "Promise", "Record", "Partial", "Required", "Error",
        ],
        Lang::Go => &[
            "any", "bool", "byte", "comparable", "complex64", "complex128", "error", "float32",
            "float64", "int", "int8", "int16", "int32", "int64", "rune", "string", "uint", "uint8",
            "uint16", "uint32", "uint64", "uintptr",
        ],
        Lang::Sql => &[
            "INT", "INTEGER", "BIGINT", "SMALLINT", "REAL", "FLOAT", "DOUBLE", "NUMERIC",
            "DECIMAL", "TEXT", "VARCHAR", "CHAR", "BLOB", "BOOLEAN", "BOOL", "DATE", "TIMESTAMP",
            "JSON", "JSONB", "UUID",
        ],
        Lang::Nix => &[
            "builtins", "pkgs", "lib", "config", "options", "mkOption", "mkIf", "mkDefault",
            "mkForce", "mkMerge", "derivation", "fetchurl", "fetchFromGitHub",
        ],
        _ => &[],
    }
}

fn lang_constants(lang: Lang) -> &'static [&'static str] {
    match lang {
        Lang::Rust | Lang::JsTs | Lang::Nix => &["true", "false", "null", "undefined", "NaN"],
        Lang::Cpp => &[
            "true", "false", "nullptr", "NULL", "threadIdx", "blockIdx", "blockDim", "gridDim",
            "warpSize",
        ],
        Lang::Python => &["True", "False", "None", "NotImplemented", "Ellipsis"],
        Lang::Go => &["true", "false", "nil", "iota"],
        Lang::Sql => &["TRUE", "FALSE", "NULL"],
        _ => &[],
    }
}

fn scan_number(bytes: &[u8], start: usize) -> usize {
    let n = bytes.len();
    let mut i = start;
    if i + 1 < n && bytes[i] == b'0' && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
        i += 2;
        while i < n && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
            i += 1;
        }
    } else {
        while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
        if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
            i += 1;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
        if i < n && matches!(bytes[i], b'e' | b'E') {
            let mut j = i + 1;
            if j < n && matches!(bytes[j], b'+' | b'-') {
                j += 1;
            }
            if j < n && bytes[j].is_ascii_digit() {
                i = j;
                while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
        }
    }
    // Optional numeric type suffix (e.g. u32, usize, f64, ull)
    while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    i
}

fn scan_quoted(bytes: &[u8], start: usize, quote: u8) -> usize {
    let mut i = start + 1;
    let n = bytes.len();
    while i < n {
        if bytes[i] == b'\\' && i + 1 < n {
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return i + 1;
        }
        i += 1;
    }
    n
}

fn highlight_diff_line(line: &str, spans: &mut Vec<Span<'static>>) {
    if line.starts_with("@@") {
        push_merged_span(spans, line, fg(COL_ATTR));
    } else if line.starts_with("+++") || line.starts_with("---") || line.starts_with("diff ") {
        push_merged_span(spans, line, fg(COL_TYPE));
    } else if line.starts_with('+') {
        push_merged_span(spans, line, fg(COL_STRING));
    } else if line.starts_with('-') {
        push_merged_span(spans, line, fg(COL_VAR));
    } else {
        push_merged_span(spans, line, plain_style());
    }
}

fn highlight_markdown_line(line: &str, spans: &mut Vec<Span<'static>>) {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#') {
        push_merged_span(spans, line, fg_bold(COL_FUNC));
        return;
    }
    if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
        push_merged_span(spans, line, fg(COL_COMMENT));
        return;
    }
    if trimmed.starts_with('>') {
        push_merged_span(spans, line, comment_style());
        return;
    }
    let bytes = line.as_bytes();
    let mut i = 0;
    let n = bytes.len();
    while i < n {
        if bytes[i] == b'`' {
            let start = i;
            i += 1;
            while i < n && bytes[i] != b'`' {
                i += 1;
            }
            if i < n {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], fg(COL_STRING));
        } else if bytes[i] == b'*' || bytes[i] == b'_' {
            let ch = bytes[i];
            let start = i;
            while i < n && bytes[i] == ch {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], fg(COL_KEYWORD));
        } else {
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            push_merged_span(spans, &line[i..i + ch_len], plain_style());
            i += ch_len;
        }
    }
}

fn highlight_json_line(line: &str, spans: &mut Vec<Span<'static>>) {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        let b = bytes[i];
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            push_merged_span(spans, &line[i..], comment_style());
            break;
        }
        if b == b'"' {
            let end = scan_quoted(bytes, i, b'"');
            let rest = line[end..].trim_start();
            let style = if rest.starts_with(':') {
                fg(COL_ATTR)
            } else {
                fg(COL_STRING)
            };
            push_merged_span(spans, &line[i..end], style);
            i = end;
        } else if b.is_ascii_digit()
            || (b == b'-' && i + 1 < n && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            if b == b'-' {
                i += 1;
            }
            let end = scan_number(bytes, i);
            push_merged_span(spans, &line[start..end], fg(COL_NUMBER));
            i = end;
        } else if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let word = &line[start..i];
            let style = if matches!(word, "true" | "false" | "null") {
                fg(COL_NUMBER)
            } else {
                plain_style()
            };
            push_merged_span(spans, word, style);
        } else {
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            push_merged_span(spans, &line[i..i + ch_len], plain_style());
            i += ch_len;
        }
    }
}

fn highlight_toml_yaml_line(line: &str, is_toml: bool, spans: &mut Vec<Span<'static>>) {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i > 0 {
        push_merged_span(spans, &line[..i], plain_style());
    }
    if i >= n {
        return;
    }
    if bytes[i] == b'#' {
        push_merged_span(spans, &line[i..], comment_style());
        return;
    }
    if is_toml && bytes[i] == b'[' {
        let start = i;
        while i < n && bytes[i] != b'#' {
            if bytes[i] == b']' {
                i += 1;
                if i < n && bytes[i] == b']' {
                    i += 1;
                }
                break;
            }
            i += 1;
        }
        push_merged_span(spans, &line[start..i], fg_bold(COL_TYPE));
        if i < n {
            highlight_toml_yaml_rest(line, i, spans);
        }
        return;
    }
    // YAML list item prefix `- `
    if !is_toml && bytes[i] == b'-' && (i + 1 == n || bytes[i + 1].is_ascii_whitespace()) {
        push_merged_span(spans, "-", fg(COL_KEYWORD));
        i += 1;
        while i < n && bytes[i].is_ascii_whitespace() {
            push_merged_span(spans, &line[i..i + 1], plain_style());
            i += 1;
        }
    }
    // Check for `key = ...` (TOML) or `key: ...` (YAML)
    let delim = if is_toml { b'=' } else { b':' };
    let key_start = i;
    let mut j = i;
    while j < n && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-' | b'.')) {
        j += 1;
    }
    if j > key_start {
        let mut k = j;
        while k < n && bytes[k] == b' ' {
            k += 1;
        }
        if k < n && bytes[k] == delim && (is_toml || k + 1 == n || bytes[k + 1].is_ascii_whitespace()) {
            push_merged_span(spans, &line[key_start..j], fg(COL_ATTR));
            push_merged_span(spans, &line[j..k + 1], plain_style());
            highlight_toml_yaml_rest(line, k + 1, spans);
            return;
        }
    }
    highlight_toml_yaml_rest(line, i, spans);
}

fn highlight_toml_yaml_rest(line: &str, mut i: usize, spans: &mut Vec<Span<'static>>) {
    let bytes = line.as_bytes();
    let n = bytes.len();
    while i < n {
        let b = bytes[i];
        if b == b'#' {
            push_merged_span(spans, &line[i..], comment_style());
            break;
        }
        if b == b'"' || b == b'\'' {
            let end = scan_quoted(bytes, i, b);
            push_merged_span(spans, &line[i..end], fg(COL_STRING));
            i = end;
        } else if b.is_ascii_digit()
            || (b == b'-' && i + 1 < n && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            if b == b'-' {
                i += 1;
            }
            let end = scan_number(bytes, i);
            push_merged_span(spans, &line[start..end], fg(COL_NUMBER));
            i = end;
        } else if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < n && (is_ident_cont(bytes[i]) || bytes[i] == b'-') {
                i += 1;
            }
            let word = &line[start..i];
            let style = if matches!(word, "true" | "false" | "null" | "yes" | "no" | "on" | "off") {
                fg(COL_NUMBER)
            } else {
                plain_style()
            };
            push_merged_span(spans, word, style);
        } else {
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            push_merged_span(spans, &line[i..i + ch_len], plain_style());
            i += ch_len;
        }
    }
}

fn highlight_bash_line(line: &str, spans: &mut Vec<Span<'static>>) {
    const BASH_KW: &[&str] = &[
        "if", "then", "elif", "else", "fi", "for", "in", "do", "done", "while", "until", "case",
        "esac", "function", "select", "time", "export", "local", "readonly", "declare", "unset",
        "return", "exit", "break", "continue", "set", "shift", "source", "trap", "exec", "eval",
        "FROM", "RUN", "CMD", "COPY", "ADD", "ENV", "WORKDIR", "EXPOSE", "ENTRYPOINT", "ARG",
    ];
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut expect_cmd = true;

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            let start = i;
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], plain_style());
            continue;
        }
        if b == b'#' {
            push_merged_span(spans, &line[i..], comment_style());
            break;
        }
        if b == b'\'' {
            let start = i;
            i += 1;
            while i < n && bytes[i] != b'\'' {
                i += 1;
            }
            if i < n {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], fg(COL_STRING));
            expect_cmd = false;
            continue;
        }
        if b == b'"' {
            let end = scan_quoted(bytes, i, b'"');
            push_merged_span(spans, &line[i..end], fg(COL_STRING));
            i = end;
            expect_cmd = false;
            continue;
        }
        if b == b'$' {
            let start = i;
            i += 1;
            if i < n && bytes[i] == b'{' {
                while i < n && bytes[i] != b'}' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
            } else if i < n && (is_ident_cont(bytes[i]) || matches!(bytes[i], b'?' | b'!' | b'@' | b'*' | b'#' | b'$')) {
                i += 1;
                while i < n && is_ident_cont(bytes[i]) {
                    i += 1;
                }
            }
            push_merged_span(spans, &line[start..i], fg(COL_VAR));
            expect_cmd = false;
            continue;
        }
        // Shell control operators reset command position
        if matches!(b, b'|' | b'&' | b';') {
            let start = i;
            i += 1;
            if i < n && bytes[i] == b && b != b';' {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], fg(COL_KEYWORD));
            expect_cmd = true;
            continue;
        }
        if matches!(b, b'>' | b'<') {
            let start = i;
            i += 1;
            if i < n && (bytes[i] == b || bytes[i] == b'&') {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], fg(COL_KEYWORD));
            continue;
        }
        // Flags like `-n`, `--color=always`
        if !expect_cmd && b == b'-' && i + 1 < n && !bytes[i + 1].is_ascii_whitespace() {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b'|' | b'&' | b';' | b'>' | b'<') {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], fg(COL_ATTR));
            continue;
        }
        if b.is_ascii_digit()
            && !expect_cmd
            && (i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b'=')
        {
            let start = i;
            let mut j = i;
            while j < n && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j == n || bytes[j].is_ascii_whitespace() || matches!(bytes[j], b'|' | b'&' | b';' | b')' | b'>') {
                push_merged_span(spans, &line[start..j], fg(COL_NUMBER));
                i = j;
                continue;
            }
        }
        if is_ident_start(b) || (expect_cmd && matches!(b, b'.' | b'/')) {
            let start = i;
            while i < n
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b'|' | b'&' | b';' | b'>' | b'<' | b'"' | b'\'' | b'$' | b'(' | b')' | b'=')
            {
                i += 1;
            }
            let word = &line[start..i];
            if i < n && bytes[i] == b'=' {
                push_merged_span(spans, word, fg(COL_VAR));
                push_merged_span(spans, "=", plain_style());
                i += 1;
            } else if is_word_in(word, BASH_KW) {
                push_merged_span(spans, word, fg(COL_KEYWORD));
                expect_cmd = matches!(word, "then" | "do" | "else" | "elif" | "time" | "exec");
            } else if expect_cmd {
                push_merged_span(spans, word, fg(COL_FUNC));
                expect_cmd = false;
            } else {
                push_merged_span(spans, word, plain_style());
            }
            continue;
        }

        let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
        push_merged_span(spans, &line[i..i + ch_len], plain_style());
        i += ch_len;
        if b == b'(' {
            expect_cmd = true;
        }
    }
}

fn highlight_code_line(
    line: &str,
    lang: Lang,
    state: &mut LexState,
    spans: &mut Vec<Span<'static>>,
) {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;

    let has_slash_comments = matches!(lang, Lang::Rust | Lang::Cpp | Lang::JsTs | Lang::Go);
    let has_block_comments = matches!(
        lang,
        Lang::Rust | Lang::Cpp | Lang::JsTs | Lang::Go | Lang::Nix | Lang::Sql
    );
    let nested_block_comments = lang == Lang::Rust;
    let has_hash_comments = matches!(lang, Lang::Python | Lang::Nix);
    let has_dash_comments = lang == Lang::Sql;

    while i < n {
        // Resume multi-line states first
        match *state {
            LexState::BlockComment { mut depth } => {
                let start = i;
                while i < n {
                    if nested_block_comments && i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        depth = depth.saturating_add(1);
                        i += 2;
                    } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            *state = LexState::Normal;
                            break;
                        }
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                if *state != LexState::Normal {
                    *state = LexState::BlockComment { depth };
                }
                push_merged_span(spans, &line[start..i], comment_style());
                continue;
            }
            LexState::TripleDoubleStr | LexState::TripleSingleStr => {
                let q = if *state == LexState::TripleDoubleStr { b'"' } else { b'\'' };
                let start = i;
                while i < n {
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 1 + line[i + 1..].chars().next().map_or(0, char::len_utf8);
                        continue;
                    }
                    if i + 2 < n && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                        i += 3;
                        *state = LexState::Normal;
                        break;
                    }
                    i += line[i..].chars().next().map_or(1, char::len_utf8);
                }
                push_merged_span(spans, &line[start..i], fg(COL_STRING));
                continue;
            }
            LexState::NixIndentedStr => {
                let start = i;
                while i < n {
                    if i + 1 < n && bytes[i] == b'\'' && bytes[i + 1] == b'\'' {
                        if i + 2 < n && bytes[i + 2] == b'\\' {
                            i += 3 + line[i + 3..].chars().next().map_or(0, char::len_utf8);
                            continue;
                        }
                        if i + 2 < n && matches!(bytes[i + 2], b'\'' | b'$') {
                            i += 3;
                            continue;
                        }
                        i += 2;
                        *state = LexState::Normal;
                        break;
                    }
                    i += line[i..].chars().next().map_or(1, char::len_utf8);
                }
                push_merged_span(spans, &line[start..i], fg(COL_STRING));
                continue;
            }
            LexState::BacktickStr => {
                let start = i;
                while i < n {
                    if lang == Lang::JsTs && bytes[i] == b'\\' && i + 1 < n {
                        i += 1 + line[i + 1..].chars().next().map_or(0, char::len_utf8);
                        continue;
                    }
                    if bytes[i] == b'`' {
                        i += 1;
                        *state = LexState::Normal;
                        break;
                    }
                    i += line[i..].chars().next().map_or(1, char::len_utf8);
                }
                push_merged_span(spans, &line[start..i], fg(COL_STRING));
                continue;
            }
            LexState::RustRawStr { hashes } => {
                let start = i;
                while i < n {
                    if bytes[i] == b'"'
                        && i + 1 + hashes <= n
                        && bytes[i + 1..i + 1 + hashes].iter().all(|&b| b == b'#')
                    {
                        i += 1 + hashes;
                        *state = LexState::Normal;
                        break;
                    }
                    i += line[i..].chars().next().map_or(1, char::len_utf8);
                }
                push_merged_span(spans, &line[start..i], fg(COL_STRING));
                continue;
            }
            LexState::Normal => {}
        }

        let b = bytes[i];

        // Comments
        if has_slash_comments && b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            push_merged_span(spans, &line[i..], comment_style());
            break;
        }
        if has_block_comments && b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            push_merged_span(spans, "/*", comment_style());
            i += 2;
            *state = LexState::BlockComment { depth: 1 };
            continue;
        }
        if has_hash_comments && b == b'#' {
            push_merged_span(spans, &line[i..], comment_style());
            break;
        }
        if has_dash_comments && b == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
            push_merged_span(spans, &line[i..], comment_style());
            break;
        }

        // Rust attributes `#[...]` / `#![...]`, C/C++ preprocessor `#include` / `#define`,
        // Python/TS `@decorator`
        if lang == Lang::Rust
            && b == b'#'
            && ((i + 1 < n && bytes[i + 1] == b'[')
                || (i + 2 < n && bytes[i + 1] == b'!' && bytes[i + 2] == b'['))
        {
            let start = i;
            let mut depth = 0usize;
            while i < n {
                if bytes[i] == b'[' {
                    depth += 1;
                } else if bytes[i] == b']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += line[i..].chars().next().map_or(1, char::len_utf8);
            }
            push_merged_span(spans, &line[start..i], fg(COL_ATTR));
            continue;
        }
        if lang == Lang::Cpp && b == b'#' && line[..i].trim().is_empty() {
            let start = i;
            i += 1;
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            while i < n && is_ident_cont(bytes[i]) {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], fg(COL_KEYWORD));
            continue;
        }
        if matches!(lang, Lang::Python | Lang::JsTs) && b == b'@' && i + 1 < n && is_ident_start(bytes[i + 1]) {
            let start = i;
            i += 1;
            while i < n && (is_ident_cont(bytes[i]) || bytes[i] == b'.') {
                i += 1;
            }
            push_merged_span(spans, &line[start..i], fg(COL_ATTR));
            continue;
        }

        // Python triple-quoted strings (optional prefix r/f/b/u)
        if lang == Lang::Python && (b == b'"' || b == b'\'') && i + 2 < n && bytes[i + 1] == b && bytes[i + 2] == b {
            push_merged_span(spans, &line[i..i + 3], fg(COL_STRING));
            i += 3;
            *state = if b == b'"' {
                LexState::TripleDoubleStr
            } else {
                LexState::TripleSingleStr
            };
            continue;
        }

        // Nix indented string `''...''`
        if lang == Lang::Nix && b == b'\'' && i + 1 < n && bytes[i + 1] == b'\'' {
            push_merged_span(spans, "''", fg(COL_STRING));
            i += 2;
            *state = LexState::NixIndentedStr;
            continue;
        }

        // Rust raw string `r"..."` / `r#"..."#` / `br#"..."#`
        if lang == Lang::Rust && (b == b'r' || (b == b'b' && i + 1 < n && bytes[i + 1] == b'r')) {
            let r_pos = if b == b'b' { i + 1 } else { i };
            let mut j = r_pos + 1;
            while j < n && bytes[j] == b'#' {
                j += 1;
            }
            if j < n && bytes[j] == b'"' {
                let hashes = j - (r_pos + 1);
                push_merged_span(spans, &line[i..j + 1], fg(COL_STRING));
                i = j + 1;
                *state = LexState::RustRawStr { hashes };
                continue;
            }
        }

        // JS/TS/Go backtick template/raw strings
        if matches!(lang, Lang::JsTs | Lang::Go) && b == b'`' {
            push_merged_span(spans, "`", fg(COL_STRING));
            i += 1;
            *state = LexState::BacktickStr;
            continue;
        }

        // Double-quoted strings
        if b == b'"' {
            let end = scan_quoted(bytes, i, b'"');
            push_merged_span(spans, &line[i..end], fg(COL_STRING));
            i = end;
            continue;
        }

        // Single-quoted strings / chars / Rust lifetimes
        if b == b'\'' {
            if lang == Lang::Rust {
                // Distinguish char literal `'a'`, `'\n'`, `'\u{...}'` from lifetime `'a` / `'static`
                if i + 2 < n && bytes[i + 1] == b'\\' {
                    let end = scan_quoted(bytes, i, b'\'');
                    push_merged_span(spans, &line[i..end], fg(COL_STRING));
                    i = end;
                    continue;
                }
                if let Some(ch) = line[i + 1..].chars().next() {
                    let after = i + 1 + ch.len_utf8();
                    if after < n && bytes[after] == b'\'' {
                        push_merged_span(spans, &line[i..after + 1], fg(COL_STRING));
                        i = after + 1;
                        continue;
                    }
                }
                if i + 1 < n && is_ident_start(bytes[i + 1]) {
                    let start = i;
                    i += 1;
                    while i < n && is_ident_cont(bytes[i]) {
                        i += 1;
                    }
                    push_merged_span(spans, &line[start..i], fg(COL_ATTR));
                    continue;
                }
            } else if lang != Lang::Nix {
                let end = scan_quoted(bytes, i, b'\'');
                push_merged_span(spans, &line[i..end], fg(COL_STRING));
                i = end;
                continue;
            }
        }

        // Numbers
        if b.is_ascii_digit() {
            let end = scan_number(bytes, i);
            push_merged_span(spans, &line[i..end], fg(COL_NUMBER));
            i = end;
            continue;
        }

        // Identifiers, keywords, types, constants, macros, function calls
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let word = &line[start..i];

            // Python string prefix (r"...", f"...", b"...", etc.)
            if lang == Lang::Python
                && word.len() <= 2
                && word.bytes().all(|c| matches!(c, b'r' | b'R' | b'f' | b'F' | b'b' | b'B' | b'u' | b'U'))
                && i < n
                && (bytes[i] == b'"' || bytes[i] == b'\'')
            {
                let q = bytes[i];
                if i + 2 < n && bytes[i + 1] == q && bytes[i + 2] == q {
                    push_merged_span(spans, &line[start..i + 3], fg(COL_STRING));
                    i += 3;
                    *state = if q == b'"' {
                        LexState::TripleDoubleStr
                    } else {
                        LexState::TripleSingleStr
                    };
                } else {
                    let end = scan_quoted(bytes, i, q);
                    push_merged_span(spans, &line[start..end], fg(COL_STRING));
                    i = end;
                }
                continue;
            }

            // Rust macro invocation `foo!`
            if lang == Lang::Rust && i < n && bytes[i] == b'!' && (i + 1 == n || bytes[i + 1] != b'=') {
                i += 1;
                push_merged_span(spans, &line[start..i], fg(COL_ATTR));
                continue;
            }

            let style = if lang == Lang::Sql {
                if is_word_in_icase(word, lang_keywords(lang)) {
                    fg(COL_KEYWORD)
                } else if is_word_in_icase(word, lang_types(lang)) {
                    fg(COL_TYPE)
                } else if is_word_in_icase(word, lang_constants(lang)) {
                    fg(COL_NUMBER)
                } else if i < n && bytes[i] == b'(' {
                    fg(COL_FUNC)
                } else {
                    plain_style()
                }
            } else if is_word_in(word, lang_keywords(lang)) {
                fg(COL_KEYWORD)
            } else if is_word_in(word, lang_constants(lang)) {
                fg(COL_NUMBER)
            } else if is_word_in(word, lang_types(lang)) {
                fg(COL_TYPE)
            } else if i < n && bytes[i] == b'(' {
                fg(COL_FUNC)
            } else if word.len() >= 2
                && word.bytes().next().is_some_and(|c| c.is_ascii_uppercase())
                && word.bytes().any(|c| c.is_ascii_lowercase())
            {
                fg(COL_TYPE)
            } else {
                plain_style()
            };
            push_merged_span(spans, word, style);
            continue;
        }

        let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
        push_merged_span(spans, &line[i..i + ch_len], plain_style());
        i += ch_len;
    }
}

/// Highlights multi-line source code using our in-tree lexer, maintaining multi-line parser
/// state across lines. All returned spans strictly use `Color::Reset` background.
pub fn highlight_code(code: &str, lang_or_ext: &str) -> Vec<Vec<Span<'static>>> {
    if code.is_empty() {
        return Vec::new();
    }
    if exceeds_highlight_limits(code) {
        return plain_code_lines(code);
    }
    let Some(lang) = resolve_lang(lang_or_ext) else {
        return plain_code_lines(code);
    };

    let mut state = LexState::Normal;
    let mut out = Vec::new();
    for raw_line in code.lines() {
        let line = raw_line.trim_end_matches('\r');
        let mut line_spans = Vec::new();
        if !line.is_empty() {
            match lang {
                Lang::Diff => highlight_diff_line(line, &mut line_spans),
                Lang::Markdown => highlight_markdown_line(line, &mut line_spans),
                Lang::Json => highlight_json_line(line, &mut line_spans),
                Lang::Toml => highlight_toml_yaml_line(line, true, &mut line_spans),
                Lang::Yaml => highlight_toml_yaml_line(line, false, &mut line_spans),
                Lang::Bash => highlight_bash_line(line, &mut line_spans),
                Lang::Rust | Lang::Nix | Lang::Cpp | Lang::Python | Lang::JsTs | Lang::Go
                | Lang::Sql => highlight_code_line(line, lang, &mut state, &mut line_spans),
            }
        }
        out.push(line_spans);
    }
    out
}

/// Highlights a single-line bash command with the `"sh"` syntax and `Color::Reset` background.
pub fn highlight_bash(cmd: &str) -> Vec<Span<'static>> {
    if cmd.is_empty() {
        return Vec::new();
    }
    let single = if cmd.contains('\n') || cmd.contains('\r') {
        cmd.replace("\r\n", " ").replace(['\n', '\r'], " ")
    } else {
        cmd.to_string()
    };
    highlight_code(&single, "sh")
        .into_iter()
        .next()
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Markdown Renderer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ListKind {
    Unordered,
    Ordered(u64),
}

struct TableBuilder {
    header: Vec<Vec<Span<'static>>>,
    rows: Vec<Vec<Vec<Span<'static>>>>,
    cur_row: Vec<Vec<Span<'static>>>,
    cur_cell: Vec<Span<'static>>,
}

impl TableBuilder {
    fn new() -> Self {
        Self {
            header: Vec::new(),
            rows: Vec::new(),
            cur_row: Vec::new(),
            cur_cell: Vec::new(),
        }
    }

    fn finish(self, prefix: &str) -> Vec<Line<'static>> {
        let num_cols = self
            .header
            .len()
            .max(self.rows.iter().map(Vec::len).max().unwrap_or(0));
        if num_cols == 0 {
            return Vec::new();
        }

        let cell_width = |cell: &[Span<'static>]| -> usize {
            cell.iter().map(Span::width).sum()
        };

        let mut widths = vec![1usize; num_cols];
        for (i, cell) in self.header.iter().enumerate() {
            widths[i] = widths[i].max(cell_width(cell));
        }
        for row in &self.rows {
            for (i, cell) in row.iter().enumerate() {
                widths[i] = widths[i].max(cell_width(cell));
            }
        }

        let sep_style = fg(Color::DarkGray);
        let format_row = |cells: &[Vec<Span<'static>>], bold_row: bool| -> Line<'static> {
            let mut spans: Vec<Span<'static>> = Vec::new();
            if !prefix.is_empty() {
                spans.push(Span::styled(prefix.to_string(), plain_style()));
            }
            for (i, &w) in widths.iter().enumerate() {
                if i > 0 {
                    spans.push(Span::styled(" │ ", sep_style));
                }
                let cell = cells.get(i).map(Vec::as_slice).unwrap_or(&[]);
                let cw = cell_width(cell);
                for sp in cell {
                    let st = if bold_row {
                        sp.style.add_modifier(Modifier::BOLD)
                    } else {
                        sp.style
                    };
                    spans.push(Span::styled(sp.content.clone(), st));
                }
                if w > cw {
                    spans.push(Span::styled(" ".repeat(w - cw), plain_style()));
                }
            }
            Line::from(spans)
        };

        let mut out = Vec::new();
        if !self.header.is_empty() {
            out.push(format_row(&self.header, true));
            let mut rule = String::from(prefix);
            for (i, &w) in widths.iter().enumerate() {
                if i > 0 {
                    rule.push_str("─┼─");
                }
                rule.push_str(&"─".repeat(w));
            }
            out.push(Line::from(Span::styled(rule, sep_style)));
        }
        for row in &self.rows {
            out.push(format_row(row, false));
        }
        out
    }
}

struct MdRenderer<'a> {
    indent: &'a str,
    lines: Vec<Line<'static>>,
    cur_spans: Vec<Span<'static>>,
    cur_line_started: bool,
    need_blank_line: bool,
    style_stack: Vec<Style>,
    list_stack: Vec<ListKind>,
    pending_item_marker: Option<Span<'static>>,
    blockquote_depth: usize,
    in_code_block: bool,
    code_lang: String,
    code_buf: String,
    link_stack: Vec<(String, String)>,
    table: Option<TableBuilder>,
}

impl<'a> MdRenderer<'a> {
    fn new(indent: &'a str) -> Self {
        Self {
            indent,
            lines: Vec::new(),
            cur_spans: Vec::new(),
            cur_line_started: false,
            need_blank_line: false,
            style_stack: vec![plain_style()],
            list_stack: Vec::new(),
            pending_item_marker: None,
            blockquote_depth: 0,
            in_code_block: false,
            code_lang: String::new(),
            code_buf: String::new(),
            link_stack: Vec::new(),
            table: None,
        }
    }

    fn current_style(&self) -> Style {
        let mut st = plain_style();
        for layer in &self.style_stack {
            st = st.patch(*layer);
        }
        st.bg(Color::Reset)
    }

    fn block_prefix_str(&self) -> String {
        let mut s = String::from(self.indent);
        for _ in 0..self.blockquote_depth {
            s.push_str("│ ");
        }
        if !self.list_stack.is_empty() {
            s.push_str(&"  ".repeat(self.list_stack.len().saturating_sub(1)));
        }
        s
    }

    fn emit_blank_if_needed(&mut self) {
        if self.need_blank_line && !self.lines.is_empty() {
            let last_is_blank = self
                .lines
                .last()
                .is_some_and(|l| l.spans.iter().all(|s| s.content.trim().is_empty()));
            if !last_is_blank {
                self.lines.push(Line::from(""));
            }
        }
        self.need_blank_line = false;
    }

    fn start_line_if_needed(&mut self) {
        if self.cur_line_started {
            return;
        }
        self.cur_line_started = true;
        if !self.indent.is_empty() {
            self.cur_spans
                .push(Span::styled(self.indent.to_string(), plain_style()));
        }
        for _ in 0..self.blockquote_depth {
            self.cur_spans
                .push(Span::styled("│ ", fg(Color::DarkGray)));
        }
        let depth = self.list_stack.len();
        if depth > 1 {
            self.cur_spans
                .push(Span::styled("  ".repeat(depth - 1), plain_style()));
        }
        if let Some(marker) = self.pending_item_marker.take() {
            self.cur_spans.push(marker);
        } else if depth > 0 {
            self.cur_spans.push(Span::styled("  ", plain_style()));
        }
    }

    fn flush_line(&mut self) {
        if self.cur_line_started || !self.cur_spans.is_empty() {
            let spans = std::mem::take(&mut self.cur_spans);
            self.lines.push(Line::from(spans));
            self.cur_line_started = false;
        }
    }

    fn push_span(&mut self, text: String, style: Style) {
        if text.is_empty() {
            return;
        }
        if let Some(tbl) = self.table.as_mut() {
            push_merged_span(&mut tbl.cur_cell, &text, style.bg(Color::Reset));
            return;
        }
        self.start_line_if_needed();
        push_merged_span(&mut self.cur_spans, &text, style.bg(Color::Reset));
    }

    fn push_text(&mut self, txt: &str) {
        if let Some((_, label)) = self.link_stack.last_mut() {
            label.push_str(txt);
        }
        let style = self.current_style();
        if self.table.is_some() {
            let clean = txt.replace('\n', " ");
            self.push_span(clean, style);
            return;
        }
        for (i, part) in txt.split('\n').enumerate() {
            if i > 0 {
                self.flush_line();
            }
            if !part.is_empty() {
                self.push_span(part.to_string(), style);
            }
        }
    }

    fn handle_event(&mut self, ev: Event<'_>) {
        match ev {
            Event::Start(tag) => match tag {
                Tag::Heading { level, .. } => {
                    self.flush_line();
                    self.emit_blank_if_needed();
                    let style = match level {
                        HeadingLevel::H1 => fg_bold(Color::Cyan),
                        HeadingLevel::H2 => fg_bold(Color::Blue),
                        _ => fg_bold(Color::Reset),
                    };
                    self.style_stack.push(style);
                }
                Tag::Paragraph => {
                    self.flush_line();
                    if self.pending_item_marker.is_none() {
                        self.emit_blank_if_needed();
                    } else {
                        self.need_blank_line = false;
                    }
                }
                Tag::BlockQuote(_) => {
                    self.flush_line();
                    self.emit_blank_if_needed();
                    self.blockquote_depth += 1;
                    self.style_stack
                        .push(fg(Color::Gray).add_modifier(Modifier::ITALIC));
                }
                Tag::CodeBlock(kind) => {
                    self.flush_line();
                    self.emit_blank_if_needed();
                    self.in_code_block = true;
                    self.code_buf.clear();
                    self.code_lang = match kind {
                        CodeBlockKind::Fenced(info) => info
                            .trim()
                            .split(|c: char| c.is_whitespace() || c == ',' || c == '{')
                            .next()
                            .unwrap_or("")
                            .to_string(),
                        CodeBlockKind::Indented => String::new(),
                    };
                }
                Tag::List(first) => {
                    self.flush_line();
                    if self.list_stack.is_empty() {
                        self.emit_blank_if_needed();
                    }
                    let kind = match first {
                        Some(start) => ListKind::Ordered(start),
                        None => ListKind::Unordered,
                    };
                    self.list_stack.push(kind);
                }
                Tag::Item => {
                    self.flush_line();
                    self.need_blank_line = false;
                    let marker = match self.list_stack.last_mut() {
                        Some(ListKind::Ordered(n)) => {
                            let cur = *n;
                            *n += 1;
                            Span::styled(format!("{cur}. "), fg(Color::Cyan))
                        }
                        _ => Span::styled("- ", fg(Color::Cyan)),
                    };
                    self.pending_item_marker = Some(marker);
                }
                Tag::Emphasis => {
                    self.style_stack
                        .push(Style::default().add_modifier(Modifier::ITALIC));
                }
                Tag::Strong => {
                    self.style_stack
                        .push(Style::default().add_modifier(Modifier::BOLD));
                }
                Tag::Strikethrough => {
                    self.style_stack
                        .push(Style::default().add_modifier(Modifier::CROSSED_OUT));
                }
                Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. } => {
                    self.style_stack
                        .push(fg(Color::Cyan).add_modifier(Modifier::UNDERLINED));
                    self.link_stack
                        .push((dest_url.into_string(), String::new()));
                }
                Tag::Table(_) => {
                    self.flush_line();
                    self.emit_blank_if_needed();
                    self.table = Some(TableBuilder::new());
                }
                Tag::TableHead | Tag::TableRow => {
                    if let Some(tbl) = self.table.as_mut() {
                        tbl.cur_row.clear();
                    }
                }
                Tag::TableCell => {
                    if let Some(tbl) = self.table.as_mut() {
                        tbl.cur_cell.clear();
                    }
                }
                _ => {}
            },
            Event::End(tag_end) => match tag_end {
                TagEnd::Heading(_) => {
                    self.flush_line();
                    self.style_stack.pop();
                    self.need_blank_line = true;
                }
                TagEnd::Paragraph => {
                    self.flush_line();
                    self.need_blank_line = true;
                }
                TagEnd::BlockQuote(_) => {
                    self.flush_line();
                    self.blockquote_depth = self.blockquote_depth.saturating_sub(1);
                    self.style_stack.pop();
                    self.need_blank_line = true;
                }
                TagEnd::CodeBlock => {
                    self.in_code_block = false;
                    let prefix = self.block_prefix_str();
                    let list_pad = if !self.list_stack.is_empty() {
                        "  "
                    } else {
                        ""
                    };
                    let full_prefix = format!("{prefix}{list_pad}");
                    let header = if self.code_lang.is_empty() {
                        format!("{full_prefix}────────")
                    } else {
                        format!("{full_prefix}─── {} ───", self.code_lang)
                    };
                    self.lines
                        .push(Line::from(Span::styled(header, fg(Color::DarkGray))));

                    let code_lines = highlight_code(&self.code_buf, &self.code_lang);
                    for spans in code_lines {
                        let mut row = Vec::with_capacity(spans.len() + 2);
                        if !full_prefix.is_empty() {
                            row.push(Span::styled(full_prefix.clone(), fg(Color::DarkGray)));
                        }
                        row.push(Span::styled("│ ", fg(Color::DarkGray)));
                        row.extend(spans);
                        self.lines.push(Line::from(row));
                    }
                    self.lines.push(Line::from(Span::styled(
                        format!("{full_prefix}────────"),
                        fg(Color::DarkGray),
                    )));
                    self.code_buf.clear();
                    self.code_lang.clear();
                    self.need_blank_line = true;
                }
                TagEnd::List(_) => {
                    self.flush_line();
                    self.list_stack.pop();
                    if self.list_stack.is_empty() {
                        self.need_blank_line = true;
                    }
                }
                TagEnd::Item => {
                    self.flush_line();
                    self.pending_item_marker = None;
                }
                TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => {
                    self.style_stack.pop();
                }
                TagEnd::Link | TagEnd::Image => {
                    self.style_stack.pop();
                    if let Some((url, label)) = self.link_stack.pop()
                        && !url.is_empty()
                        && label.trim() != url
                    {
                        self.push_span(format!(" ({url})"), fg(Color::DarkGray));
                    }
                }
                TagEnd::TableCell => {
                    if let Some(tbl) = self.table.as_mut() {
                        let cell = std::mem::take(&mut tbl.cur_cell);
                        tbl.cur_row.push(cell);
                    }
                }
                TagEnd::TableHead => {
                    if let Some(tbl) = self.table.as_mut() {
                        tbl.header = std::mem::take(&mut tbl.cur_row);
                    }
                }
                TagEnd::TableRow => {
                    if let Some(tbl) = self.table.as_mut() {
                        let row = std::mem::take(&mut tbl.cur_row);
                        tbl.rows.push(row);
                    }
                }
                TagEnd::Table => {
                    if let Some(tbl) = self.table.take() {
                        let prefix = self.block_prefix_str();
                        self.lines.extend(tbl.finish(&prefix));
                        self.need_blank_line = true;
                    }
                }
                _ => {}
            },
            Event::Text(txt) => {
                if self.in_code_block {
                    self.code_buf.push_str(&txt);
                } else {
                    self.push_text(&txt);
                }
            }
            Event::Code(code) => {
                if let Some((_, label)) = self.link_stack.last_mut() {
                    label.push_str(&code);
                }
                self.push_span(code.into_string(), fg(Color::Yellow));
            }
            Event::TaskListMarker(checked) => {
                let (marker, style) = if checked {
                    ("[x] ", fg_bold(Color::Green))
                } else {
                    ("[ ] ", fg(Color::DarkGray))
                };
                self.push_span(marker.to_string(), style);
            }
            Event::SoftBreak | Event::HardBreak => {
                if self.table.is_some() {
                    self.push_span(" ".to_string(), self.current_style());
                } else {
                    self.flush_line();
                }
            }
            Event::Rule => {
                self.flush_line();
                self.emit_blank_if_needed();
                let prefix = self.block_prefix_str();
                self.lines.push(Line::from(Span::styled(
                    format!("{prefix}────────────────"),
                    fg(Color::DarkGray),
                )));
                self.need_blank_line = true;
            }
            Event::Html(html) | Event::InlineHtml(html) => {
                let trimmed = html.trim();
                if !trimmed.is_empty() {
                    self.push_span(trimmed.to_string(), fg(Color::DarkGray));
                }
            }
            _ => {}
        }
    }

    fn finish(mut self) -> Vec<Line<'static>> {
        self.flush_line();
        while self
            .lines
            .last()
            .is_some_and(|l| l.spans.iter().all(|s| s.content.is_empty()))
        {
            self.lines.pop();
        }
        self.lines
    }
}

/// Renders Markdown (completed or partially streamed) into styled `Line`s.
/// Guarantees zero Unicode emoji codepoints and `Color::Reset` background on every span.
pub fn render_markdown(md: &str, indent: &str) -> Vec<Line<'static>> {
    if md.trim().is_empty() {
        return Vec::new();
    }
    let opts = Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TABLES | Options::ENABLE_TASKLISTS;
    let parser = Parser::new_ext(md, opts);
    let mut renderer = MdRenderer::new(indent);
    for ev in parser {
        renderer.handle_event(ev);
    }
    renderer.finish()
}

// ---------------------------------------------------------------------------
// Unified Diff Renderer with Coherent Syntax Highlighting
// ---------------------------------------------------------------------------

fn tint_default_fg(spans: &[Span<'static>], fallback_fg: Color) -> Vec<Span<'static>> {
    spans
        .iter()
        .map(|sp| {
            let style = if matches!(sp.style.fg, None | Some(Color::Reset)) {
                sp.style.fg(fallback_fg).bg(Color::Reset)
            } else {
                sp.style.bg(Color::Reset)
            };
            Span::styled(sp.content.clone(), style)
        })
        .collect()
}

/// Computes a unified diff with 2 lines of context and syntax-highlighted lines (by `path_hint`).
/// All spans strictly use `Color::Reset` background. Truncates cleanly to at most `max_lines`.
pub fn render_diff(
    old: &str,
    new: &str,
    path_hint: Option<&str>,
    indent: &str,
    max_lines: usize,
) -> Vec<Line<'static>> {
    if max_lines == 0 {
        return Vec::new();
    }
    let old_norm = if old.contains('\r') {
        std::borrow::Cow::Owned(old.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        std::borrow::Cow::Borrowed(old)
    };
    let new_norm = if new.contains('\r') {
        std::borrow::Cow::Owned(new.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        std::borrow::Cow::Borrowed(new)
    };

    let lang = path_hint.unwrap_or("");
    let old_hl = highlight_code(&old_norm, lang);
    let new_hl = highlight_code(&new_norm, lang);

    let diff = TextDiff::from_lines(old_norm.as_ref(), new_norm.as_ref());
    let groups = diff.grouped_ops(2);
    if groups.is_empty() {
        return vec![Line::from(Span::styled(
            format!("{indent}(no changes)"),
            fg(Color::DarkGray),
        ))];
    }

    let mut all_lines: Vec<Line<'static>> = Vec::new();
    for group in &groups {
        let Some((first, last)) = group.first().zip(group.last()) else {
            continue;
        };
        let old_start = first.old_range().start + 1;
        let old_len = last.old_range().end - first.old_range().start;
        let new_start = first.new_range().start + 1;
        let new_len = last.new_range().end - first.new_range().start;
        all_lines.push(Line::from(Span::styled(
            format!("{indent}@@ -{old_start},{old_len} +{new_start},{new_len} @@"),
            fg(Color::Cyan),
        )));

        for op in group {
            for change in diff.iter_changes(op) {
                let raw_line = change.value().trim_end_matches(&['\r', '\n'][..]);
                let mut row_spans = Vec::new();
                match change.tag() {
                    ChangeTag::Delete => {
                        row_spans.push(Span::styled(format!("{indent}- "), fg_bold(Color::Red)));
                        if let Some(hl) = change.old_index().and_then(|i| old_hl.get(i)) {
                            row_spans.extend(tint_default_fg(hl, Color::Red));
                        } else if !raw_line.is_empty() {
                            row_spans.push(Span::styled(raw_line.to_string(), fg(Color::Red)));
                        }
                    }
                    ChangeTag::Insert => {
                        row_spans.push(Span::styled(format!("{indent}+ "), fg_bold(Color::Green)));
                        if let Some(hl) = change.new_index().and_then(|i| new_hl.get(i)) {
                            row_spans.extend(tint_default_fg(hl, Color::Green));
                        } else if !raw_line.is_empty() {
                            row_spans.push(Span::styled(raw_line.to_string(), fg(Color::Green)));
                        }
                    }
                    ChangeTag::Equal => {
                        row_spans.push(Span::styled(format!("{indent}  "), fg(Color::DarkGray)));
                        let hl_opt = change
                            .new_index()
                            .and_then(|i| new_hl.get(i))
                            .or_else(|| change.old_index().and_then(|i| old_hl.get(i)));
                        if let Some(hl) = hl_opt {
                            row_spans.extend(hl.iter().cloned());
                        } else if !raw_line.is_empty() {
                            row_spans.push(Span::styled(raw_line.to_string(), plain_style()));
                        }
                    }
                }
                all_lines.push(Line::from(row_spans));
            }
        }
    }

    if all_lines.len() > max_lines {
        let keep = max_lines.saturating_sub(1);
        let remaining = all_lines.len() - keep;
        all_lines.truncate(keep);
        all_lines.push(Line::from(Span::styled(
            format!("{indent}… (+{remaining} more diff lines)"),
            fg(Color::DarkGray),
        )));
    }
    all_lines
}

// ---------------------------------------------------------------------------
// Approval Modal Message Renderer
// ---------------------------------------------------------------------------

fn render_bash_approval(message: &str) -> Text<'static> {
    let raw_lines: Vec<&str> = message.lines().collect();
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut i = 0usize;

    while i < raw_lines.len() {
        let line = raw_lines[i];
        if let Some(first_cmd) = line.strip_prefix("$ ") {
            let mut cmd_lines = vec![first_cmd];
            i += 1;
            while i < raw_lines.len() && !raw_lines[i].is_empty() {
                cmd_lines.push(raw_lines[i]);
                i += 1;
            }
            let cmd_block = cmd_lines.join("\n");
            let hl_lines = highlight_code(&cmd_block, "sh");
            if hl_lines.is_empty() {
                out.push(Line::from(Span::styled("$ ", fg_bold(Color::Magenta))));
            } else {
                for (idx, spans) in hl_lines.into_iter().enumerate() {
                    let mut row = Vec::with_capacity(spans.len() + 1);
                    if idx == 0 {
                        row.push(Span::styled("$ ", fg_bold(Color::Magenta)));
                    } else {
                        row.push(Span::styled("  ", plain_style()));
                    }
                    row.extend(spans);
                    out.push(Line::from(row));
                }
            }
            continue;
        }

        if line.is_empty() {
            out.push(Line::from(""));
        } else if line.starts_with("Sandbox") {
            out.push(Line::from(Span::styled(
                line.to_string(),
                fg_bold(Color::Yellow),
            )));
        } else if let Some(rest) = line.strip_prefix("  + ") {
            out.push(Line::from(vec![
                Span::styled("  + ", fg_bold(Color::Green)),
                Span::styled(rest.to_string(), fg(Color::Green)),
            ]));
        } else if let Some(rest) = line.strip_prefix("  ~ ") {
            out.push(Line::from(vec![
                Span::styled("  ~ ", fg_bold(Color::Yellow)),
                Span::styled(rest.to_string(), fg(Color::Yellow)),
            ]));
        } else if let Some(rest) = line.strip_prefix("  - ") {
            out.push(Line::from(vec![
                Span::styled("  - ", fg_bold(Color::Red)),
                Span::styled(rest.to_string(), fg(Color::Red)),
            ]));
        } else if let Some(rest) = line.strip_prefix("  chmod ") {
            out.push(Line::from(vec![
                Span::styled("  chmod ", fg_bold(Color::Cyan)),
                Span::styled(rest.to_string(), fg(Color::Cyan)),
            ]));
        } else if line.starts_with("  … ") {
            out.push(Line::from(Span::styled(
                line.to_string(),
                fg(Color::DarkGray),
            )));
        } else if i == 0 {
            out.push(Line::from(Span::styled(
                line.to_string(),
                fg_bold(Color::Reset),
            )));
        } else {
            out.push(Line::from(Span::styled(line.to_string(), plain_style())));
        }
        i += 1;
    }

    Text::from(out)
}

fn render_edit_approval(prompt: &ApprovalPrompt) -> Text<'static> {
    let path_hint = prompt
        .title
        .strip_prefix("Approve edit:")
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "(unknown path)");

    let raw_lines: Vec<&str> = prompt.message.lines().collect();
    let total_edits = raw_lines.iter().filter(|&&l| l == "--- old ---").count().max(1);
    let per_edit_cap = (16 / total_edits).max(4);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut i = 0usize;
    let mut remaining_diff_budget = 16usize;

    while i < raw_lines.len() {
        let line = raw_lines[i];
        if line == "--- old ---" {
            i += 1;
            let mut old_lines = Vec::new();
            while i < raw_lines.len() && raw_lines[i] != "+++ new +++" {
                old_lines.push(raw_lines[i]);
                i += 1;
            }
            if i < raw_lines.len() && raw_lines[i] == "+++ new +++" {
                i += 1;
                let mut new_lines = Vec::new();
                while i < raw_lines.len() {
                    let cur = raw_lines[i];
                    let next_is_old = raw_lines.get(i + 1).copied() == Some("--- old ---");
                    let is_edit_header = cur.starts_with("[edit ") && cur.ends_with(']') && next_is_old;
                    let is_more_footer = i + 1 == raw_lines.len()
                        && cur.starts_with("… (+")
                        && cur.ends_with("more edit(s))");
                    if cur == "--- old ---" || is_edit_header || is_more_footer {
                        break;
                    }
                    new_lines.push(cur);
                    i += 1;
                }
                let budget = remaining_diff_budget.min(per_edit_cap);
                if budget > 0 {
                    let old_block = old_lines.join("\n");
                    let new_block = new_lines.join("\n");
                    let diff_lines =
                        render_diff(&old_block, &new_block, path_hint, "  ", budget);
                    remaining_diff_budget = remaining_diff_budget.saturating_sub(diff_lines.len());
                    out.extend(diff_lines);
                } else {
                    out.push(Line::from(Span::styled(
                        "  … (diff truncated)",
                        fg(Color::DarkGray),
                    )));
                }
                continue;
            }
            // Malformed block without `+++ new +++`: fall back cleanly.
            out.push(Line::from(Span::styled("--- old ---", fg(Color::DarkGray))));
            for ol in old_lines {
                out.push(Line::from(Span::styled(ol.to_string(), plain_style())));
            }
            continue;
        }

        if i == 0 {
            out.push(Line::from(Span::styled(
                line.to_string(),
                fg_bold(Color::Reset),
            )));
        } else if line.starts_with("[edit ") && line.ends_with(']') {
            out.push(Line::from(Span::styled(
                line.to_string(),
                fg_bold(Color::Magenta),
            )));
        } else if line.starts_with("… (+") {
            out.push(Line::from(Span::styled(
                line.to_string(),
                fg(Color::DarkGray),
            )));
        } else {
            out.push(Line::from(Span::styled(line.to_string(), plain_style())));
        }
        i += 1;
    }

    Text::from(out)
}

/// Renders an `ApprovalPrompt` body with syntax highlighting for bash commands, sandbox write
/// summaries (`+`/`~`/`-`/`chmod`), and unified syntax-highlighted diffs for `edit` prompts.
pub fn render_approval_message(prompt: &ApprovalPrompt) -> Text<'static> {
    if prompt.tool_name == "bash" || prompt.title == "Approve bash command" {
        return render_bash_approval(&prompt.message);
    }
    if prompt.tool_name == "edit" || prompt.title.starts_with("Approve edit:") {
        return render_edit_approval(prompt);
    }
    let lines: Vec<Line<'static>> = prompt
        .message
        .lines()
        .enumerate()
        .map(|(i, l)| {
            let st = if i == 0 {
                fg_bold(Color::Reset)
            } else {
                plain_style()
            };
            Line::from(Span::styled(l.to_string(), st))
        })
        .collect();
    Text::from(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::gate::{describe_bash_with_sandbox, describe_tool_call};
    use serde_json::json;

    fn is_emoji_codepoint(c: char) -> bool {
        let cp = c as u32;
        matches!(
            cp,
            0x1F000..=0x1FFFF
                | 0x2600..=0x27BF
                | 0x2300..=0x23FF
                | 0x2B00..=0x2BFF
                | 0x25B6
                | 0x25C0
                | 0x2139
                | 0xFE0F
                | 0x200D
        )
    }

    fn lines_to_string(lines: &[Line<'_>]) -> String {
        lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn assert_invariants(lines: &[Line<'_>]) {
        for (li, line) in lines.iter().enumerate() {
            for sp in &line.spans {
                assert_eq!(
                    sp.style.bg,
                    Some(Color::Reset),
                    "line {li} span {:?} has non-Reset bg {:?}",
                    sp.content,
                    sp.style.bg
                );
                for ch in sp.content.chars() {
                    assert!(
                        !is_emoji_codepoint(ch),
                        "line {li} contains forbidden emoji U+{:04X} ({ch:?})",
                        ch as u32
                    );
                }
            }
        }
    }

    #[test]
    fn markdown_renders_rich_elements_fences_streaming_and_invariants() {
        let md = "\
# Top Heading

## Sub Heading

Plain **bold**, *italic*, ~~strike~~, and `inline_code` with a [link](https://example.com).

- bullet one
- [x] finished task
- [ ] pending task
  1. nested one
  2. nested two

> Quoted wisdom

---

| Tool | Kind |
| ---- | ---- |
| `read` | ro |
| `edit` | rw |

```rust
fn add(a: i32, b: i32) -> i32 {
    // comment
    a + b
}
```

```bash
rg -n \"needle\" src/ | head -n 5
```
";
        let lines = render_markdown(md, "  ");
        assert_invariants(&lines);
        let text = lines_to_string(&lines);

        assert!(text.contains("Top Heading"));
        assert!(text.contains("Sub Heading"));
        assert!(text.contains("bold"));
        assert!(text.contains("italic"));
        assert!(text.contains("strike"));
        assert!(text.contains("inline_code"));
        assert!(text.contains("link (https://example.com)"));
        assert!(text.contains("[x] finished task"));
        assert!(text.contains("[ ] pending task"));
        assert!(text.contains("1. nested one"));
        assert!(text.contains("│ Quoted wisdom"));
        assert!(text.contains("────────────────"));
        assert!(text.contains("Tool"));
        assert!(text.contains("─┼─"));
        assert!(text.contains("─── rust ───"));
        assert!(text.contains("─── bash ───"));

        // Verify actual distinct styles were emitted
        let has_bold_cyan = lines.iter().flat_map(|l| &l.spans).any(|s| {
            s.content.contains("Top Heading")
                && s.style.fg == Some(Color::Cyan)
                && s.style.add_modifier.contains(Modifier::BOLD)
        });
        assert!(has_bold_cyan, "expected H1 to be bold cyan");

        let has_strike = lines.iter().flat_map(|l| &l.spans).any(|s| {
            s.content.contains("strike")
                && s.style.add_modifier.contains(Modifier::CROSSED_OUT)
        });
        assert!(has_strike, "expected strikethrough modifier");

        let has_inline_code_color = lines.iter().flat_map(|l| &l.spans).any(|s| {
            s.content.contains("inline_code") && s.style.fg == Some(Color::Yellow)
        });
        assert!(has_inline_code_color, "expected yellow inline code");

        let has_rgb_syntax = lines
            .iter()
            .flat_map(|l| &l.spans)
            .any(|s| matches!(s.style.fg, Some(Color::Rgb(_, _, _))));
        assert!(has_rgb_syntax, "expected RGB syntax-highlighted code spans");

        // Unclosed streaming fence should still highlight live without glitching
        let streaming_md = "Partial reply:\n\n```rust\nlet x = \"hello\";\nfn main() {";
        let stream_lines = render_markdown(streaming_md, "  ");
        assert_invariants(&stream_lines);
        let stream_text = lines_to_string(&stream_lines);
        assert!(stream_text.contains("─── rust ───"));
        assert!(stream_text.contains("fn main() {"));
        assert!(
            stream_lines
                .iter()
                .flat_map(|l| &l.spans)
                .any(|s| matches!(s.style.fg, Some(Color::Rgb(_, _, _)))),
            "expected syntax highlighting inside unclosed streaming code block"
        );
    }

    #[test]
    fn highlight_bash_produces_multi_color_spans_with_reset_bg() {
        let spans = highlight_bash(r#"rg -n "foo" src/ | head -n 5"#);
        assert!(!spans.is_empty());
        let joined: String = spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(joined, r#"rg -n "foo" src/ | head -n 5"#);

        let mut distinct_fg = std::collections::HashSet::new();
        for sp in &spans {
            assert_eq!(sp.style.bg, Some(Color::Reset));
            distinct_fg.insert(sp.style.fg);
        }
        assert!(
            distinct_fg.len() >= 2,
            "expected multi-color spans for bash command, got {:?}",
            spans
        );
    }

    #[test]
    fn render_diff_highlights_code_and_truncates_large_diffs() {
        let old_rs = "fn greet() {\n    let who = \"world\";\n    println!(\"hi {who}\");\n}\n";
        let new_rs = "fn greet() {\n    let who = \"chardx\";\n    let n = 42;\n    println!(\"hi {who} {n}\");\n}\n";
        let diff_lines = render_diff(old_rs, new_rs, Some("src/main.rs"), "  ", 20);
        assert_invariants(&diff_lines);
        let txt = lines_to_string(&diff_lines);
        assert!(txt.contains("@@ "), "missing hunk header: {txt}");
        assert!(txt.contains("  - "), "missing delete gutter: {txt}");
        assert!(txt.contains("  + "), "missing insert gutter: {txt}");

        let has_red_del = diff_lines
            .iter()
            .flat_map(|l| &l.spans)
            .any(|s| s.content == "  - " && s.style.fg == Some(Color::Red));
        let has_green_add = diff_lines
            .iter()
            .flat_map(|l| &l.spans)
            .any(|s| s.content == "  + " && s.style.fg == Some(Color::Green));
        let has_rgb_code = diff_lines
            .iter()
            .flat_map(|l| &l.spans)
            .any(|s| matches!(s.style.fg, Some(Color::Rgb(_, _, _))));
        assert!(has_red_del && has_green_add && has_rgb_code);

        // Python diff
        let py_diff = render_diff("def f():\n    return 1\n", "def f():\n    return 2\n", Some("a.py"), "", 10);
        assert_invariants(&py_diff);
        assert!(
            py_diff
                .iter()
                .flat_map(|l| &l.spans)
                .any(|s| matches!(s.style.fg, Some(Color::Rgb(_, _, _))))
        );

        // Truncation of huge diff
        let big_old: String = (0..50).map(|i| format!("line {i}\n")).collect();
        let big_new: String = (0..50).map(|i| format!("changed {i}\n")).collect();
        let trunc = render_diff(&big_old, &big_new, Some("notes.txt"), "  ", 6);
        assert_invariants(&trunc);
        assert_eq!(trunc.len(), 6);
        let last = lines_to_string(&trunc[5..]);
        assert!(last.contains("… (+") && last.contains("more diff lines)"), "{last}");
    }

    #[test]
    fn render_approval_message_styles_bash_sandbox_and_edit_diffs() {
        let bash_prompt = describe_bash_with_sandbox(
            &json!({ "command": "echo hi > a.txt && rm old.txt" }),
            "Sandbox detected 4 filesystem change(s):\n  + a.txt\n  ~ b.txt\n  - old.txt\n  chmod run.sh",
        );
        let bash_text = render_approval_message(&bash_prompt);
        assert_invariants(&bash_text.lines);
        let flat = lines_to_string(&bash_text.lines);
        assert!(flat.contains("$ echo hi > a.txt && rm old.txt"));
        assert!(flat.contains("+ a.txt"));

        let check_color = |needle: &str, color: Color| {
            bash_text
                .lines
                .iter()
                .flat_map(|l| &l.spans)
                .any(|s| s.content.contains(needle) && s.style.fg == Some(color))
        };
        assert!(check_color("  + ", Color::Green));
        assert!(check_color("  ~ ", Color::Yellow));
        assert!(check_color("  - ", Color::Red));
        assert!(check_color("  chmod ", Color::Cyan));
        assert!(check_color("Sandbox detected", Color::Yellow));

        let edit_prompt = describe_tool_call(
            "edit",
            &json!({
                "path": "src/lib.rs",
                "edits": [{
                    "oldText": "pub fn version() -> u32 {\n    1\n}",
                    "newText": "pub fn version() -> u32 {\n    2\n}"
                }]
            }),
        );
        let edit_text = render_approval_message(&edit_prompt);
        assert_invariants(&edit_text.lines);
        let edit_flat = lines_to_string(&edit_text.lines);
        assert!(edit_flat.contains("Apply edit to src/lib.rs?"));
        assert!(edit_flat.contains("@@ "), "expected unified diff hunk: {edit_flat}");
        assert!(edit_flat.contains("  - "), "expected delete marker: {edit_flat}");
        assert!(edit_flat.contains("  + "), "expected insert marker: {edit_flat}");
        assert!(
            edit_text
                .lines
                .iter()
                .flat_map(|l| &l.spans)
                .any(|s| matches!(s.style.fg, Some(Color::Rgb(_, _, _)))),
            "expected syntax-highlighted diff spans in edit approval modal"
        );
    }

    #[test]
    fn oversized_input_triggers_guardrail_fallback() {
        let huge = "let x = 1;\n".repeat(30_000); // > 256 KiB and > 4,000 lines
        assert!(huge.len() > MAX_HIGHLIGHT_BYTES);
        let lines = highlight_code(&huge, "rs");
        assert_eq!(lines.len(), 30_000);
        // Plain fallback: no RGB spans, strictly Reset fg/bg
        assert!(lines[0].iter().all(|s| s.style == plain_style()));

        let long_line = "a".repeat(MAX_HIGHLIGHT_LINE_BYTES + 128);
        let long_res = highlight_code(&long_line, "rs");
        assert_eq!(long_res.len(), 1);
        assert!(long_res[0].iter().all(|s| s.style == plain_style()));
    }

    #[test]
    fn language_aliases_and_unknown_fallback() {
        for (lang, sample) in [
            ("rust", "#[derive(Debug)]\nfn main() { let s = r#\"hi\"#; println!(\"{s}\"); }"),
            ("nix", "{ pkgs }: let x = ''\n  hello\n''; in pkgs.mkShell { inherit x; }"),
            ("hip", "#include <hip/hip_runtime.h>\n__global__ void k(float* x) { /* multi\nline */ x[threadIdx.x] = 1.0f; }"),
            ("cuda", "__device__ int add(int a, int b) { return a + b; }"),
            ("bash", "echo \"hi\" | grep -n $HOME"),
            ("python", "@dec\ndef f(x: int) -> str:\n    \"\"\"doc\n    line\"\"\"\n    return f\"{x}\""),
            ("c++", "int main() { return 0; }"),
            ("json", "{\"k\": 123, \"ok\": true}"),
            ("yaml", "name: chardx\nenabled: true"),
            ("sql", "SELECT id FROM users WHERE active = 1; -- note"),
            ("ts", "const x: string = `hello`;"),
            ("go", "package main\nfunc main() { s := `raw` }"),
            ("toml", "[package]\nname = \"chardx\"\n# comment"),
            ("markdown", "# Title\nUse `code` and **bold**"),
            ("diff", "--- a.rs\n+++ b.rs\n@@ -1 +1 @@\n-old\n+new"),
        ] {
            let hl = highlight_code(sample, lang);
            assert!(!hl.is_empty(), "empty highlight for {lang}");
            let has_rgb = hl
                .iter()
                .flatten()
                .any(|s| matches!(s.style.fg, Some(Color::Rgb(_, _, _))));
            assert!(has_rgb, "expected syntax colors for {lang}");
            // Verify exact text preservation & Reset bg across every highlighted line
            let joined: Vec<String> = hl
                .iter()
                .map(|row| row.iter().map(|s| s.content.as_ref()).collect())
                .collect();
            let orig: Vec<&str> = sample.lines().collect();
            assert_eq!(joined, orig, "text altered for {lang}");
            assert!(
                hl.iter().flatten().all(|s| s.style.bg == Some(Color::Reset)),
                "non-Reset bg for {lang}"
            );
        }

        // Multi-line block comment (including nested Rust comments & empty lines) and UTF-8 escapes
        let comment_hl = highlight_code("/* outer /* inner */\n\nstill */ fn ok() {}", "rs");
        assert_eq!(comment_hl.len(), 3);
        assert!(comment_hl[1].is_empty());
        assert!(comment_hl[2].iter().any(|s| s.content == "still */" && s.style.fg == Some(COL_COMMENT)));
        assert!(comment_hl[2].iter().any(|s| s.content == "fn" && s.style.fg == Some(COL_KEYWORD)));

        // Non-ASCII chars immediately after backslash in multi-line strings must never panic
        for (lang, sample) in [
            ("python", "s = \"\"\"\\é\n\nend\"\"\"\nx = 1"),
            ("python", "s = '''\\🚀'''\ny = 2"),
            ("ts", "const s = `\\é\n\n\\🚀`;\nlet n = 1;"),
            ("nix", "''\n''\\é\n''"),
        ] {
            let hl = highlight_code(sample, lang);
            let orig: Vec<&str> = sample.lines().collect();
            assert_eq!(hl.len(), orig.len(), "line count mismatch for {lang}");
            let joined: Vec<String> = hl
                .iter()
                .map(|row| row.iter().map(|s| s.content.as_ref()).collect())
                .collect();
            assert_eq!(joined, orig, "UTF-8 escape text altered for {lang}");
            assert!(
                hl.iter().flatten().all(|s| s.style.bg == Some(Color::Reset)),
                "non-Reset bg on UTF-8 escape for {lang}"
            );
        }

        // Unknown language falls back cleanly to plain Reset-styled lines without panicking.
        let plain = highlight_code("hello world\nsecond line", "totally_unknown_lang_xyz");
        assert_eq!(plain.len(), 2);
        assert!(plain.iter().flatten().all(|s| s.style == plain_style()));
    }

    #[test]
    fn tui_renders_markdown_highlighted_tools_bang_and_edit_modal_with_reset_bg() {
        use crate::client::{ClientMetrics, ClientToolCall};
        use crate::manager::LoadProgressSnapshot;
        use crate::tui::session::{NoticeLevel, SessionEntry};
        use crate::tui::term::vterm::VirtualTerminal;
        use crate::tui::term::{BufferSink, InlineRenderer};
        use crate::tui::ui::{
            ActiveModal, ApprovalModalCache, StreamingView, UiViewState, render_inline_frame,
        };

        let entries = vec![
            SessionEntry::User {
                text: "Ran `git status -sb`\n```\n## main\n```".into(),
            },
            SessionEntry::Notice {
                text: "$ ls -la src/\nmain.rs".into(),
                level: NoticeLevel::Info,
            },
            SessionEntry::Assistant {
                response_id: Some("resp_md".into()),
                reasoning: String::new(),
                text: "# Summary\n\nUpdated `main.rs`:\n\n```rust\nfn main() {\n    println!(\"ok\");\n}\n```".into(),
                tool_calls: vec![
                    ClientToolCall {
                        fc_id: "fc_1".into(),
                        call_id: "call_1".into(),
                        name: "bash".into(),
                        arguments: r#"{"command":"rg -n \"foo\" src/"}"#.into(),
                    },
                    ClientToolCall {
                        fc_id: "fc_2".into(),
                        call_id: "call_2".into(),
                        name: "edit".into(),
                        arguments: json!({
                            "path": "src/main.rs",
                            "edits": [{ "oldText": "let a = 1;", "newText": "let a = 2;" }]
                        })
                        .to_string(),
                    },
                ],
                stop_reason: "completed".into(),
            },
        ];

        let load_prog = LoadProgressSnapshot::default();
        let metrics = ClientMetrics {
            max_ctx: 32768,
            ..ClientMetrics::default()
        };
        let streaming = StreamingView {
            active: true,
            reasoning: String::new(),
            text: "Streaming:\n\n```rust\nlet v = 42;".into(),
            active_tool: None,
        };

        let mut sink = BufferSink::new(110, 45);
        let mut renderer = InlineRenderer::new();
        let mut modal_cache = ApprovalModalCache::default();
        let mut vt = VirtualTerminal::new(110, 45);

        let st = UiViewState {
            model_id: "qwen4-test",
            thinking_level: "medium",
            engine_loaded: true,
            load_progress: &load_prog,
            metrics: &metrics,
            max_ctx: 32768,
            entries: &entries,
            streaming: &streaming,
            show_thinking: true,
            show_tool_output: false,
            input: "",
            cursor_chars: 0,
            input_scroll_row: 0,
            modal: None,
            tick: 0,
        };
        render_inline_frame(&mut renderer, &mut sink, &st, "s-md", false, &mut modal_cache)
            .unwrap();
        let raw = sink.take_output();
        assert!(
            raw.contains("\x1b[38;2;"),
            "expected RGB syntax-highlighted ANSI codes in rendered TUI"
        );
        vt.feed(&raw);
        assert!(
            !vt.has_non_default_bg,
            "expected strictly Reset bg across transcript and streaming view"
        );

        let flat = vt.full_history().join("\n");
        for ch in flat.chars() {
            assert!(
                !is_emoji_codepoint(ch),
                "emoji found in TUI: U+{:04X}",
                ch as u32
            );
        }
        assert!(flat.contains("Summary"));
        assert!(flat.contains("─── rust ───"));
        assert!(flat.contains("$ bash rg -n \"foo\" src/"));
        assert!(flat.contains("~ edit src/main.rs"));
        assert!(flat.contains("- let a = 1;"));
        assert!(flat.contains("+ let a = 2;"));
        assert!(flat.contains("$ git status -sb"));
        assert!(flat.contains("$ ls -la src/"));

        // Also render an edit approval modal and verify diff & RGB syntax colors appear cleanly
        let edit_modal = ActiveModal::ApproveTool {
            prompt: describe_tool_call(
                "edit",
                &json!({
                    "path": "src/main.rs",
                    "edits": [{ "oldText": "let x = 1;", "newText": "let x = 2;" }]
                }),
            ),
        };
        let idle_stream = StreamingView::default();
        let st_modal = UiViewState {
            model_id: "qwen4-test",
            thinking_level: "medium",
            engine_loaded: true,
            load_progress: &load_prog,
            metrics: &metrics,
            max_ctx: 32768,
            entries: &[],
            streaming: &idle_stream,
            show_thinking: true,
            show_tool_output: false,
            input: "",
            cursor_chars: 0,
            input_scroll_row: 0,
            modal: Some(&edit_modal),
            tick: 0,
        };
        let mut sink2 = BufferSink::new(110, 45);
        let mut renderer2 = InlineRenderer::new();
        let mut vt2 = VirtualTerminal::new(110, 45);
        render_inline_frame(
            &mut renderer2,
            &mut sink2,
            &st_modal,
            "s-modal",
            false,
            &mut modal_cache,
        )
        .unwrap();
        let modal_raw = sink2.take_output();
        assert!(modal_raw.contains("\x1b[38;2;"));
        vt2.feed(&modal_raw);
        let modal_flat = vt2.full_history().join("\n");
        assert!(modal_flat.contains("Approve edit: src/main.rs"));
        assert!(modal_flat.contains("- let x = 1;"));
        assert!(modal_flat.contains("+ let x = 2;"));
    }
}
