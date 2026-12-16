use std::fmt;
use std::path::PathBuf;

fn xdg_dir(env_var: &str, xdg_sub: &str, home_sub: &str, fallback: &str) -> PathBuf {
    if let Ok(xdg) = std::env::var(env_var)
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join(xdg_sub);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join(home_sub);
    }
    PathBuf::from(fallback)
}

pub fn default_cache_dir() -> PathBuf {
    xdg_dir(
        "XDG_CACHE_HOME",
        "qwen4-harness",
        ".cache/qwen4-harness",
        "/tmp/qwen4-harness",
    )
}

pub fn default_weights_dir() -> PathBuf {
    xdg_dir(
        "XDG_DATA_HOME",
        "qwen4",
        ".local/share/qwen4",
        "/var/lib/qwen4",
    )
}

pub fn default_sessions_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("CHARDX_SESSIONS_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    xdg_dir(
        "XDG_DATA_HOME",
        "chardx/sessions",
        ".local/share/chardx/sessions",
        "/tmp/chardx-sessions",
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliError {
    Help(String),
    Version(String),
    Message(String),
}

impl CliError {
    pub fn is_help(&self) -> bool {
        matches!(self, Self::Help(_))
    }

    pub fn is_version(&self) -> bool {
        matches!(self, Self::Version(_))
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Help(s) | Self::Version(s) | Self::Message(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for CliError {}

#[derive(Debug)]
pub struct Cli {
    pub command: Option<Commands>,
    pub chat: ChatArgs,
}

#[derive(Debug)]
pub enum Commands {
    /// Launch interactive coding-agent TUI (default)
    Chat(ChatArgs),
    /// Resume a saved conversation for the current directory (or --all)
    Resume(ResumeArgs),
    /// Run the local stateful OpenAI Responses API daemon (`qwen4-harness` compatible)
    Daemon(Box<DaemonArgs>),
    /// Download and SHA-256 verify Qwen4 Strata weights and tokenizer
    DownloadWeights(DownloadArgs),
}

#[derive(Debug, Clone)]
pub struct ResumeArgs {
    /// List sessions from all directories instead of only the current working directory
    pub all: bool,

    /// Immediately resume the most recent matching session without prompting
    pub last: bool,

    /// Optional session ID (or unique prefix) to resume directly
    pub session: Option<String>,

    pub chat: ChatArgs,
}

#[derive(Debug, Clone)]
pub struct ChatArgs {
    /// Base URL of the local chardx / qwen4-harness daemon
    pub url: String,

    /// Model ID to use
    pub model: String,

    /// Context window size in tokens
    pub context_window: usize,

    /// Max output tokens per turn
    pub max_tokens: usize,

    /// Reasoning effort level (off, low, medium, high, xhigh)
    pub thinking: String,

    /// Comma-separated active built-in tools (default: read,bash,edit,write)
    pub tools: String,

    /// Disable interactive confirmation prompts for write/edit/bash
    pub allow_unconfirmed_writes: bool,

    /// Optional one-shot prompt (headless print mode; fails closed on unconfirmed writes)
    pub print: Option<String>,

    /// Append text to the system prompt
    pub append_system_prompt: Option<String>,

    /// Lease TTL in seconds
    pub lease_ttl_s: u64,

    /// Heartbeat interval in milliseconds
    pub heartbeat_ms: u64,
}

#[derive(Debug, Clone)]
pub struct DaemonArgs {
    /// HTTP bind address
    pub host: String,

    /// HTTP listen port
    pub port: u16,

    /// Path to qwen4-engine binary
    pub engine: String,

    /// Path to Qwen4 .strata checkpoint
    pub model: PathBuf,

    /// Path to Qwen4 tokenizer.json
    pub tokenizer: PathBuf,

    /// Path to PLE GGUF table
    pub ple_gguf: Option<PathBuf>,

    /// Override I/O mode for PLE table (omit to use engine default)
    pub ple_io: Option<String>,

    /// Override storage mode for embed_tokens (omit to use engine default)
    pub embed_io: Option<String>,

    /// Path to MTP drafter .strata checkpoint
    pub mtp: Option<PathBuf>,

    /// Path to Vision .strata checkpoint
    pub vision: Option<PathBuf>,

    /// Override StaticPool memory cap in MiB (omit to use engine default)
    pub pool_mib: Option<usize>,

    /// Override KV cache quantization format (omit to use engine default)
    pub kv: Option<String>,

    /// Override max context window tokens (omit to use engine default)
    pub max_ctx: Option<usize>,

    /// Override prefill chunk size (omit to use engine default)
    pub chunk: Option<usize>,

    /// Override suffix lookup min match (0 disables; omit to use engine default)
    pub lookup: Option<usize>,

    /// Enable branching tree MTP speculative verification (omit to use engine default)
    pub mtp_tree: bool,

    /// Disable branching tree MTP speculative verification (omit to use engine default)
    pub no_mtp_tree: bool,

    /// Override maximum dynamic MTP verify window size (2..=16; omit to use engine default)
    pub mtp_max_n: Option<u16>,

    /// Override dynamic MTP expert cost model tier (omit to use engine default)
    pub mtp_expert_model: Option<String>,

    /// Enable opt-in Section 2 MTP screen head (omit to use engine default)
    pub mtp_screen: bool,

    /// Disable Section 2 MTP screen head (omit to use engine default)
    pub no_mtp_screen: bool,

    /// Model ID advertised by /v1/models
    pub model_id: String,

    /// Default Qwen4 reasoning effort
    pub default_effort: String,

    /// Disk KV/GDN checkpoint directory
    pub cache_dir: PathBuf,

    /// Max disk cache size in GiB
    pub cache_max_gib: f64,

    /// Auto-checkpoint interval in tokens during long tool loops
    pub checkpoint_interval: usize,

    /// Maximum Qwen4 tokens allowed per tool output before middle-truncation (0 = unlimited)
    pub max_tool_output_tokens: usize,

    /// Load model weights immediately on startup instead of waiting for a lease/request
    pub eager_load: bool,

    /// Required free RAM headroom (MiB) above model footprint before loading
    pub ram_headroom_mib: u64,

    /// Override estimated model RAM footprint in MiB (0 = auto-estimate)
    pub required_ram_mib: u64,

    /// Seconds to keep weights loaded after the last client lease closes
    pub lease_grace: f64,

    /// Optional idle unload timeout in seconds even with active leases (0 = disabled)
    pub idle_timeout: f64,

    /// Extra flag passed to qwen4-engine (repeatable)
    pub extra_engine_arg: Vec<String>,

    /// Log level (ERROR, WARN, INFO, DEBUG)
    pub log_level: String,
}

impl DaemonArgs {
    pub fn mtp_tree_override(&self) -> Option<bool> {
        if self.mtp_tree {
            Some(true)
        } else if self.no_mtp_tree {
            Some(false)
        } else {
            None
        }
    }

    pub fn mtp_screen_override(&self) -> Option<bool> {
        if self.mtp_screen {
            Some(true)
        } else if self.no_mtp_screen {
            Some(false)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub struct DownloadArgs {
    /// Model pack tier (compact or balanced)
    pub tier: String,

    /// PLE n-gram table format (q4 or q8)
    pub ple: String,

    /// Skip MTP speculative drafter sidecar (375 MB)
    pub no_mtp: bool,

    /// Skip Vision encoder shard (893 MB)
    pub no_vision: bool,

    /// Skip SHA-256 check when an existing file matches exact size
    pub skip_verify: bool,

    /// Copy matching files from a local directory before downloading
    pub copy_from: Option<PathBuf>,

    /// Print download plan without downloading
    pub dry_run: bool,

    /// Target directory for downloaded checkpoints
    pub target_dir: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Manual Zero-Dep CLI Parser (100% compatible with previous clap definitions)
// ---------------------------------------------------------------------------

const VERSION_STR: &str = concat!("chardx ", env!("CARGO_PKG_VERSION"));

const HELP_ROOT: &str = "\
Native Rust coding-agent TUI and stateful Responses API daemon for qwen4-engine

Usage: chardx [OPTIONS] [COMMAND]

Commands:
  chat              Launch interactive coding-agent TUI (default; alias: tui)
  resume            Resume a saved conversation for the current directory (or --all)
  daemon            Run the local stateful OpenAI Responses API daemon (alias: serve)
  download-weights  Download and SHA-256 verify Qwen4 Strata weights and tokenizer
  help              Print this message or the help of the given subcommand

Options:
      --url <URL>                      Base URL of daemon [env: QWEN4_HARNESS_URL] [default: http://127.0.0.1:8787/v1]
      --model <MODEL>                  Model ID to use [env: QWEN4_MODEL_ID] [default: qwen4-35b-a3b-compact]
      --context-window <N>             Context window size in tokens [env: QWEN4_CONTEXT_WINDOW] [default: 32768]
      --max-tokens <N>                 Max output tokens per turn [env: QWEN4_MAX_TOKENS] [default: 8192]
      --thinking <LEVEL>               Reasoning effort level (off, low, medium, high, xhigh) [default: medium]
      --tools <LIST>                   Comma-separated built-in tools [default: read,bash,edit,write]
      --allow-unconfirmed-writes       Disable confirmation prompts for write/edit/bash [env: QWEN4_ALLOW_UNCONFIRMED_WRITES]
  -p, --print <PROMPT>                 Optional one-shot prompt (headless print mode)
      --append-system-prompt <TEXT>    Append text to the system prompt
      --lease-ttl-s <SECS>             Lease TTL in seconds [env: QWEN4_LEASE_TTL_S] [default: 60]
      --heartbeat-ms <MS>              Heartbeat interval in milliseconds [env: QWEN4_HEARTBEAT_MS] [default: 20000]
  -h, --help                           Print help
  -V, --version                        Print version";

const HELP_CHAT: &str = "\
Launch interactive coding-agent TUI (default)

Usage: chardx chat [OPTIONS]

Options:
      --url <URL>                      Base URL of daemon [env: QWEN4_HARNESS_URL] [default: http://127.0.0.1:8787/v1]
      --model <MODEL>                  Model ID to use [env: QWEN4_MODEL_ID] [default: qwen4-35b-a3b-compact]
      --context-window <N>             Context window size in tokens [env: QWEN4_CONTEXT_WINDOW] [default: 32768]
      --max-tokens <N>                 Max output tokens per turn [env: QWEN4_MAX_TOKENS] [default: 8192]
      --thinking <LEVEL>               Reasoning effort level (off, low, medium, high, xhigh) [default: medium]
      --tools <LIST>                   Comma-separated built-in tools [default: read,bash,edit,write]
      --allow-unconfirmed-writes       Disable confirmation prompts for write/edit/bash [env: QWEN4_ALLOW_UNCONFIRMED_WRITES]
  -p, --print <PROMPT>                 Optional one-shot prompt (headless print mode)
      --append-system-prompt <TEXT>    Append text to the system prompt
      --lease-ttl-s <SECS>             Lease TTL in seconds [env: QWEN4_LEASE_TTL_S] [default: 60]
      --heartbeat-ms <MS>              Heartbeat interval in milliseconds [env: QWEN4_HEARTBEAT_MS] [default: 20000]
  -h, --help                           Print help
  -V, --version                        Print version";

const HELP_RESUME: &str = "\
Resume a saved conversation for the current directory (or --all)

Usage: chardx resume [OPTIONS] [SESSION]

Arguments:
  [SESSION]  Optional session ID (or unique prefix) to resume directly

Options:
      --all                            List sessions from all directories
      --last                           Immediately resume the most recent matching session
      --url <URL>                      Base URL of daemon [env: QWEN4_HARNESS_URL] [default: http://127.0.0.1:8787/v1]
      --model <MODEL>                  Model ID to use [env: QWEN4_MODEL_ID] [default: qwen4-35b-a3b-compact]
      --context-window <N>             Context window size in tokens [env: QWEN4_CONTEXT_WINDOW] [default: 32768]
      --max-tokens <N>                 Max output tokens per turn [env: QWEN4_MAX_TOKENS] [default: 8192]
      --thinking <LEVEL>               Reasoning effort level (off, low, medium, high, xhigh) [default: medium]
      --tools <LIST>                   Comma-separated built-in tools [default: read,bash,edit,write]
      --allow-unconfirmed-writes       Disable confirmation prompts for write/edit/bash [env: QWEN4_ALLOW_UNCONFIRMED_WRITES]
  -p, --print <PROMPT>                 Optional one-shot prompt (headless print mode)
      --append-system-prompt <TEXT>    Append text to the system prompt
      --lease-ttl-s <SECS>             Lease TTL in seconds [env: QWEN4_LEASE_TTL_S] [default: 60]
      --heartbeat-ms <MS>              Heartbeat interval in milliseconds [env: QWEN4_HEARTBEAT_MS] [default: 20000]
  -h, --help                           Print help
  -V, --version                        Print version";

const HELP_DAEMON: &str = "\
Run the local stateful OpenAI Responses API daemon (`qwen4-harness` compatible)

Usage: chardx daemon [OPTIONS] --model <MODEL> --tokenizer <TOKENIZER>

Options:
      --host <HOST>                    HTTP bind address [default: 127.0.0.1]
      --port <PORT>                    HTTP listen port [default: 8787]
      --engine <ENGINE>                Path to qwen4-engine binary [default: qwen4-engine]
      --model <PATH>                   Path to Qwen4 .strata checkpoint (required)
      --tokenizer <PATH>               Path to Qwen4 tokenizer.json (required)
      --ple-gguf <PATH>                Path to PLE GGUF table
      --ple-io <MODE>                  PLE I/O mode [possible values: auto, direct, ram, mmap]
      --embed-io <MODE>                embed_tokens storage [possible values: auto, disk, host, gpu]
      --mtp <PATH>                     Path to MTP drafter .strata checkpoint
      --vision <PATH>                  Path to Vision .strata checkpoint
      --pool-mib <MIB>                 Override StaticPool memory cap in MiB
      --kv <FMT>                       KV cache quantization [possible values: fp16, int8, fp8, k8v4, q4_0]
      --max-ctx <N>                    Override max context window tokens
      --chunk <N>                      Override prefill chunk size
      --lookup <N>                     Override suffix lookup min match (0 disables)
      --mtp-tree                       Enable branching tree MTP speculative verification
      --no-mtp-tree                    Disable branching tree MTP speculative verification
      --mtp-max-n <2..=16>             Override max dynamic MTP verify window size
      --mtp-expert-model <TIER>        MTP expert cost tier [possible values: auto, tierc, tierb, tiera, uniform]
      --mtp-screen                     Enable opt-in Section 2 MTP screen head
      --no-mtp-screen                  Disable Section 2 MTP screen head
      --model-id <ID>                  Model ID advertised by /v1/models [default: qwen4-35b-a3b-compact]
      --default-effort <EFFORT>        Default reasoning effort [default: high] [possible values: off, low, high, xhigh]
      --cache-dir <DIR>                Disk KV/GDN checkpoint directory
      --cache-max-gib <GIB>            Max disk cache size in GiB [default: 16.0]
      --checkpoint-interval <N>        Auto-checkpoint interval in tokens [default: 4096]
      --max-tool-output-tokens <N>     Max tokens per tool output (0 = unlimited) [default: 2048]
      --eager-load                     Load model weights immediately on startup
      --ram-headroom-mib <MIB>         Required free RAM headroom in MiB [default: 512]
      --required-ram-mib <MIB>         Override estimated model RAM footprint in MiB [default: 0]
      --lease-grace <SECS>             Seconds to keep weights loaded after last lease [default: 15.0]
      --idle-timeout <SECS>            Optional idle unload timeout in seconds (0 = disabled) [default: 0.0]
      --extra-engine-arg <ARG>         Extra flag passed to qwen4-engine (repeatable)
      --log-level <LEVEL>              Log level (ERROR, WARN, INFO, DEBUG) [default: INFO]
  -h, --help                           Print help
  -V, --version                        Print version";

const HELP_DOWNLOAD: &str = "\
Download and SHA-256 verify Qwen4 Strata weights and tokenizer

Usage: chardx download-weights [OPTIONS] [TARGET_DIR]

Arguments:
  [TARGET_DIR]  Target directory for downloaded checkpoints

Options:
      --tier <TIER>        Model pack tier [default: compact] [possible values: compact, balanced]
      --ple <FMT>          PLE n-gram table format [default: q4] [possible values: q4, q8]
      --no-mtp             Skip MTP speculative drafter sidecar (375 MB)
      --no-vision          Skip Vision encoder shard (893 MB)
      --skip-verify        Skip SHA-256 check when an existing file matches exact size
      --copy-from <DIR>    Copy matching files from a local directory before downloading
      --dry-run            Print download plan without downloading
  -h, --help               Print help
  -V, --version            Print version";

fn parse_boolish(flag: &str, raw: &str) -> Result<bool, CliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "t" | "yes" | "y" | "1" | "on" => Ok(true),
        "false" | "f" | "no" | "n" | "0" | "off" => Ok(false),
        _ => Err(CliError::Message(format!(
            "invalid boolean value {raw:?} for {flag} (expected true/false/1/0)"
        ))),
    }
}

fn parse_num<T: std::str::FromStr>(flag: &str, raw: &str) -> Result<T, CliError>
where
    T::Err: fmt::Display,
{
    raw.parse::<T>()
        .map_err(|e| CliError::Message(format!("invalid value {raw:?} for '{flag}': {e}")))
}

fn parse_one_of(flag: &str, raw: &str, allowed: &[&str]) -> Result<String, CliError> {
    if allowed.contains(&raw) {
        Ok(raw.to_string())
    } else {
        Err(CliError::Message(format!(
            "invalid value {raw:?} for '{flag}' [possible values: {}]",
            allowed.join(", ")
        )))
    }
}

fn take_value<'a>(
    flag: &str,
    inline: Option<&'a str>,
    args: &'a [String],
    idx: &mut usize,
) -> Result<&'a str, CliError> {
    if let Some(v) = inline {
        return Ok(v);
    }
    if *idx < args.len() {
        let v = args[*idx].as_str();
        *idx += 1;
        Ok(v)
    } else {
        Err(CliError::Message(format!(
            "a value is required for '{flag}' but none was supplied"
        )))
    }
}

fn take_bool(flag: &str, inline: Option<&str>) -> Result<bool, CliError> {
    match inline {
        None => Ok(true),
        Some(v) => parse_boolish(flag, v),
    }
}

fn split_long_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (arg, None),
    }
}

impl ChatArgs {
    fn defaults() -> Self {
        Self {
            url: "http://127.0.0.1:8787/v1".to_string(),
            model: "qwen4-35b-a3b-compact".to_string(),
            context_window: 32768,
            max_tokens: 8192,
            thinking: "medium".to_string(),
            tools: "read,bash,edit,write".to_string(),
            allow_unconfirmed_writes: false,
            print: None,
            append_system_prompt: None,
            lease_ttl_s: 60,
            heartbeat_ms: 20000,
        }
    }
}

#[derive(Default)]
struct ChatBuilder {
    url: Option<String>,
    model: Option<String>,
    context_window: Option<usize>,
    max_tokens: Option<usize>,
    thinking: Option<String>,
    tools: Option<String>,
    allow_unconfirmed_writes: Option<bool>,
    print: Option<String>,
    append_system_prompt: Option<String>,
    lease_ttl_s: Option<u64>,
    heartbeat_ms: Option<u64>,
}

impl ChatBuilder {
    fn finish(self, get_env: &dyn Fn(&str) -> Option<String>) -> Result<ChatArgs, CliError> {
        let url = match self.url {
            Some(v) => v,
            None => get_env("QWEN4_HARNESS_URL")
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| "http://127.0.0.1:8787/v1".to_string()),
        };
        let model = match self.model {
            Some(v) => v,
            None => get_env("QWEN4_MODEL_ID")
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| "qwen4-35b-a3b-compact".to_string()),
        };
        let context_window = match self.context_window {
            Some(v) => v,
            None => match get_env("QWEN4_CONTEXT_WINDOW").filter(|v| !v.is_empty()) {
                Some(v) => parse_num("QWEN4_CONTEXT_WINDOW", &v)?,
                None => 32768,
            },
        };
        let max_tokens = match self.max_tokens {
            Some(v) => v,
            None => match get_env("QWEN4_MAX_TOKENS").filter(|v| !v.is_empty()) {
                Some(v) => parse_num("QWEN4_MAX_TOKENS", &v)?,
                None => 8192,
            },
        };
        let allow_unconfirmed_writes = match self.allow_unconfirmed_writes {
            Some(v) => v,
            None => match get_env("QWEN4_ALLOW_UNCONFIRMED_WRITES").filter(|v| !v.is_empty()) {
                Some(v) => parse_boolish("QWEN4_ALLOW_UNCONFIRMED_WRITES", &v)?,
                None => false,
            },
        };
        let lease_ttl_s = match self.lease_ttl_s {
            Some(v) => v,
            None => match get_env("QWEN4_LEASE_TTL_S").filter(|v| !v.is_empty()) {
                Some(v) => parse_num("QWEN4_LEASE_TTL_S", &v)?,
                None => 60,
            },
        };
        let heartbeat_ms = match self.heartbeat_ms {
            Some(v) => v,
            None => match get_env("QWEN4_HEARTBEAT_MS").filter(|v| !v.is_empty()) {
                Some(v) => parse_num("QWEN4_HEARTBEAT_MS", &v)?,
                None => 20000,
            },
        };

        Ok(ChatArgs {
            url,
            model,
            context_window,
            max_tokens,
            thinking: self.thinking.unwrap_or_else(|| "medium".to_string()),
            tools: self
                .tools
                .unwrap_or_else(|| "read,bash,edit,write".to_string()),
            allow_unconfirmed_writes,
            print: self.print,
            append_system_prompt: self.append_system_prompt,
            lease_ttl_s,
            heartbeat_ms,
        })
    }
}

/// Attempts to consume a `ChatArgs` flag at `args[*idx - 1]` (already popped into `arg`).
/// Returns `Ok(true)` if recognized and consumed, `Ok(false)` if not a `ChatArgs` flag.
fn try_parse_chat_flag(
    chat: &mut ChatBuilder,
    arg: &str,
    args: &[String],
    idx: &mut usize,
) -> Result<bool, CliError> {
    if arg == "-p" {
        chat.print = Some(take_value("-p", None, args, idx)?.to_string());
        return Ok(true);
    }
    if let Some(rest) = arg.strip_prefix("-p=") {
        chat.print = Some(rest.to_string());
        return Ok(true);
    }
    if arg.starts_with("-p") && arg.len() > 2 && !arg.starts_with("--") {
        chat.print = Some(arg[2..].to_string());
        return Ok(true);
    }
    if !arg.starts_with("--") {
        return Ok(false);
    }
    let (flag, inline) = split_long_flag(arg);
    match flag {
        "--url" => chat.url = Some(take_value(flag, inline, args, idx)?.to_string()),
        "--model" => chat.model = Some(take_value(flag, inline, args, idx)?.to_string()),
        "--context-window" => {
            chat.context_window = Some(parse_num(flag, take_value(flag, inline, args, idx)?)?);
        }
        "--max-tokens" => {
            chat.max_tokens = Some(parse_num(flag, take_value(flag, inline, args, idx)?)?);
        }
        "--thinking" => chat.thinking = Some(take_value(flag, inline, args, idx)?.to_string()),
        "--tools" => chat.tools = Some(take_value(flag, inline, args, idx)?.to_string()),
        "--allow-unconfirmed-writes" => {
            chat.allow_unconfirmed_writes = Some(take_bool(flag, inline)?);
        }
        "--print" => chat.print = Some(take_value(flag, inline, args, idx)?.to_string()),
        "--append-system-prompt" => {
            chat.append_system_prompt = Some(take_value(flag, inline, args, idx)?.to_string());
        }
        "--lease-ttl-s" => {
            chat.lease_ttl_s = Some(parse_num(flag, take_value(flag, inline, args, idx)?)?);
        }
        "--heartbeat-ms" => {
            chat.heartbeat_ms = Some(parse_num(flag, take_value(flag, inline, args, idx)?)?);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn parse_chat_args(
    args: &[String],
    help_text: &'static str,
    get_env: &dyn Fn(&str) -> Option<String>,
) -> Result<ChatArgs, CliError> {
    let mut chat = ChatBuilder::default();
    let mut idx = 0;
    while idx < args.len() {
        let arg = args[idx].as_str();
        idx += 1;
        match arg {
            "-h" | "--help" => return Err(CliError::Help(help_text.to_string())),
            "-V" | "--version" => return Err(CliError::Version(VERSION_STR.to_string())),
            _ => {
                if !try_parse_chat_flag(&mut chat, arg, args, &mut idx)? {
                    return Err(CliError::Message(format!("unexpected argument '{arg}'")));
                }
            }
        }
    }
    chat.finish(get_env)
}

fn parse_resume_args(
    args: &[String],
    get_env: &dyn Fn(&str) -> Option<String>,
) -> Result<ResumeArgs, CliError> {
    let mut chat = ChatBuilder::default();
    let mut all = false;
    let mut last = false;
    let mut session: Option<String> = None;
    let mut idx = 0;
    let mut positional_only = false;

    while idx < args.len() {
        let arg = args[idx].as_str();
        idx += 1;
        if !positional_only {
            match arg {
                "--" => {
                    positional_only = true;
                    continue;
                }
                "-h" | "--help" => return Err(CliError::Help(HELP_RESUME.to_string())),
                "-V" | "--version" => return Err(CliError::Version(VERSION_STR.to_string())),
                _ => {}
            }
            if arg.starts_with("--") {
                let (flag, inline) = split_long_flag(arg);
                match flag {
                    "--all" => {
                        all = take_bool(flag, inline)?;
                        continue;
                    }
                    "--last" => {
                        last = take_bool(flag, inline)?;
                        continue;
                    }
                    _ => {}
                }
            }
            if try_parse_chat_flag(&mut chat, arg, args, &mut idx)? {
                continue;
            }
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::Message(format!("unexpected argument '{arg}'")));
            }
        }
        if session.is_none() {
            session = Some(arg.to_string());
        } else {
            return Err(CliError::Message(format!("unexpected argument '{arg}'")));
        }
    }

    Ok(ResumeArgs {
        all,
        last,
        session,
        chat: chat.finish(get_env)?,
    })
}

fn parse_daemon_args(args: &[String]) -> Result<DaemonArgs, CliError> {
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8787;
    let mut engine = "qwen4-engine".to_string();
    let mut model: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;
    let mut ple_gguf: Option<PathBuf> = None;
    let mut ple_io: Option<String> = None;
    let mut embed_io: Option<String> = None;
    let mut mtp: Option<PathBuf> = None;
    let mut vision: Option<PathBuf> = None;
    let mut pool_mib: Option<usize> = None;
    let mut kv: Option<String> = None;
    let mut max_ctx: Option<usize> = None;
    let mut chunk: Option<usize> = None;
    let mut lookup: Option<usize> = None;
    let mut mtp_tree = false;
    let mut no_mtp_tree = false;
    let mut mtp_max_n: Option<u16> = None;
    let mut mtp_expert_model: Option<String> = None;
    let mut mtp_screen = false;
    let mut no_mtp_screen = false;
    let mut model_id = "qwen4-35b-a3b-compact".to_string();
    let mut default_effort = "high".to_string();
    let mut cache_dir: Option<PathBuf> = None;
    let mut cache_max_gib: f64 = 16.0;
    let mut checkpoint_interval: usize = 4096;
    let mut max_tool_output_tokens: usize = 2048;
    let mut eager_load = false;
    let mut ram_headroom_mib: u64 = 512;
    let mut required_ram_mib: u64 = 0;
    let mut lease_grace: f64 = 15.0;
    let mut idle_timeout: f64 = 0.0;
    let mut extra_engine_arg: Vec<String> = Vec::new();
    let mut log_level = "INFO".to_string();

    let mut idx = 0;
    while idx < args.len() {
        let arg = args[idx].as_str();
        idx += 1;
        match arg {
            "-h" | "--help" => return Err(CliError::Help(HELP_DAEMON.to_string())),
            "-V" | "--version" => return Err(CliError::Version(VERSION_STR.to_string())),
            _ => {}
        }
        if !arg.starts_with("--") {
            return Err(CliError::Message(format!("unexpected argument '{arg}'")));
        }
        let (flag, inline) = split_long_flag(arg);
        match flag {
            "--host" => host = take_value(flag, inline, args, &mut idx)?.to_string(),
            "--port" => port = parse_num(flag, take_value(flag, inline, args, &mut idx)?)?,
            "--engine" => engine = take_value(flag, inline, args, &mut idx)?.to_string(),
            "--model" => model = Some(PathBuf::from(take_value(flag, inline, args, &mut idx)?)),
            "--tokenizer" => {
                tokenizer = Some(PathBuf::from(take_value(flag, inline, args, &mut idx)?));
            }
            "--ple-gguf" => {
                ple_gguf = Some(PathBuf::from(take_value(flag, inline, args, &mut idx)?));
            }
            "--ple-io" => {
                let v = take_value(flag, inline, args, &mut idx)?;
                ple_io = Some(parse_one_of(flag, v, &["auto", "direct", "ram", "mmap"])?);
            }
            "--embed-io" => {
                let v = take_value(flag, inline, args, &mut idx)?;
                embed_io = Some(parse_one_of(flag, v, &["auto", "disk", "host", "gpu"])?);
            }
            "--mtp" => mtp = Some(PathBuf::from(take_value(flag, inline, args, &mut idx)?)),
            "--vision" => vision = Some(PathBuf::from(take_value(flag, inline, args, &mut idx)?)),
            "--pool-mib" => {
                pool_mib = Some(parse_num(flag, take_value(flag, inline, args, &mut idx)?)?);
            }
            "--kv" => {
                let v = take_value(flag, inline, args, &mut idx)?;
                kv = Some(parse_one_of(
                    flag,
                    v,
                    &["fp16", "int8", "fp8", "k8v4", "q4_0"],
                )?);
            }
            "--max-ctx" => {
                max_ctx = Some(parse_num(flag, take_value(flag, inline, args, &mut idx)?)?);
            }
            "--chunk" => {
                chunk = Some(parse_num(flag, take_value(flag, inline, args, &mut idx)?)?);
            }
            "--lookup" => {
                lookup = Some(parse_num(flag, take_value(flag, inline, args, &mut idx)?)?);
            }
            "--mtp-tree" => mtp_tree = take_bool(flag, inline)?,
            "--no-mtp-tree" => no_mtp_tree = take_bool(flag, inline)?,
            "--mtp-max-n" => {
                let v: u16 = parse_num(flag, take_value(flag, inline, args, &mut idx)?)?;
                if !(2..=16).contains(&v) {
                    return Err(CliError::Message(format!(
                        "invalid value '{v}' for '--mtp-max-n': {v} is not in 2..=16"
                    )));
                }
                mtp_max_n = Some(v);
            }
            "--mtp-expert-model" => {
                let v = take_value(flag, inline, args, &mut idx)?;
                mtp_expert_model = Some(parse_one_of(
                    flag,
                    v,
                    &["auto", "tierc", "tierb", "tiera", "uniform"],
                )?);
            }
            "--mtp-screen" => mtp_screen = take_bool(flag, inline)?,
            "--no-mtp-screen" => no_mtp_screen = take_bool(flag, inline)?,
            "--model-id" => model_id = take_value(flag, inline, args, &mut idx)?.to_string(),
            "--default-effort" => {
                let v = take_value(flag, inline, args, &mut idx)?;
                default_effort = parse_one_of(flag, v, &["off", "low", "high", "xhigh"])?;
            }
            "--cache-dir" => {
                cache_dir = Some(PathBuf::from(take_value(flag, inline, args, &mut idx)?));
            }
            "--cache-max-gib" => {
                cache_max_gib = parse_num(flag, take_value(flag, inline, args, &mut idx)?)?;
            }
            "--checkpoint-interval" => {
                checkpoint_interval = parse_num(flag, take_value(flag, inline, args, &mut idx)?)?;
            }
            "--max-tool-output-tokens" => {
                max_tool_output_tokens =
                    parse_num(flag, take_value(flag, inline, args, &mut idx)?)?;
            }
            "--eager-load" => eager_load = take_bool(flag, inline)?,
            "--ram-headroom-mib" => {
                ram_headroom_mib = parse_num(flag, take_value(flag, inline, args, &mut idx)?)?;
            }
            "--required-ram-mib" => {
                required_ram_mib = parse_num(flag, take_value(flag, inline, args, &mut idx)?)?;
            }
            "--lease-grace" => {
                lease_grace = parse_num(flag, take_value(flag, inline, args, &mut idx)?)?;
            }
            "--idle-timeout" => {
                idle_timeout = parse_num(flag, take_value(flag, inline, args, &mut idx)?)?;
            }
            "--extra-engine-arg" => {
                extra_engine_arg.push(take_value(flag, inline, args, &mut idx)?.to_string());
            }
            "--log-level" => log_level = take_value(flag, inline, args, &mut idx)?.to_string(),
            _ => return Err(CliError::Message(format!("unexpected argument '{arg}'"))),
        }
    }

    if mtp_tree && no_mtp_tree {
        return Err(CliError::Message(
            "the argument '--mtp-tree' cannot be used with '--no-mtp-tree'".to_string(),
        ));
    }
    if mtp_screen && no_mtp_screen {
        return Err(CliError::Message(
            "the argument '--mtp-screen' cannot be used with '--no-mtp-screen'".to_string(),
        ));
    }

    let model = model.ok_or_else(|| {
        CliError::Message("the following required argument was not provided: --model <PATH>".into())
    })?;
    let tokenizer = tokenizer.ok_or_else(|| {
        CliError::Message(
            "the following required argument was not provided: --tokenizer <PATH>".into(),
        )
    })?;

    Ok(DaemonArgs {
        host,
        port,
        engine,
        model,
        tokenizer,
        ple_gguf,
        ple_io,
        embed_io,
        mtp,
        vision,
        pool_mib,
        kv,
        max_ctx,
        chunk,
        lookup,
        mtp_tree,
        no_mtp_tree,
        mtp_max_n,
        mtp_expert_model,
        mtp_screen,
        no_mtp_screen,
        model_id,
        default_effort,
        cache_dir: cache_dir.unwrap_or_else(default_cache_dir),
        cache_max_gib,
        checkpoint_interval,
        max_tool_output_tokens,
        eager_load,
        ram_headroom_mib,
        required_ram_mib,
        lease_grace,
        idle_timeout,
        extra_engine_arg,
        log_level,
    })
}

fn parse_download_args(args: &[String]) -> Result<DownloadArgs, CliError> {
    let mut tier = "compact".to_string();
    let mut ple = "q4".to_string();
    let mut no_mtp = false;
    let mut no_vision = false;
    let mut skip_verify = false;
    let mut copy_from: Option<PathBuf> = None;
    let mut dry_run = false;
    let mut target_dir: Option<PathBuf> = None;

    let mut idx = 0;
    let mut positional_only = false;
    while idx < args.len() {
        let arg = args[idx].as_str();
        idx += 1;
        if !positional_only {
            match arg {
                "--" => {
                    positional_only = true;
                    continue;
                }
                "-h" | "--help" => return Err(CliError::Help(HELP_DOWNLOAD.to_string())),
                "-V" | "--version" => return Err(CliError::Version(VERSION_STR.to_string())),
                _ => {}
            }
            if arg.starts_with("--") {
                let (flag, inline) = split_long_flag(arg);
                match flag {
                    "--tier" => {
                        let v = take_value(flag, inline, args, &mut idx)?;
                        tier = parse_one_of(flag, v, &["compact", "balanced"])?;
                    }
                    "--ple" => {
                        let v = take_value(flag, inline, args, &mut idx)?;
                        ple = parse_one_of(flag, v, &["q4", "q8"])?;
                    }
                    "--no-mtp" => no_mtp = take_bool(flag, inline)?,
                    "--no-vision" => no_vision = take_bool(flag, inline)?,
                    "--skip-verify" => skip_verify = take_bool(flag, inline)?,
                    "--copy-from" => {
                        copy_from = Some(PathBuf::from(take_value(flag, inline, args, &mut idx)?));
                    }
                    "--dry-run" => dry_run = take_bool(flag, inline)?,
                    _ => return Err(CliError::Message(format!("unexpected argument '{arg}'"))),
                }
                continue;
            }
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::Message(format!("unexpected argument '{arg}'")));
            }
        }
        if target_dir.is_none() {
            target_dir = Some(PathBuf::from(arg));
        } else {
            return Err(CliError::Message(format!("unexpected argument '{arg}'")));
        }
    }

    Ok(DownloadArgs {
        tier,
        ple,
        no_mtp,
        no_vision,
        skip_verify,
        copy_from,
        dry_run,
        target_dir,
    })
}

impl Cli {
    pub fn parse() -> Self {
        Self::parse_from(std::env::args())
    }

    pub fn parse_from<I, T>(itr: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: AsRef<str>,
    {
        match Self::try_parse_from(itr) {
            Ok(cli) => cli,
            Err(CliError::Help(msg)) | Err(CliError::Version(msg)) => {
                println!("{msg}");
                std::process::exit(0);
            }
            Err(CliError::Message(msg)) => {
                eprintln!("error: {msg}");
                eprintln!("\nFor more information, try '--help'.");
                std::process::exit(2);
            }
        }
    }

    pub fn try_parse_from<I, T>(itr: I) -> Result<Self, CliError>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<str>,
    {
        Self::try_parse_from_with_env(itr, |k| std::env::var(k).ok())
    }

    pub fn try_parse_from_with_env<I, T, F>(itr: I, get_env: F) -> Result<Self, CliError>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<str>,
        F: Fn(&str) -> Option<String>,
    {
        let raw: Vec<String> = itr.into_iter().map(|s| s.as_ref().to_string()).collect();
        let tail = if raw.len() > 1 { &raw[1..] } else { &[][..] };

        if let Some(first) = tail.first().map(String::as_str) {
            match first {
                "help" => {
                    let text = match tail.get(1).map(String::as_str) {
                        None => HELP_ROOT,
                        Some("chat" | "tui") => HELP_CHAT,
                        Some("resume") => HELP_RESUME,
                        Some("daemon" | "serve") => HELP_DAEMON,
                        Some("download-weights") => HELP_DOWNLOAD,
                        Some(other) => {
                            return Err(CliError::Message(format!("unknown subcommand '{other}'")));
                        }
                    };
                    return Err(CliError::Help(text.to_string()));
                }
                "chat" | "tui" => {
                    let chat = parse_chat_args(&tail[1..], HELP_CHAT, &get_env)?;
                    return Ok(Cli {
                        command: Some(Commands::Chat(chat)),
                        chat: ChatArgs::defaults(),
                    });
                }
                "resume" => {
                    let resume = parse_resume_args(&tail[1..], &get_env)?;
                    return Ok(Cli {
                        command: Some(Commands::Resume(resume)),
                        chat: ChatArgs::defaults(),
                    });
                }
                "daemon" | "serve" => {
                    let daemon = parse_daemon_args(&tail[1..])?;
                    return Ok(Cli {
                        command: Some(Commands::Daemon(Box::new(daemon))),
                        chat: ChatArgs::defaults(),
                    });
                }
                "download-weights" => {
                    let dl = parse_download_args(&tail[1..])?;
                    return Ok(Cli {
                        command: Some(Commands::DownloadWeights(dl)),
                        chat: ChatArgs::defaults(),
                    });
                }
                _ => {}
            }
        }

        let chat = parse_chat_args(tail, HELP_ROOT, &get_env)?;
        Ok(Cli {
            command: None,
            chat,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn default_tui_and_chat_flags_and_env_precedence() {
        let cli = Cli::try_parse_from_with_env(["chardx"], no_env).unwrap();
        assert!(cli.command.is_none());
        assert_eq!(cli.chat.url, "http://127.0.0.1:8787/v1");
        assert_eq!(cli.chat.model, "qwen4-35b-a3b-compact");
        assert_eq!(cli.chat.context_window, 32768);
        assert_eq!(cli.chat.max_tokens, 8192);
        assert_eq!(cli.chat.thinking, "medium");
        assert_eq!(cli.chat.tools, "read,bash,edit,write");
        assert!(!cli.chat.allow_unconfirmed_writes);
        assert!(cli.chat.print.is_none());
        assert_eq!(cli.chat.lease_ttl_s, 60);
        assert_eq!(cli.chat.heartbeat_ms, 20000);

        // Env fallbacks
        let env: HashMap<&str, &str> = [
            ("QWEN4_HARNESS_URL", "http://10.0.0.2:9000/v1"),
            ("QWEN4_MODEL_ID", "custom-model"),
            ("QWEN4_CONTEXT_WINDOW", "65536"),
            ("QWEN4_MAX_TOKENS", "4096"),
            ("QWEN4_ALLOW_UNCONFIRMED_WRITES", "true"),
            ("QWEN4_LEASE_TTL_S", "120"),
            ("QWEN4_HEARTBEAT_MS", "5000"),
        ]
        .into_iter()
        .collect();
        let get = |k: &str| env.get(k).map(|v| (*v).to_string());

        let from_env = Cli::try_parse_from_with_env(["chardx"], get).unwrap();
        assert_eq!(from_env.chat.url, "http://10.0.0.2:9000/v1");
        assert_eq!(from_env.chat.model, "custom-model");
        assert_eq!(from_env.chat.context_window, 65536);
        assert_eq!(from_env.chat.max_tokens, 4096);
        assert!(from_env.chat.allow_unconfirmed_writes);
        assert_eq!(from_env.chat.lease_ttl_s, 120);
        assert_eq!(from_env.chat.heartbeat_ms, 5000);

        // CLI overrides env; supports `--flag=val`, `-p`, `-p=...`, and `tui`/`chat` subcommands
        let overridden = Cli::try_parse_from_with_env(
            [
                "chardx",
                "tui",
                "--url=http://localhost:7777/v1",
                "--model",
                "cli-model",
                "--context-window=16384",
                "--max-tokens",
                "1024",
                "--thinking=xhigh",
                "--tools=read",
                "--allow-unconfirmed-writes=false",
                "-p",
                "hello world",
                "--append-system-prompt=extra",
                "--lease-ttl-s=30",
                "--heartbeat-ms=1000",
            ],
            get,
        )
        .unwrap();
        let Commands::Chat(c) = overridden.command.unwrap() else {
            panic!("expected Commands::Chat");
        };
        assert_eq!(c.url, "http://localhost:7777/v1");
        assert_eq!(c.model, "cli-model");
        assert_eq!(c.context_window, 16384);
        assert_eq!(c.max_tokens, 1024);
        assert_eq!(c.thinking, "xhigh");
        assert_eq!(c.tools, "read");
        assert!(!c.allow_unconfirmed_writes);
        assert_eq!(c.print.as_deref(), Some("hello world"));
        assert_eq!(c.append_system_prompt.as_deref(), Some("extra"));
        assert_eq!(c.lease_ttl_s, 30);
        assert_eq!(c.heartbeat_ms, 1000);

        let short_p = Cli::try_parse_from_with_env(["chardx", "chat", "-p=quick"], no_env).unwrap();
        assert!(matches!(short_p.command, Some(Commands::Chat(c)) if c.print.as_deref() == Some("quick")));
    }

    #[test]
    fn resume_subcommand_flags_positional_and_double_dash() {
        let r1 = Cli::try_parse_from_with_env(
            ["chardx", "resume", "--all", "--last", "--thinking=high", "abc123"],
            no_env,
        )
        .unwrap();
        let Commands::Resume(r) = r1.command.unwrap() else {
            panic!("expected Commands::Resume");
        };
        assert!(r.all && r.last && r.session.as_deref() == Some("abc123"));
        assert_eq!(r.chat.thinking, "high");

        let r2 = Cli::try_parse_from_with_env(["chardx", "resume", "--", "-weird-id"], no_env).unwrap();
        assert!(matches!(r2.command, Some(Commands::Resume(r)) if r.session.as_deref() == Some("-weird-id")));

        // Extra positional rejected
        assert!(Cli::try_parse_from_with_env(["chardx", "resume", "a", "b"], no_env).is_err());
    }

    #[test]
    fn daemon_and_serve_alias_all_flags_repeatable_and_validation() {
        let cli = Cli::try_parse_from_with_env(
            [
                "chardx",
                "serve",
                "--host=0.0.0.0",
                "--port",
                "9090",
                "--engine=/bin/eng",
                "--model=/m.strata",
                "--tokenizer",
                "/t.json",
                "--ple-gguf=/ple.gguf",
                "--ple-io=mmap",
                "--embed-io",
                "gpu",
                "--mtp=/mtp.strata",
                "--vision=/vis.strata",
                "--pool-mib=4096",
                "--kv=k8v4",
                "--max-ctx=32768",
                "--chunk=512",
                "--lookup=4",
                "--no-mtp-tree",
                "--mtp-max-n=12",
                "--mtp-expert-model=tierb",
                "--mtp-screen",
                "--model-id=my-qwen",
                "--default-effort=xhigh",
                "--cache-dir=/tmp/c",
                "--cache-max-gib=8.5",
                "--checkpoint-interval=2048",
                "--max-tool-output-tokens=1024",
                "--eager-load",
                "--ram-headroom-mib=2048",
                "--required-ram-mib=12000",
                "--lease-grace=30.5",
                "--idle-timeout=60.0",
                "--extra-engine-arg=--foo",
                "--extra-engine-arg",
                "--bar=1",
                "--log-level=DEBUG",
            ],
            no_env,
        )
        .unwrap();
        let Commands::Daemon(d) = cli.command.unwrap() else {
            panic!("expected Commands::Daemon");
        };
        assert_eq!(d.host, "0.0.0.0");
        assert_eq!(d.port, 9090);
        assert_eq!(d.engine, "/bin/eng");
        assert_eq!(d.model, PathBuf::from("/m.strata"));
        assert_eq!(d.tokenizer, PathBuf::from("/t.json"));
        assert_eq!(d.ple_gguf, Some(PathBuf::from("/ple.gguf")));
        assert_eq!(d.ple_io.as_deref(), Some("mmap"));
        assert_eq!(d.embed_io.as_deref(), Some("gpu"));
        assert_eq!(d.pool_mib, Some(4096));
        assert_eq!(d.kv.as_deref(), Some("k8v4"));
        assert_eq!(d.max_ctx, Some(32768));
        assert_eq!(d.chunk, Some(512));
        assert_eq!(d.lookup, Some(4));
        assert_eq!(d.mtp_tree_override(), Some(false));
        assert_eq!(d.mtp_max_n, Some(12));
        assert_eq!(d.mtp_expert_model.as_deref(), Some("tierb"));
        assert_eq!(d.mtp_screen_override(), Some(true));
        assert_eq!(d.model_id, "my-qwen");
        assert_eq!(d.default_effort, "xhigh");
        assert_eq!(d.cache_dir, PathBuf::from("/tmp/c"));
        assert!((d.cache_max_gib - 8.5).abs() < 1e-9);
        assert_eq!(d.checkpoint_interval, 2048);
        assert_eq!(d.max_tool_output_tokens, 1024);
        assert!(d.eager_load);
        assert_eq!(d.ram_headroom_mib, 2048);
        assert_eq!(d.required_ram_mib, 12000);
        assert!((d.lease_grace - 30.5).abs() < 1e-9);
        assert!((d.idle_timeout - 60.0).abs() < 1e-9);
        assert_eq!(d.extra_engine_arg, vec!["--foo", "--bar=1"]);
        assert_eq!(d.log_level, "DEBUG");

        // Default RAM headroom floor is 512 MiB
        let d_def = Cli::try_parse_from_with_env(
            ["chardx", "daemon", "--model", "/m", "--tokenizer", "/t"],
            no_env,
        )
        .unwrap();
        assert!(matches!(d_def.command, Some(Commands::Daemon(d)) if d.ram_headroom_mib == 512));

        // Required args enforced
        assert!(Cli::try_parse_from_with_env(["chardx", "daemon", "--model", "/m"], no_env).is_err());
        assert!(Cli::try_parse_from_with_env(["chardx", "daemon", "--tokenizer", "/t"], no_env).is_err());

        // Conflicts enforced
        assert!(
            Cli::try_parse_from_with_env(
                ["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--mtp-tree", "--no-mtp-tree"],
                no_env
            )
            .is_err()
        );
        assert!(
            Cli::try_parse_from_with_env(
                ["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--mtp-screen", "--no-mtp-screen"],
                no_env
            )
            .is_err()
        );

        // Range & enum validations enforced
        for bad in [
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--mtp-max-n", "1"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--mtp-max-n", "17"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--kv", "bogus"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--ple-io", "nope"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--embed-io", "nope"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--default-effort", "medium"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--mtp-expert-model", "z"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--port", "notanumber"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer", "/t", "--unknown-flag"],
            vec!["chardx", "daemon", "--model", "/m", "--tokenizer"],
        ] {
            assert!(
                Cli::try_parse_from_with_env(bad.clone(), no_env).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn download_weights_help_and_version() {
        let dl = Cli::try_parse_from_with_env(
            [
                "chardx",
                "download-weights",
                "--tier=balanced",
                "--ple",
                "q8",
                "--no-mtp",
                "--no-vision",
                "--skip-verify",
                "--copy-from=/src",
                "--dry-run",
                "/dest",
            ],
            no_env,
        )
        .unwrap();
        let Commands::DownloadWeights(d) = dl.command.unwrap() else {
            panic!("expected Commands::DownloadWeights");
        };
        assert_eq!(d.tier, "balanced");
        assert_eq!(d.ple, "q8");
        assert!(d.no_mtp && d.no_vision && d.skip_verify && d.dry_run);
        assert_eq!(d.copy_from, Some(PathBuf::from("/src")));
        assert_eq!(d.target_dir, Some(PathBuf::from("/dest")));

        assert!(Cli::try_parse_from_with_env(["chardx", "download-weights", "--tier", "huge"], no_env).is_err());

        // Help & version across root and subcommands
        for argv in [
            vec!["chardx", "--help"],
            vec!["chardx", "-h"],
            vec!["chardx", "help"],
            vec!["chardx", "help", "daemon"],
            vec!["chardx", "daemon", "--help"],
            vec!["chardx", "serve", "-h"],
            vec!["chardx", "resume", "--help"],
            vec!["chardx", "download-weights", "-h"],
        ] {
            let err = Cli::try_parse_from_with_env(argv.clone(), no_env).unwrap_err();
            assert!(err.is_help(), "expected Help for {argv:?}, got {err:?}");
        }

        for argv in [
            vec!["chardx", "--version"],
            vec!["chardx", "-V"],
            vec!["chardx", "daemon", "--version"],
            vec!["chardx", "download-weights", "-V"],
        ] {
            let err = Cli::try_parse_from_with_env(argv.clone(), no_env).unwrap_err();
            assert!(err.is_version(), "expected Version for {argv:?}, got {err:?}");
            assert!(err.to_string().contains("chardx "));
        }
    }
}
