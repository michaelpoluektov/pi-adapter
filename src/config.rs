use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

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

#[derive(Debug, Parser)]
#[command(
    name = "chardx",
    version,
    propagate_version = true,
    about = "Native Rust coding-agent TUI and stateful Responses API daemon for qwen4-engine"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    #[command(flatten)]
    pub chat: ChatArgs,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Launch interactive coding-agent TUI (default)
    Chat(ChatArgs),
    /// Resume a saved conversation for the current directory (or --all)
    Resume(ResumeArgs),
    /// Run the local stateful OpenAI Responses API daemon (`qwen4-harness` compatible)
    #[command(alias = "serve")]
    Daemon(Box<DaemonArgs>),
    /// Download and SHA-256 verify Qwen4 Strata weights and tokenizer
    #[command(name = "download-weights")]
    DownloadWeights(DownloadArgs),
}

#[derive(Debug, Clone, Args)]
pub struct ResumeArgs {
    /// List sessions from all directories instead of only the current working directory
    #[arg(long, default_value_t = false)]
    pub all: bool,

    /// Immediately resume the most recent matching session without prompting
    #[arg(long, default_value_t = false)]
    pub last: bool,

    /// Optional session ID (or unique prefix) to resume directly
    pub session: Option<String>,

    #[command(flatten)]
    pub chat: ChatArgs,
}

#[derive(Debug, Clone, Args)]
pub struct ChatArgs {
    /// Base URL of the local chardx / qwen4-harness daemon
    #[arg(
        long,
        env = "QWEN4_HARNESS_URL",
        default_value = "http://127.0.0.1:8787/v1"
    )]
    pub url: String,

    /// Model ID to use
    #[arg(
        long,
        env = "QWEN4_MODEL_ID",
        default_value = "qwen4-35b-a3b-compact"
    )]
    pub model: String,

    /// Context window size in tokens
    #[arg(long, env = "QWEN4_CONTEXT_WINDOW", default_value_t = 32768)]
    pub context_window: usize,

    /// Max output tokens per turn
    #[arg(long, env = "QWEN4_MAX_TOKENS", default_value_t = 8192)]
    pub max_tokens: usize,

    /// Reasoning effort level (off, low, medium, high, xhigh)
    #[arg(long, default_value = "medium")]
    pub thinking: String,

    /// Comma-separated active built-in tools (default: read,bash,edit,write; also grep,find,ls)
    #[arg(long, default_value = "read,bash,edit,write")]
    pub tools: String,

    /// Disable interactive confirmation prompts for write/edit/bash
    #[arg(long, env = "QWEN4_ALLOW_UNCONFIRMED_WRITES", default_value_t = false)]
    pub allow_unconfirmed_writes: bool,

    /// Optional one-shot prompt (headless print mode; fails closed on unconfirmed writes)
    #[arg(short = 'p', long)]
    pub print: Option<String>,

    /// Append text to the system prompt
    #[arg(long)]
    pub append_system_prompt: Option<String>,

    /// Lease TTL in seconds
    #[arg(long, env = "QWEN4_LEASE_TTL_S", default_value_t = 60)]
    pub lease_ttl_s: u64,

    /// Heartbeat interval in milliseconds
    #[arg(long, env = "QWEN4_HEARTBEAT_MS", default_value_t = 20000)]
    pub heartbeat_ms: u64,
}

#[derive(Debug, Clone, Args)]
pub struct DaemonArgs {
    /// HTTP bind address
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// HTTP listen port
    #[arg(long, default_value_t = 8787)]
    pub port: u16,

    /// Path to qwen4-engine binary
    #[arg(long, default_value = "qwen4-engine")]
    pub engine: String,

    /// Path to Qwen4 .strata checkpoint
    #[arg(long)]
    pub model: PathBuf,

    /// Path to Qwen4 tokenizer.json
    #[arg(long)]
    pub tokenizer: PathBuf,

    /// Path to PLE GGUF table
    #[arg(long = "ple-gguf")]
    pub ple_gguf: Option<PathBuf>,

    /// Override I/O mode for PLE table (omit to use engine default)
    #[arg(long = "ple-io", value_parser = ["auto", "direct", "ram", "mmap"])]
    pub ple_io: Option<String>,

    /// Override storage mode for embed_tokens (omit to use engine default)
    #[arg(long = "embed-io", value_parser = ["auto", "disk", "host", "gpu"])]
    pub embed_io: Option<String>,

    /// Path to MTP drafter .strata checkpoint
    #[arg(long)]
    pub mtp: Option<PathBuf>,

    /// Path to Vision .strata checkpoint
    #[arg(long)]
    pub vision: Option<PathBuf>,

    /// Override StaticPool memory cap in MiB (omit to use engine default)
    #[arg(long = "pool-mib")]
    pub pool_mib: Option<usize>,

    /// Override KV cache quantization format (omit to use engine default)
    #[arg(long, value_parser = ["fp16", "int8", "fp8", "k8v4", "q4_0"])]
    pub kv: Option<String>,

    /// Override max context window tokens (omit to use engine default)
    #[arg(long = "max-ctx")]
    pub max_ctx: Option<usize>,

    /// Override prefill chunk size (omit to use engine default)
    #[arg(long)]
    pub chunk: Option<usize>,

    /// Override suffix lookup min match (0 disables; omit to use engine default)
    #[arg(long)]
    pub lookup: Option<usize>,

    /// Enable branching tree MTP speculative verification (omit to use engine default)
    #[arg(long = "mtp-tree", conflicts_with = "no_mtp_tree")]
    pub mtp_tree: bool,

    /// Disable branching tree MTP speculative verification (omit to use engine default)
    #[arg(long = "no-mtp-tree", conflicts_with = "mtp_tree")]
    pub no_mtp_tree: bool,

    /// Override maximum dynamic MTP verify window size (2..=16; omit to use engine default)
    #[arg(long = "mtp-max-n", value_parser = clap::value_parser!(u16).range(2..=16))]
    pub mtp_max_n: Option<u16>,

    /// Override dynamic MTP expert cost model tier (omit to use engine default)
    #[arg(long = "mtp-expert-model", value_parser = ["auto", "tierc", "tierb", "tiera", "uniform"])]
    pub mtp_expert_model: Option<String>,

    /// Enable opt-in Section 2 MTP screen head (omit to use engine default)
    #[arg(long = "mtp-screen", conflicts_with = "no_mtp_screen")]
    pub mtp_screen: bool,

    /// Disable Section 2 MTP screen head (omit to use engine default)
    #[arg(long = "no-mtp-screen", conflicts_with = "mtp_screen")]
    pub no_mtp_screen: bool,

    /// Model ID advertised by /v1/models
    #[arg(long = "model-id", default_value = "qwen4-35b-a3b-compact")]
    pub model_id: String,

    /// Default Qwen4 reasoning effort
    #[arg(long = "default-effort", default_value = "high", value_parser = ["off", "low", "high", "xhigh"])]
    pub default_effort: String,

    /// Disk KV/GDN checkpoint directory
    #[arg(long = "cache-dir", default_value_os_t = default_cache_dir())]
    pub cache_dir: PathBuf,

    /// Max disk cache size in GiB
    #[arg(long = "cache-max-gib", default_value_t = 16.0)]
    pub cache_max_gib: f64,

    /// Auto-checkpoint interval in tokens during long tool loops
    #[arg(long = "checkpoint-interval", default_value_t = 4096)]
    pub checkpoint_interval: usize,

    /// Maximum Qwen4 tokens allowed per tool output before middle-truncation (0 = unlimited)
    #[arg(long = "max-tool-output-tokens", default_value_t = 2048)]
    pub max_tool_output_tokens: usize,

    /// Load model weights immediately on startup instead of waiting for a lease/request
    #[arg(long = "eager-load", default_value_t = false)]
    pub eager_load: bool,

    /// Required free RAM headroom (MiB) above model footprint before loading
    #[arg(long = "ram-headroom-mib", default_value_t = 1536)]
    pub ram_headroom_mib: u64,

    /// Override estimated model RAM footprint in MiB (0 = auto-estimate)
    #[arg(long = "required-ram-mib", default_value_t = 0)]
    pub required_ram_mib: u64,

    /// Seconds to keep weights loaded after the last client lease closes
    #[arg(long = "lease-grace", default_value_t = 15.0)]
    pub lease_grace: f64,

    /// Optional idle unload timeout in seconds even with active leases (0 = disabled)
    #[arg(long = "idle-timeout", default_value_t = 0.0)]
    pub idle_timeout: f64,

    /// Extra flag passed to qwen4-engine (repeatable)
    #[arg(long = "extra-engine-arg")]
    pub extra_engine_arg: Vec<String>,

    /// Log level (ERROR, WARN, INFO, DEBUG)
    #[arg(long = "log-level", default_value = "INFO")]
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

#[derive(Debug, Clone, Args)]
pub struct DownloadArgs {
    /// Model pack tier (compact or balanced)
    #[arg(long, default_value = "compact", value_parser = ["compact", "balanced"])]
    pub tier: String,

    /// PLE n-gram table format (q4 or q8)
    #[arg(long, default_value = "q4", value_parser = ["q4", "q8"])]
    pub ple: String,

    /// Skip MTP speculative drafter sidecar (375 MB)
    #[arg(long = "no-mtp", default_value_t = false)]
    pub no_mtp: bool,

    /// Skip Vision encoder shard (893 MB)
    #[arg(long = "no-vision", default_value_t = false)]
    pub no_vision: bool,

    /// Skip SHA-256 check when an existing file matches exact size
    #[arg(long = "skip-verify", default_value_t = false)]
    pub skip_verify: bool,

    /// Copy matching files from a local directory before downloading
    #[arg(long = "copy-from")]
    pub copy_from: Option<PathBuf>,

    /// Print download plan without downloading
    #[arg(long = "dry-run", default_value_t = false)]
    pub dry_run: bool,

    /// Target directory for downloaded checkpoints
    pub target_dir: Option<PathBuf>,
}
