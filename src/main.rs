use std::collections::HashMap;
use std::io::Write;
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use log::{Level, LevelFilter, Metadata, Record, info};

use chardx::config::{Cli, Commands, DaemonArgs};
use chardx::downloader::run_download_weights;
use chardx::engine::{EngineClient, EngineLaunchConfig};
use chardx::http_lite::{ServerConfig, serve_blocking};
use chardx::manager::{EngineManager, EngineManagerOptions};
use chardx::responses_api::{HarnessConfig, ResponsesService};
use chardx::server::build_handler;
use chardx::state_store::StateStore;
use chardx::tokenizer::Qwen4Tokenizer;

struct SimpleStderrLogger {
    max_level: LevelFilter,
}

impl log::Log for SimpleStderrLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= self.max_level
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let ts = chardx::util::local_timestamp();
        let lvl = match record.level() {
            Level::Error => "ERROR",
            Level::Warn => "WARN",
            Level::Info => "INFO",
            Level::Debug => "DEBUG",
            Level::Trace => "TRACE",
        };
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "{ts} {lvl} {}: {}", record.target(), record.args());
    }

    fn flush(&self) {
        let _ = std::io::stderr().flush();
    }
}

fn init_logger(level_str: &str) {
    let max_level = match level_str.trim().to_ascii_uppercase().as_str() {
        "ERROR" => LevelFilter::Error,
        "WARN" | "WARNING" => LevelFilter::Warn,
        "DEBUG" => LevelFilter::Debug,
        "TRACE" => LevelFilter::Trace,
        _ => LevelFilter::Info,
    };
    let logger = Box::leak(Box::new(SimpleStderrLogger { max_level }));
    let _ = log::set_logger(logger);
    log::set_max_level(max_level);
}

fn run_daemon(args: DaemonArgs) -> Result<(), String> {
    init_logger(&args.log_level);

    info!(
        "Validating tokenizer metadata from {} (mode={})",
        args.tokenizer.display(),
        if args.eager_load { "eager" } else { "lazy" }
    );
    let tok = if args.eager_load {
        Qwen4Tokenizer::from_file(&args.tokenizer)?
    } else {
        Qwen4Tokenizer::lazy_from_file(&args.tokenizer)?
    };
    info!("Tokenizer ready (backend={})", tok.backend_name());

    let mtp_tree = args.mtp_tree_override();
    let mtp_screen = args.mtp_screen_override();
    let eng_cfg = EngineLaunchConfig {
        engine_bin: args.engine,
        model_path: args.model,
        ple_path: args.ple_gguf,
        ple_io: args.ple_io,
        embed_io: args.embed_io,
        mtp_path: args.mtp.clone(),
        vision_path: args.vision,
        pool_mib: args.pool_mib,
        kv_format: args.kv,
        max_ctx: args.max_ctx,
        chunk: args.chunk,
        lookup: args.lookup,
        mtp_tree,
        mtp_max_n: args.mtp_max_n.map(usize::from),
        mtp_expert_model: args.mtp_expert_model,
        mtp_screen,
        extra_args: args.extra_engine_arg,
        env: HashMap::new(),
    };

    let mgr_opts = EngineManagerOptions {
        ram_headroom_mib: args.ram_headroom_mib,
        required_ram_mib: args.required_ram_mib,
        lease_grace_s: args.lease_grace,
        idle_timeout_s: args.idle_timeout,
        eager_load: args.eager_load,
        watchdog_interval: Duration::from_secs(2),
        ..EngineManagerOptions::default()
    };

    let manager = EngineManager::new(eng_cfg, mgr_opts).map_err(|e| e.message())?;
    info!(
        "EngineManager ready (mode={}, required_mib={}, headroom_mib={}, lease_grace={:.1}s, idle_timeout={:.1}s)",
        if args.eager_load { "eager" } else { "lazy" },
        manager.required_ram_mib,
        manager.ram_headroom_mib,
        manager.lease_grace_s,
        manager.idle_timeout_s,
    );

    let eng_client: Arc<dyn EngineClient> = manager.clone();
    let store = Arc::new(
        StateStore::new(
            &args.cache_dir,
            Arc::clone(&eng_client),
            args.cache_max_gib,
            args.checkpoint_interval,
        )
        .map_err(|e| format!("Failed to initialize StateStore: {e}"))?,
    );

    let harness_cfg = HarnessConfig {
        model_id: args.model_id,
        default_effort: args.default_effort,
        max_tool_output_tokens: args.max_tool_output_tokens,
        default_spec: -1,
        ..HarnessConfig::default()
    };

    let service = ResponsesService::new(
        eng_client,
        Some(Arc::clone(&manager)),
        tok,
        Arc::clone(&store),
        harness_cfg,
    );

    let handler = build_handler(service);
    let addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;

    info!(
        "Listening on http://{addr}/v1/responses (cache={})",
        args.cache_dir.display()
    );

    let shutdown = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    let _sig_guard = chardx::http_lite::SignalShutdownGuard::install(
        Arc::clone(&shutdown),
        Some(Box::new(|sig| {
            if sig == libc::SIGTERM {
                info!("SIGTERM received, shutting down...");
            } else {
                info!("SIGINT received, shutting down...");
            }
        })),
    )
    .ok();

    let serve_res = serve_blocking(listener, handler, shutdown, ServerConfig::default());

    manager.shutdown();
    store.close();
    info!("Shutdown complete.");

    serve_res.map_err(|e| format!("HTTP server error: {e}"))
}

fn invoked_as_basename() -> String {
    std::env::args()
        .next()
        .as_deref()
        .and_then(|s| Path::new(s).file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("chardx")
        .to_string()
}

fn main() {
    let prog = invoked_as_basename();
    let res = if prog == "qwen4-harness" {
        let mut argv: Vec<String> = std::env::args().collect();
        if !matches!(argv.get(1).map(String::as_str), Some("daemon" | "serve")) {
            argv.insert(1, "daemon".to_string());
        }
        let cli = Cli::parse_from(argv);
        match cli.command {
            Some(Commands::Daemon(d)) => run_daemon(*d),
            _ => unreachable!(),
        }
    } else if prog == "qwen4-download-weights" {
        let mut argv: Vec<String> = std::env::args().collect();
        if argv.get(1).map(String::as_str) != Some("download-weights") {
            argv.insert(1, "download-weights".to_string());
        }
        let cli = Cli::parse_from(argv);
        match cli.command {
            Some(Commands::DownloadWeights(d)) => run_download_weights(d),
            _ => unreachable!(),
        }
    } else {
        let cli = Cli::parse();
        match cli.command {
            Some(Commands::Daemon(d)) => run_daemon(*d),
            Some(Commands::DownloadWeights(d)) => run_download_weights(d),
            Some(Commands::Chat(c)) => chardx::tui::run_tui(c),
            Some(Commands::Resume(r)) => chardx::tui::run_resume(r),
            None => chardx::tui::run_tui(cli.chat),
        }
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
