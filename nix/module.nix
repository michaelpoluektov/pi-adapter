self:
{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.services.qwen4-harness;
  system = pkgs.stdenv.hostPlatform.system;
  defaultChardxPkg =
    self.packages.${system}.chardx or (throw "services.qwen4-harness: unsupported system ${system}");
  defaultHarnessPkg =
    self.packages.${system}.qwen4-harness
      or (throw "services.qwen4-harness: unsupported system ${system}");
  defaultEnginePkg =
    self.packages.${system}.qwen4-engine
      or (throw "services.qwen4-harness: unsupported system ${system}");
  defaultPiPkg =
    self.packages.${system}.pi-qwen4 or (throw "services.qwen4-harness: unsupported system ${system}");
  defaultDownloadPkg =
    self.packages.${system}.qwen4-download-weights
      or (throw "services.qwen4-harness: unsupported system ${system}");

  harnessArgs = [
    "--host"
    cfg.host
    "--port"
    (toString cfg.port)
    "--engine"
    (lib.getExe cfg.enginePackage)
    "--model"
    cfg.modelPath
    "--tokenizer"
    cfg.tokenizerPath
    "--model-id"
    cfg.modelId
    "--default-effort"
    cfg.defaultEffort
    "--cache-dir"
    cfg.cacheDir
    "--cache-max-gib"
    (toString cfg.cacheMaxGib)
    "--checkpoint-interval"
    (toString cfg.checkpointIntervalTokens)
    "--max-tool-output-tokens"
    (toString cfg.maxToolOutputTokens)
    "--ram-headroom-mib"
    (toString cfg.ramHeadroomMib)
    "--required-ram-mib"
    (toString cfg.requiredRamMib)
    "--lease-grace"
    (toString cfg.leaseGraceSeconds)
    "--idle-timeout"
    (toString cfg.idleTimeoutSeconds)
  ]
  ++ lib.optionals cfg.eagerLoad [
    "--eager-load"
  ]
  ++ lib.optionals (cfg.poolMib != null) [
    "--pool-mib"
    (toString cfg.poolMib)
  ]
  ++ lib.optionals (cfg.kvFormat != null) [
    "--kv"
    cfg.kvFormat
  ]
  ++ lib.optionals (cfg.maxContext != null) [
    "--max-ctx"
    (toString cfg.maxContext)
  ]
  ++ lib.optionals (cfg.chunkSize != null) [
    "--chunk"
    (toString cfg.chunkSize)
  ]
  ++ lib.optionals (cfg.embedIo != null) [
    "--embed-io"
    cfg.embedIo
  ]
  ++ lib.optionals (cfg.plePath != null) (
    [
      "--ple-gguf"
      cfg.plePath
    ]
    ++ lib.optionals (cfg.pleIo != null) [
      "--ple-io"
      cfg.pleIo
    ]
  )
  ++ lib.optionals (cfg.mtpPath != null) (
    [
      "--mtp"
      cfg.mtpPath
    ]
    ++ lib.optionals (cfg.mtpTree != null) [
      (if cfg.mtpTree then "--mtp-tree" else "--no-mtp-tree")
    ]
    ++ lib.optionals (cfg.mtpMaxN != null) [
      "--mtp-max-n"
      (toString cfg.mtpMaxN)
    ]
    ++ lib.optionals (cfg.mtpExpertModel != null) [
      "--mtp-expert-model"
      cfg.mtpExpertModel
    ]
    ++ lib.optionals (cfg.mtpScreen != null) [
      (if cfg.mtpScreen then "--mtp-screen" else "--no-mtp-screen")
    ]
  )
  ++ lib.optionals (cfg.lookup != null) [
    "--lookup"
    (toString cfg.lookup)
  ]
  ++ lib.optionals (cfg.visionPath != null) [
    "--vision"
    cfg.visionPath
  ]
  ++ lib.concatMap (arg: [
    "--extra-engine-arg"
    arg
  ]) cfg.extraEngineArgs;

  sliceName = lib.removeSuffix ".slice" cfg.slice;

  isHomePath = path: lib.hasPrefix "/home/" path || lib.hasPrefix "/root/" path;
  modelDir = builtins.dirOf cfg.modelPath;
  useDefaultCacheDir = cfg.cacheDir == "/var/cache/qwen4-harness";

  memoryPolicyConfig =
    lib.optionalAttrs (cfg.memoryMax != null) {
      MemoryMax = cfg.memoryMax;
    }
    // lib.optionalAttrs (cfg.memoryHigh != null) {
      MemoryHigh = cfg.memoryHigh;
    }
    // lib.optionalAttrs (cfg.memoryLow != null) {
      MemoryLow = cfg.memoryLow;
    };
in
{
  options.services.qwen4-harness = {
    enable = lib.mkEnableOption "Stateful OpenAI Responses API harness for qwen4-engine";

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultHarnessPkg;
      defaultText = lib.literalExpression "inputs.pi-adapter.packages.\${pkgs.stdenv.hostPlatform.system}.qwen4-harness";
      description = "The qwen4-harness daemon package.";
    };

    enginePackage = lib.mkOption {
      type = lib.types.package;
      default = defaultEnginePkg;
      defaultText = lib.literalExpression "inputs.pi-adapter.packages.\${pkgs.stdenv.hostPlatform.system}.qwen4-engine";
      description = "The qwen4-engine package launched by the harness.";
    };

    installPi = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Install the preconfigured `pi-qwen4` wrapper into `environment.systemPackages`.";
    };

    piPackage = lib.mkOption {
      type = lib.types.package;
      default = defaultPiPkg;
      defaultText = lib.literalExpression "inputs.pi-adapter.packages.\${pkgs.stdenv.hostPlatform.system}.pi-qwen4";
      description = "The wrapped pi package installed when `installPi` is enabled.";
    };

    host = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1";
      description = "HTTP listen address.";
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 8787;
      description = "HTTP listen port.";
    };

    modelPath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4/Qwen4-35B-A3B-Compact-v3.strata";
      description = "Path to the Qwen4 `.strata` checkpoint on disk.";
    };

    tokenizerPath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4/tokenizer.json";
      description = "Path to Qwen4 `tokenizer.json` on disk.";
    };

    plePath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4/Qwen4-35B-A3B-PLE-Q4.gguf";
      description = "Optional path to the PLE GGUF table.";
    };

    pleIo = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "auto"
          "direct"
          "ram"
          "mmap"
        ]
      );
      default = null;
      description = "Optional I/O mode override for the PLE table (`--ple-io`); `null` uses the engine default.";
    };

    embedIo = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "auto"
          "disk"
          "host"
          "gpu"
        ]
      );
      default = null;
      description = "Optional storage mode override for `embed_tokens` (`--embed-io`); `null` uses the engine default.";
    };

    mtpPath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4/Qwen4-35B-A3B-MTP.strata";
      description = "Optional path to the MTP speculative drafter `.strata` checkpoint.";
    };

    visionPath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4/Qwen4-35B-A3B-Vision.strata";
      description = "Optional path to the on-demand Vision `.strata` checkpoint.";
    };

    modelId = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-35b-a3b-compact";
      description = "Model ID advertised by `/v1/models`.";
    };

    defaultEffort = lib.mkOption {
      type = lib.types.enum [
        "off"
        "low"
        "high"
        "xhigh"
      ];
      default = "high";
      description = "Default Qwen4 reasoning effort.";
    };

    poolMib = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.unsigned;
      default = null;
      example = 18432;
      description = "Optional StaticPool memory cap override in MiB (`--pool-mib`); `null` uses the engine default.";
    };

    kvFormat = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "fp16"
          "int8"
          "fp8"
          "k8v4"
          "q4_0"
        ]
      );
      default = null;
      description = "Optional KV cache quantization format override (`--kv`); `null` uses the engine default.";
    };

    maxContext = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = null;
      example = 32768;
      description = "Optional maximum context window override in tokens (`--max-ctx`); `null` uses the engine default.";
    };

    chunkSize = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = null;
      example = 1024;
      description = "Optional prefill chunk size override in tokens (`--chunk`); `null` uses the engine default.";
    };

    mtpTree = lib.mkOption {
      type = lib.types.nullOr lib.types.bool;
      default = null;
      description = "Optional branching tree MTP speculative verification override (`--mtp-tree` / `--no-mtp-tree`); `null` uses the engine default.";
    };

    mtpMaxN = lib.mkOption {
      type = lib.types.nullOr (lib.types.ints.between 2 16);
      default = null;
      description = "Optional maximum dynamic MTP verify window override (`--mtp-max-n`); `null` uses the engine default.";
    };

    mtpExpertModel = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "auto"
          "tierc"
          "tierb"
          "tiera"
          "uniform"
        ]
      );
      default = null;
      description = "Optional dynamic MTP expert cost model tier override (`--mtp-expert-model`); `null` uses the engine default.";
    };

    mtpScreen = lib.mkOption {
      type = lib.types.nullOr lib.types.bool;
      default = null;
      description = "Optional Section 2 MTP screen head override (`--mtp-screen` / `--no-mtp-screen`); `null` uses the engine default.";
    };

    lookup = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.unsigned;
      default = null;
      description = "Optional suffix-lookup minimum match length override (`--lookup`; `0` disables); `null` uses the engine default.";
    };

    cacheDir = lib.mkOption {
      type = lib.types.str;
      default = "/var/cache/qwen4-harness";
      description = "Directory storing SQLite DAG index, append-only `.kv` branch files, and `.gdn` snapshots.";
    };

    cacheMaxGib = lib.mkOption {
      type = lib.types.number;
      default = 16;
      description = "Maximum disk quota in GiB for KV/GDN snapshots.";
    };

    checkpointIntervalTokens = lib.mkOption {
      type = lib.types.ints.positive;
      default = 4096;
      description = "Auto-checkpoint interval in tokens during long tool loops.";
    };

    maxToolOutputTokens = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 2048;
      description = "Maximum Qwen4 tokens allowed per tool output before middle-truncation (`--max-tool-output-tokens`; 0 disables capping).";
    };

    eagerLoad = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Load model weights immediately on service startup instead of on demand via pi session leases.";
    };

    ramHeadroomMib = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 1536;
      description = "Minimum free OS RAM headroom (MiB) required above the model footprint before loading weights.";
    };

    requiredRamMib = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 0;
      description = "Override estimated model RAM footprint in MiB (0 = auto-estimate from checkpoint sizes).";
    };

    leaseGraceSeconds = lib.mkOption {
      type = lib.types.number;
      default = 15;
      description = "Seconds to keep model weights loaded after the last pi session releases its lease.";
    };

    idleTimeoutSeconds = lib.mkOption {
      type = lib.types.number;
      default = 0;
      description = "Optional inactivity timeout in seconds to unload weights even while a lease is held (0 = disabled).";
    };

    extraEngineArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Additional flags forwarded to `qwen4-engine`.";
    };

    environment = lib.mkOption {
      type = lib.types.attrsOf lib.types.str;
      default = { };
      description = "Extra environment variables for the service.";
    };

    user = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-harness";
      description = "Service user account.";
    };

    group = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-harness";
      description = "Service primary group.";
    };

    createUser = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Create the system user and group when not running as an existing user.";
    };

    slice = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-engine.slice";
      description = "Systemd slice owning the engine + harness memory policy.";
    };

    memoryMax = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "20G";
      description = "Hard cgroup `MemoryMax` limit.";
    };

    memoryHigh = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "19G";
      description = "Throttling cgroup `MemoryHigh` limit.";
    };

    memoryLow = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "16G";
      description = "Best-effort cgroup `MemoryLow` protection.";
    };

    limitMemlock = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = "20G";
      description = "Systemd `LimitMEMLOCK` ceiling for zero-copy UMA / pinned GPU memory.";
    };

    oomScoreAdjust = lib.mkOption {
      type = lib.types.nullOr (lib.types.ints.between (-1000) 1000);
      default = null;
      example = 200;
      description = "Optional `OOMScoreAdjust` for the harness + engine slice.";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.modelPath != null;
        message = "services.qwen4-harness.modelPath must be set when services.qwen4-harness.enable is true.";
      }
      {
        assertion = cfg.tokenizerPath != null;
        message = "services.qwen4-harness.tokenizerPath must be set when services.qwen4-harness.enable is true.";
      }
    ];

    environment.systemPackages = [
      defaultChardxPkg
      cfg.package
      cfg.enginePackage
      defaultDownloadPkg
    ]
    ++ lib.optionals cfg.installPi [ cfg.piPackage ];

    systemd.tmpfiles.rules =
      lib.optionals (!isHomePath modelDir) [
        "d ${modelDir} 0755 ${cfg.user} ${cfg.group} -"
      ]
      ++ lib.optionals (!useDefaultCacheDir && !isHomePath cfg.cacheDir) [
        "d ${cfg.cacheDir} 0750 ${cfg.user} ${cfg.group} -"
      ];

    users.users = lib.mkIf (cfg.createUser && cfg.user != "root") {
      ${cfg.user} = {
        isSystemUser = true;
        group = cfg.group;
        extraGroups = [
          "render"
          "video"
        ];
        description = "Qwen4 stateful harness service user";
      };
    };

    users.groups = lib.mkIf (cfg.createUser && cfg.group != "root") {
      ${cfg.group} = { };
    };

    systemd.slices.${sliceName} = {
      description = "Resource slice for Qwen4 inference engine and harness";
      sliceConfig = {
        MemoryAccounting = true;
      }
      // memoryPolicyConfig;
    };

    systemd.services.qwen4-harness = {
      description = "Qwen4 stateful OpenAI Responses API harness";
      after = [ "local-fs.target" ];
      wantedBy = [ "multi-user.target" ];
      environment = cfg.environment;
      unitConfig = {
        ConditionPathExists = [
          cfg.modelPath
          cfg.tokenizerPath
        ];
      };

      serviceConfig = {
        Type = "simple";
        Slice = cfg.slice;
        User = cfg.user;
        Group = cfg.group;
        SupplementaryGroups = [
          "render"
          "video"
        ];
        ExecStart = "${lib.getExe cfg.package} ${lib.escapeShellArgs harnessArgs}";
        Restart = "on-failure";
        RestartSec = 5;
        MemoryAccounting = true;
        NoNewPrivileges = true;
        PrivateTmp = true;
        PrivateDevices = false;
        ProtectSystem = "strict";
        ProtectKernelTunables = true;
        ProtectKernelModules = true;
        ProtectControlGroups = true;
      }
      // lib.optionalAttrs useDefaultCacheDir {
        CacheDirectory = "qwen4-harness";
        CacheDirectoryMode = "0750";
      }
      // lib.optionalAttrs (!useDefaultCacheDir) {
        ReadWritePaths = [ cfg.cacheDir ];
      }
      // memoryPolicyConfig
      // lib.optionalAttrs (cfg.limitMemlock != null) {
        LimitMEMLOCK = cfg.limitMemlock;
      }
      // lib.optionalAttrs (cfg.oomScoreAdjust != null) {
        OOMScoreAdjust = cfg.oomScoreAdjust;
      };
    };
  };
}
