self:
{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.programs.pi-qwen4;
  system = pkgs.stdenv.hostPlatform.system;
  defaultChardxPkg =
    self.packages.${system}.chardx or (throw "programs.pi-qwen4: unsupported system ${system}");
  defaultPiPkg =
    self.packages.${system}.pi-qwen4 or (throw "programs.pi-qwen4: unsupported system ${system}");
in
{
  options.programs.pi-qwen4 = {
    enable = lib.mkEnableOption "native Rust chardx coding-agent TUI for the local stateful Qwen4 Responses daemon";

    installWrapper = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Install the `chardx` and `pi-qwen4` binaries.";
    };

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPiPkg;
      defaultText = lib.literalExpression "inputs.pi-adapter.packages.\${pkgs.stdenv.hostPlatform.system}.pi-qwen4";
      description = "The preconfigured pi-qwen4 compatibility wrapper package.";
    };

    installGlobalExtension = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Deprecated no-op (chardx is a 100% native Rust replacement with no Node pi extensions).";
    };

    confirmWrites = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Require interactive approval before running `write`, `edit`, `bash`, or other non-read-only tools.";
    };

    harnessUrl = lib.mkOption {
      type = lib.types.str;
      default = "http://127.0.0.1:8787/v1";
      description = "Base URL of the local `chardx` / `qwen4-harness` Responses API.";
    };

    modelId = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-35b-a3b-compact";
      description = "Default model ID.";
    };

    contextWindow = lib.mkOption {
      type = lib.types.ints.positive;
      default = 32768;
      description = "Advertised context window size in tokens.";
    };

    maxTokens = lib.mkOption {
      type = lib.types.ints.positive;
      default = 8192;
      description = "Advertised max output tokens per turn.";
    };
  };

  config = lib.mkIf cfg.enable {
    home.packages = lib.optionals cfg.installWrapper [
      defaultChardxPkg
      cfg.package
    ];

    home.sessionVariables = {
      QWEN4_HARNESS_URL = cfg.harnessUrl;
      QWEN4_MODEL_ID = cfg.modelId;
      QWEN4_CONTEXT_WINDOW = toString cfg.contextWindow;
      QWEN4_MAX_TOKENS = toString cfg.maxTokens;
    }
    // lib.optionalAttrs (!cfg.confirmWrites) {
      QWEN4_ALLOW_UNCONFIRMED_WRITES = "1";
    };
  };
}
