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
  defaultPiPkg =
    self.packages.${system}.pi-qwen4 or (throw "programs.pi-qwen4: unsupported system ${system}");
in
{
  options.programs.pi-qwen4 = {
    enable = lib.mkEnableOption "pi coding agent integration with the local stateful Qwen4 Responses harness";

    installWrapper = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Install the `pi-qwen4` wrapper binary.";
    };

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPiPkg;
      defaultText = lib.literalExpression "inputs.pi-adapter.packages.\${pkgs.stdenv.hostPlatform.system}.pi-qwen4";
      description = "The wrapped pi-qwen4 package.";
    };

    installGlobalExtension = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Install `qwen4-stateful.ts` into `~/.pi/agent/extensions/` so plain `pi` also sees the `qwen4` provider.";
    };

    confirmWrites = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Install `qwen4-confirm-writes.ts` so `write`, `edit`, `bash`, and other non-read-only tools require interactive approval.";
    };

    harnessUrl = lib.mkOption {
      type = lib.types.str;
      default = "http://127.0.0.1:8787/v1";
      description = "Base URL of the local `qwen4-harness` Responses API.";
    };

    modelId = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-35b-a3b-compact";
      description = "Default model ID registered under the `qwen4` provider.";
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
    home.packages = lib.optionals cfg.installWrapper [ cfg.package ];

    home.file.".pi/agent/extensions/qwen4-stateful.ts" = lib.mkIf cfg.installGlobalExtension {
      source = ../pi_extension/qwen4-stateful.ts;
    };

    home.file.".pi/agent/extensions/qwen4-confirm-writes.ts" =
      lib.mkIf (cfg.installGlobalExtension && cfg.confirmWrites)
        {
          source = ../pi_extension/confirm-writes.ts;
        };

    home.sessionVariables = {
      QWEN4_HARNESS_URL = cfg.harnessUrl;
      QWEN4_MODEL_ID = cfg.modelId;
      QWEN4_CONTEXT_WINDOW = toString cfg.contextWindow;
      QWEN4_MAX_TOKENS = toString cfg.maxTokens;
    };
  };
}
