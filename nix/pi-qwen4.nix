{
  lib,
  stdenvNoCC,
  makeBinaryWrapper,
  chardx,
  defaultHarnessUrl ? "http://127.0.0.1:8787/v1",
  defaultModelId ? "qwen4-35b-a3b-compact",
  defaultContextWindow ? 32768,
  defaultMaxTokens ? 8192,
  confirmWrites ? true,
}:

let
  wrapperArgs = [
    "--argv0"
    "chardx"
    "--set-default"
    "QWEN4_HARNESS_URL"
    defaultHarnessUrl
    "--set-default"
    "QWEN4_MODEL_ID"
    defaultModelId
    "--set-default"
    "QWEN4_CONTEXT_WINDOW"
    (toString defaultContextWindow)
    "--set-default"
    "QWEN4_MAX_TOKENS"
    (toString defaultMaxTokens)
    "--add-flags"
    "chat"
  ]
  ++ lib.optionals (!confirmWrites) [
    "--set-default"
    "QWEN4_ALLOW_UNCONFIRMED_WRITES"
    "1"
    "--add-flags"
    "--allow-unconfirmed-writes"
  ];
in
stdenvNoCC.mkDerivation {
  pname = "pi-qwen4";
  version = chardx.version;
  dontUnpack = true;
  dontBuild = true;

  nativeBuildInputs = [ makeBinaryWrapper ];

  installPhase = ''
    runHook preInstall
    mkdir -p "$out/bin"
    makeBinaryWrapper "${chardx}/bin/chardx" "$out/bin/pi-qwen4" ${lib.escapeShellArgs wrapperArgs}
    runHook postInstall
  '';

  meta = {
    description = "Native Rust chardx coding-agent TUI preconfigured for the local stateful Qwen4 daemon (pi-qwen4 compat)";
    mainProgram = "pi-qwen4";
    platforms = [ "x86_64-linux" ];
  };
}
