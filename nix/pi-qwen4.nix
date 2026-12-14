{
  lib,
  stdenvNoCC,
  makeBinaryWrapper,
  pi-coding-agent,
  defaultHarnessUrl ? "http://127.0.0.1:8787/v1",
  defaultModelId ? "qwen4-35b-a3b-compact",
  defaultContextWindow ? 32768,
  defaultMaxTokens ? 8192,
  confirmWrites ? true,
}:

stdenvNoCC.mkDerivation {
  pname = "pi-qwen4";
  version = pi-coding-agent.version;
  dontUnpack = true;
  dontBuild = true;

  nativeBuildInputs = [ makeBinaryWrapper ];

  installPhase = ''
    runHook preInstall
    mkdir -p "$out/bin" "$out/share/pi-qwen4"
    cp ${../pi_extension/qwen4-stateful.ts} "$out/share/pi-qwen4/qwen4-stateful.ts"
    cp ${../pi_extension/confirm-writes.ts} "$out/share/pi-qwen4/confirm-writes.ts"
    makeBinaryWrapper "${lib.getExe pi-coding-agent}" "$out/bin/pi-qwen4" \
      --set-default QWEN4_HARNESS_URL "${defaultHarnessUrl}" \
      --set-default QWEN4_MODEL_ID "${defaultModelId}" \
      --set-default QWEN4_CONTEXT_WINDOW "${toString defaultContextWindow}" \
      --set-default QWEN4_MAX_TOKENS "${toString defaultMaxTokens}" \
      --add-flags "--extension $out/share/pi-qwen4/qwen4-stateful.ts" \
      ${lib.optionalString confirmWrites ''--add-flags "--extension $out/share/pi-qwen4/confirm-writes.ts" \''}
      --add-flags "--provider qwen4" \
      --add-flags "--model ${defaultModelId}"
    runHook postInstall
  '';

  meta = {
    description = "pi coding agent preconfigured with the local stateful Qwen4 Responses API extension";
    mainProgram = "pi-qwen4";
    platforms = [ "x86_64-linux" ];
  };
}
