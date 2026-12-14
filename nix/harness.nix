{
  stdenvNoCC,
  makeBinaryWrapper,
  chardx,
}:

stdenvNoCC.mkDerivation {
  pname = "qwen4-harness";
  version = chardx.version;
  dontUnpack = true;
  dontBuild = true;

  nativeBuildInputs = [ makeBinaryWrapper ];

  installPhase = ''
    runHook preInstall
    mkdir -p "$out/bin"
    makeBinaryWrapper "${chardx}/bin/chardx" "$out/bin/qwen4-harness" \
      --argv0 "chardx" \
      --add-flags "daemon"
    runHook postInstall
  '';

  meta = {
    description = "Stateful OpenAI Responses API daemon for radeon-slop-engine (native Rust chardx)";
    mainProgram = "qwen4-harness";
    platforms = [ "x86_64-linux" ];
  };
}
