{
  stdenvNoCC,
  makeBinaryWrapper,
  chardx,
}:

stdenvNoCC.mkDerivation {
  pname = "qwen4-download-weights";
  version = chardx.version;
  dontUnpack = true;
  dontBuild = true;

  nativeBuildInputs = [ makeBinaryWrapper ];

  installPhase = ''
    runHook preInstall
    mkdir -p "$out/bin"
    makeBinaryWrapper "${chardx}/bin/chardx" "$out/bin/qwen4-download-weights" \
      --argv0 "chardx" \
      --add-flags "download-weights"
    runHook postInstall
  '';

  meta = {
    description = "Download and SHA-256 verify Qwen4-35B-A3B Strata weights and tokenizer (native Rust chardx)";
    mainProgram = "qwen4-download-weights";
    platforms = [ "x86_64-linux" ];
  };
}
