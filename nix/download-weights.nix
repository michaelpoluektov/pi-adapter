{
  lib,
  writeShellApplication,
  coreutils,
  curl,
  gawk,
}:

writeShellApplication {
  name = "qwen4-download-weights";
  runtimeInputs = [
    coreutils
    curl
    gawk
  ];
  text = lib.removePrefix "#!/usr/bin/env bash\nset -euo pipefail\n" (
    builtins.readFile ../scripts/qwen4-download-weights
  );
  meta = {
    description = "Download and SHA-256 verify Qwen4-35B-A3B Strata weights and tokenizer";
    mainProgram = "qwen4-download-weights";
    platforms = [ "x86_64-linux" ];
  };
}
