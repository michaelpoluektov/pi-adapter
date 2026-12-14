{
  lib,
  python3Packages,
  qwen4-engine ? null,
  enableTests ? true,
}:

let
  fs = lib.fileset;
  src = fs.toSource {
    root = ./..;
    fileset = fs.unions [
      ../pyproject.toml
      ../qwen4_harness
      ../tests
    ];
  };
in
python3Packages.buildPythonApplication {
  pname = "qwen4-harness";
  version = "0.1.0";
  pyproject = true;
  inherit src;

  build-system = [ python3Packages.setuptools ];

  dependencies = [
    python3Packages.tokenizers
  ];

  makeWrapperArgs = lib.optionals (qwen4-engine != null) [
    "--prefix"
    "PATH"
    ":"
    (lib.makeBinPath [ qwen4-engine ])
  ];

  doCheck = enableTests;

  checkPhase = ''
    runHook preCheck
    python3 -m unittest discover -s tests -p "test_*.py" -v
    runHook postCheck
  '';

  meta = {
    description = "Stateful OpenAI Responses API harness for radeon-slop-engine";
    mainProgram = "qwen4-harness";
    platforms = [ "x86_64-linux" ];
  };
}
