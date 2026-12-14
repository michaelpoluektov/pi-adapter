{
  lib,
  rustPlatform,
  pkg-config,
  sqlite,
  openssl,
  makeBinaryWrapper,
  qwen4-engine ? null,
  enableTests ? true,
}:

let
  fs = lib.fileset;
  src = fs.toSource {
    root = ./..;
    fileset = fs.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../src
      ../tests
    ];
  };
in
rustPlatform.buildRustPackage {
  pname = "chardx";
  version = "0.1.0";
  inherit src;

  cargoLock.lockFile = ../Cargo.lock;

  nativeBuildInputs = [
    pkg-config
    makeBinaryWrapper
  ];

  buildInputs = [
    sqlite
    openssl
  ];

  doCheck = enableTests;

  postInstall = lib.optionalString (qwen4-engine != null) ''
    mkdir -p "$out/libexec"
    mv "$out/bin/chardx" "$out/libexec/chardx"
    makeBinaryWrapper "$out/libexec/chardx" "$out/bin/chardx" \
      --prefix PATH : "${lib.makeBinPath [ qwen4-engine ]}"
  '';

  meta = {
    description = "Native Rust stateful OpenAI Responses API daemon and coding-agent TUI for radeon-slop-engine";
    mainProgram = "chardx";
    platforms = [ "x86_64-linux" ];
  };
}
