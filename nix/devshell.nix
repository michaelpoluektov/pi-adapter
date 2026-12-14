{
  mkShell,
  rustc,
  cargo,
  rustfmt,
  clippy,
  pkg-config,
  sqlite,
  openssl,
  nixfmt,
}:

mkShell {
  name = "chardx-dev";
  packages = [
    rustc
    cargo
    rustfmt
    clippy
    pkg-config
    sqlite
    openssl
    nixfmt
  ];
  CARGO_BUILD_JOBS = "2";
}
