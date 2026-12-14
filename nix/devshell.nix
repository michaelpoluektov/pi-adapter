{
  mkShell,
  rustc,
  cargo,
  rustfmt,
  clippy,
  pkg-config,
  sqlite,
  openssl,
  bubblewrap,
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
    bubblewrap
    nixfmt
  ];
  CARGO_BUILD_JOBS = "2";
}
