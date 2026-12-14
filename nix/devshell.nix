{
  mkShell,
  rustc,
  cargo,
  rustfmt,
  clippy,
  pkg-config,
  sqlite,
  bubblewrap,
  curl,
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
    bubblewrap
    curl
    nixfmt
  ];
  CARGO_BUILD_JOBS = "2";
}
