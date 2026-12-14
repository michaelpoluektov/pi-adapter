{
  mkShell,
  python3,
  ruff,
  nixfmt,
}:

mkShell {
  name = "pi-adapter-dev";
  packages = [
    (python3.withPackages (ps: [
      ps.tokenizers
      ps.pytest
    ]))
    ruff
    nixfmt
  ];
}
