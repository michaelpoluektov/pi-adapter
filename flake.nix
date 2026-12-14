{
  description = "Stateful OpenAI Responses API harness and pi adapter for radeon-slop-engine";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    radeon-slop-engine = {
      url = "github:michaelpoluektov/radeon-slop-engine";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      radeon-slop-engine,
    }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          enginePkg = radeon-slop-engine.packages.${system}.qwen4-engine;
          qwen4-harness = pkgs.callPackage ./nix/harness.nix {
            qwen4-engine = enginePkg;
          };
          pi-qwen4 = pkgs.callPackage ./nix/pi-qwen4.nix { };
          qwen4-download-weights = pkgs.callPackage ./nix/download-weights.nix { };
        in
        {
          inherit qwen4-harness pi-qwen4 qwen4-download-weights;
          qwen4-engine = enginePkg;
          default = pi-qwen4;
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        {
          default = pkgs.callPackage ./nix/devshell.nix { };
        }
      );

      overlays.default = final: prev: {
        qwen4-engine = radeon-slop-engine.packages.${prev.stdenv.hostPlatform.system}.qwen4-engine;
        qwen4-harness = final.callPackage ./nix/harness.nix {
          qwen4-engine = final.qwen4-engine;
        };
        pi-qwen4 = final.callPackage ./nix/pi-qwen4.nix { };
        qwen4-download-weights = final.callPackage ./nix/download-weights.nix { };
      };

      nixosModules = {
        qwen4-harness = import ./nix/module.nix self;
        default = self.nixosModules.qwen4-harness;
      };

      homeManagerModules = {
        qwen4-pi = import ./nix/home-module.nix self;
        default = self.homeManagerModules.qwen4-pi;
      };

      formatter = forAllSystems (system: nixpkgs.legacyPackages.${system}.nixfmt);
    };
}
