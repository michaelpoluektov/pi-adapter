{
  description = "chardx — native Rust stateful OpenAI Responses API daemon and coding-agent TUI for radeon-slop-engine";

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
          chardx = pkgs.callPackage ./nix/chardx.nix {
            qwen4-engine = enginePkg;
          };
          qwen4-harness = pkgs.callPackage ./nix/harness.nix {
            inherit chardx;
          };
          pi-qwen4 = pkgs.callPackage ./nix/pi-qwen4.nix {
            inherit chardx;
          };
          qwen4-download-weights = pkgs.callPackage ./nix/download-weights.nix {
            inherit chardx;
          };
        in
        {
          inherit
            chardx
            qwen4-harness
            pi-qwen4
            qwen4-download-weights
            ;
          qwen4-engine = enginePkg;
          default = chardx;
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
        chardx = final.callPackage ./nix/chardx.nix {
          qwen4-engine = final.qwen4-engine;
        };
        qwen4-harness = final.callPackage ./nix/harness.nix {
          inherit (final) chardx;
        };
        pi-qwen4 = final.callPackage ./nix/pi-qwen4.nix {
          inherit (final) chardx;
        };
        qwen4-download-weights = final.callPackage ./nix/download-weights.nix {
          inherit (final) chardx;
        };
      };

      nixosModules = {
        chardx = import ./nix/module.nix self;
        qwen4-harness = self.nixosModules.chardx;
        default = self.nixosModules.chardx;
      };

      homeManagerModules = {
        chardx = import ./nix/home-module.nix self;
        qwen4-pi = self.homeManagerModules.chardx;
        default = self.homeManagerModules.chardx;
      };

      formatter = forAllSystems (system: nixpkgs.legacyPackages.${system}.nixfmt);
    };
}
