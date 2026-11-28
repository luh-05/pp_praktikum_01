{
  description = "pp project 01 flake";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        nativeBuildInputs = with pkgs; [
          pkg-config
        ];
        buildInputs = with pkgs; [
          gcc13
          clang-tools
          cmake
          gnumake
          pkg-config
          lazygit
          cloc
          spdlog
          gtest
          valgrind
        ];
      in
      {
        devShell = pkgs.mkShellNoCC {
          inherit buildInputs;
          shellHook = ''
            alias la="eza -lA"
          '';
        };
      }
    );
}
