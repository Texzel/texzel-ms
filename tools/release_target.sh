#!/usr/bin/env bash
# Write the release file of one version of the stack, the file that `texzel-release add` lists as a target `ms/<channel>/texzel-ms-<version>.json`.
# It holds the git commit and the git tree hash of that commit, which `stack update` checks before it moves to the version.
#
# Usage: tools/release_target.sh REV VERSION [OUTDIR]
#   REV      a tag, branch or commit of this repository (REPO=<folder> picks another repository)
#   VERSION  X.Y.Z, X.Y.Z-beta.N (the channel of the release follows from it)
#   OUTDIR   where the file goes (default: the current folder)
# Prints the path of the file. Then publish it with the texzel-updates tool (README, "Releasing a version").
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  sed -n '2,10p' "$0" >&2
  exit 2
fi
rev="$1" version="$2" out="${3:-.}"
repo="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

if ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-beta\.[0-9]+)?$ ]]; then
  echo "version $version must be X.Y.Z or X.Y.Z-beta.N" >&2
  exit 2
fi
commit="$(git -C "$repo" rev-parse --verify --quiet "$rev^{commit}")" || { echo "no commit called $rev in $repo" >&2; exit 1; }
tree="$(git -C "$repo" rev-parse "$commit^{tree}")"

mkdir -p "$out"
file="$out/texzel-ms-$version.json"
printf '{"commit": "%s", "tree": "%s"}\n' "$commit" "$tree" > "$file"
echo "$file"
