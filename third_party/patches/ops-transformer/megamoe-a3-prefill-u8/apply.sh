#!/usr/bin/env bash
# Explicitly opt in on a clean ops-transformer checkout. Do not build or install.
set -euo pipefail
if [[ $# != 1 ]]; then
    printf 'Usage: bash %s <ops-transformer checkout>\n' "$0" >&2
    exit 2
fi

patch_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$1" && pwd -P)
base=814116886e54f04053f8870a400dfd31c46bf53c
if [[ $(git -C "$repo" rev-parse --show-toplevel) != "$repo" ||
      $(git -C "$repo" rev-parse HEAD) != "$base" ]]; then
    printf 'Expected the ops-transformer root at %s\n' "$base" >&2
    exit 2
fi
if [[ -n $(git -C "$repo" status --porcelain) ]]; then
    printf 'Refusing to modify a dirty ops-transformer checkout\n' >&2
    exit 2
fi

cd -- "$repo"
if command -v sha256sum >/dev/null; then
    verify=(sha256sum -c)
else
    verify=(shasum -a 256 -c)
fi
git apply --check --index --whitespace=error "$patch_dir/u8.patch"
git apply --whitespace=error "$patch_dir/u8.patch"
"${verify[@]}" "$patch_dir/SHA256SUMS"
