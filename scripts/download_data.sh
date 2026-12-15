#!/usr/bin/env bash
# Run from the repository root. Allow about 120 GB free during installation.
set -euo pipefail

archive=festive-data-v1.0.tar.gz
archive_bytes=52003706188
sha256=21b9158685200f5453c08d6ed557b6e88a1798680a944bd0386a5edf0b443602
sdr_id=${1:-bj377cx2915}

fail() { echo "$*" >&2; exit 1; }

[[ . -ef "$(dirname "${BASH_SOURCE[0]}")/.." && -f src/festive/__init__.py ]] ||
    fail "Run bash scripts/download_data.sh from the FESTiVE repository root."
[[ ! -e data && ! -L data ]] || fail "data/ already exists. Leaving it untouched."

# Preserve a manually downloaded archive. Only clean up our own download.
file="$archive"
if [[ ! -f "$file" ]]; then
    mkdir -p tmp
    file="tmp/$archive.part"
    [[ ! -L "$file" ]] || fail "Refusing to write through a symlink at $file."
    if [[ ! -f "$file" || $(stat -c %s "$file") -lt $archive_bytes ]]; then
        wget -c -O "$file" "https://stacks.stanford.edu/file/$sdr_id/$archive"
    fi
fi

echo "Verifying $archive..."
echo "$sha256  $file" | sha256sum -c - ||
    fail "Checksum mismatch. Check $file or remove it and retry."

echo "Extracting data..."
stage=$(mktemp -d .festive-XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
tar --no-same-owner -xzf "$file" -C "$stage"
for path in README.md fig2 fig4 fig5-7 fig8-9; do
    [[ -e "$stage/data/$path" ]] || fail "Missing data/$path in the archive."
done

mv -nT "$stage/data" data
[[ ! -e "$stage/data" ]] || fail "data/ appeared during extraction. Leaving it untouched."
if [[ "$file" != "$archive" ]]; then
    rm -- "$file"
fi
echo "FESTiVE data installed in ./data/"
