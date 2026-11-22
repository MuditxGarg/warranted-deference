#!/usr/bin/env bash
# Pack generated data into tracked archives, or unpack them after a clone.
# Usage: bash scripts/data_archive.sh pack|unpack
set -euo pipefail
cd "$(dirname "$0")/../data"

pack() {  # archive name, paths relative to data/
  local name=$1
  shift
  tar --sort=name --mtime="2026-11-21 00:00:00Z" --owner=0 --group=0 --numeric-owner -cf - "$@" \
    | gzip -9n > "archives/$name.tar.gz"
}

case "${1:-}" in
  pack)
    mkdir -p archives
    pack qwen2.5-3b closed_book/qwen2.5-3b.jsonl groups/qwen2.5-3b samples self
    pack qwen2.5-1.5b closed_book/qwen2.5-1.5b.jsonl groups/qwen2.5-1.5b
    pack qwen2.5-3b_v1 groups/qwen2.5-3b_v1
    (cd archives && sha256sum *.tar.gz > SHA256SUMS)
    ;;
  unpack)
    (cd archives && sha256sum -c SHA256SUMS)
    for a in archives/*.tar.gz; do tar -xzf "$a"; done
    ;;
  *)
    echo "usage: $0 pack|unpack" >&2
    exit 1
    ;;
esac
