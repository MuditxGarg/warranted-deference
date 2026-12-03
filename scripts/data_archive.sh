#!/usr/bin/env bash
# Pack generated data and shared adapters into tracked archives, or unpack them after a clone.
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
    # Weights, tokenizer and logs only; training_args.bin is a pickle and is not shared.
    mkdir -p ../models
    tar -C .. --sort=name --mtime="2026-11-21 00:00:00Z" --owner=0 --group=0 --numeric-owner \
      --exclude=training_args.bin --exclude=README.md -cf - checkpoints/qwen2.5-1.5b_sft \
      | gzip -9n > ../models/qwen2.5-1.5b_sft.tar.gz
    (cd ../models && sha256sum *.tar.gz > SHA256SUMS)
    ;;
  unpack)
    (cd archives && sha256sum -c SHA256SUMS)
    for a in archives/*.tar.gz; do tar -xzf "$a"; done
    (cd ../models && sha256sum -c SHA256SUMS)
    for a in ../models/*.tar.gz; do tar -C .. -xzf "$a"; done
    ;;
  *)
    echo "usage: $0 pack|unpack" >&2
    exit 1
    ;;
esac
