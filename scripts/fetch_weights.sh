#!/usr/bin/env bash
# Download the pretrained weights the repository uses but does not commit, and verify them by sha256.
#   ResNet-18, torchvision IMAGENET1K_V1 (learning/novel/judges.py: the frozen backbone of the hand judge)
# Usage: bash scripts/fetch_weights.sh [dest_dir]   (default: learning/novel/models, where judges.py looks)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$HERE/learning/novel/models}
mkdir -p "$DEST"

fetch() {  # fetch <url> <file> <sha256>
  local url=$1 out=$DEST/$2 sha=$3
  if [ -f "$out" ] && echo "$sha  $out" | sha256sum -c --status; then
    echo "ok   $out"
    return 0
  fi
  curl -fL --retry 5 --retry-delay 3 --retry-all-errors --connect-timeout 20 --max-time 600 -o "$out.part" "$url"
  if ! echo "$sha  $out.part" | sha256sum -c --status; then
    echo "sha256 mismatch for $url" >&2
    rm -f "$out.part"
    return 1
  fi
  mv "$out.part" "$out"
  echo "got  $out"
}

fetch https://download.pytorch.org/models/resnet18-f37072fd.pth resnet18-f37072fd.pth \
  f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
