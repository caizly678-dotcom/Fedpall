#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${1:-0}"
OUT="outputs/fedpall_baseline/pacs/seed_${SEED}"
mkdir -p "$OUT"
python scripts/run_fedpall_baseline.py \
  --config configs/fedpall_pacs_paper.yaml \
  --seed "$SEED" \
  --output-dir "$OUT" 2>&1 | tee "$OUT/stdout.log"
