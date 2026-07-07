#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="outputs/fedpall_baseline/pacs/seed_0_smoke"
mkdir -p "$OUT"
python scripts/run_fedpall_baseline.py \
  --config configs/fedpall_pacs_paper.yaml \
  --seed 0 \
  --rounds 2 \
  --local-epochs 1 \
  --max-batches-per-epoch 2 \
  --max-collect-batches 2 \
  --max-train-samples-per-client 96 \
  --max-test-samples-per-client 64 \
  --output-dir "$OUT" 2>&1 | tee "$OUT/stdout.log"
