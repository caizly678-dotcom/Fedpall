#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for SEED in 0 1 2; do
  bash scripts/run_fedpall_pacs_paper.sh "$SEED"
done
python scripts/summarize_fedpall_pacs.py --root outputs/fedpall_baseline/pacs
