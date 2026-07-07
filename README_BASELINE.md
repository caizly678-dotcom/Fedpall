# FedPall PACS Baseline

This branch implements only the ICCV 2025 FedPall baseline flow for PACS. It does not include SVD, dual branches, private adapters, secure aggregation, differential privacy, probabilistic fusion, conditional Amplifier, or later modules.

## Environment

Use the existing environment. Do not upgrade or downgrade packages unless a dependency conflict is proven.

Checked environment:

- Python 3.13.12
- PyTorch 2.12.0+cu130
- Torchvision 0.27.0+cu130
- CUDA available on NVIDIA GeForce RTX 3090

## Data

Expected PACS path:

`/workspace/FedPHA/DATA/PACS/raw_images`

Expected domains:

`art_painting`, `cartoon`, `photo`, `sketch`

Expected classes:

`dog`, `elephant`, `giraffe`, `guitar`, `horse`, `house`, `person`

The runner creates fixed 8:2 per-class splits with `split_seed: 0` and saves `data_manifest.json` and `split_manifest.json` under the seed output directory. Seeds 0, 1, and 2 share the same split and only change training randomness.

## Commands

Run unit tests:

```bash
pytest -q tests/test_fedpall_pipeline.py
```

Run smoke test:

```bash
bash scripts/run_fedpall_pacs_smoke.sh
```

Run full single-seed PACS baseline:

```bash
bash scripts/run_fedpall_pacs_paper.sh 0
```

Run three seeds and summarize:

```bash
bash scripts/run_fedpall_pacs_3seeds.sh
```

Summarize existing runs:

```bash
python scripts/summarize_fedpall_pacs.py --root outputs/fedpall_baseline/pacs
```

## Output Layout

```text
outputs/fedpall_baseline/pacs/seed_{seed}/
  resolved_config.yaml
  git_commit.txt
  environment.txt
  data_manifest.json
  split_manifest.json
  round_metrics.csv
  server_metrics.csv
  best_metrics.json
  final_metrics.json
  checkpoints/
  stdout.log
```

## Expected Logs

Each round should include:

- `local_train_begin`
- `prototypes classes=[...]`
- `server_update classifier_loss=... amplifier_loss=...`
- `classifier_replacement_retrain done`
- `average_acc=...`

The smoke test must pass through all four stages for two rounds.

## Common Errors

- `PACS raw_images directory not found`: check `/workspace/FedPHA/DATA/PACS/raw_images`.
- Missing class directory: verify all seven PACS classes exist under every domain.
- CUDA out of memory: reduce batch size for debugging only; do not report reduced-batch results as the paper baseline.
- Non-finite loss: inspect `stdout.log`, `round_metrics.csv`, and `server_metrics.csv`; do not continue to full runs until smoke and tests pass.

