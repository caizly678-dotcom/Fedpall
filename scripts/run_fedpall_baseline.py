#!/usr/bin/env python
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXPS = os.path.join(ROOT, "exps")
if EXPS not in sys.path:
    sys.path.insert(0, EXPS)

from fedpall_core import load_config, run_fedpall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--max-batches-per-epoch", type=int, default=None)
    parser.add_argument("--max-collect-batches", type=int, default=None)
    parser.add_argument("--max-train-samples-per-client", type=int, default=None)
    parser.add_argument("--max-test-samples-per-client", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    overrides = {
        "seed": args.seed,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "max_batches_per_epoch": args.max_batches_per_epoch,
        "max_collect_batches": args.max_collect_batches,
        "max_train_samples_per_client": args.max_train_samples_per_client,
        "max_test_samples_per_client": args.max_test_samples_per_client,
        "output_dir": args.output_dir,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    run_fedpall(cfg)


if __name__ == "__main__":
    main()

