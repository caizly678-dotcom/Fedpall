#!/usr/bin/env python
import argparse
import csv
import json
import os
from statistics import mean, pstdev


DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
REFERENCE = {
    "art_painting": 35.6,
    "cartoon": 59.7,
    "photo": 64.7,
    "sketch": 82.2,
    "average": 60.6,
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(row, key):
    return float(row[key])


def summarize(root):
    seed_rows = []
    for name in sorted(os.listdir(root)):
        if not name.startswith("seed_") or name.endswith("_smoke"):
            continue
        seed_dir = os.path.join(root, name)
        metrics_path = os.path.join(seed_dir, "round_metrics.csv")
        if not os.path.exists(metrics_path):
            continue
        rows = read_csv(metrics_path)
        if not rows:
            continue
        best = max(rows, key=lambda row: as_float(row, "average_acc"))
        final = rows[-1]
        seed = name.split("_", 1)[1]
        out = {"seed": seed, "best_round": int(float(best["round"]))}
        for domain in DOMAINS:
            out[f"{domain}_best"] = as_float(best, f"{domain}_acc")
            out[f"{domain}_final"] = as_float(final, f"{domain}_acc")
        out["average_best"] = as_float(best, "average_acc")
        out["average_final"] = as_float(final, "average_acc")
        seed_rows.append(out)

    aggregate = {}
    for key in [f"{domain}_best" for domain in DOMAINS] + [f"{domain}_final" for domain in DOMAINS] + [
        "average_best",
        "average_final",
    ]:
        values = [row[key] for row in seed_rows]
        aggregate[key] = {"mean": mean(values) if values else None, "std": pstdev(values) if len(values) > 1 else 0.0}

    comparison = {}
    for domain in DOMAINS:
        value = aggregate.get(f"{domain}_best", {}).get("mean")
        comparison[domain] = None if value is None else value - REFERENCE[domain]
    value = aggregate.get("average_best", {}).get("mean")
    comparison["average"] = None if value is None else value - REFERENCE["average"]

    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "summary_by_seed.csv"), "w", newline="", encoding="utf-8") as f:
        if seed_rows:
            writer = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(seed_rows)
    summary = {"seeds": seed_rows, "aggregate": aggregate, "paper_reference_gap_best_mean": comparison}
    with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    write_markdown(root, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


def fmt(value):
    if value is None:
        return "NA"
    return f"{value:.2f}"


def write_markdown(root, summary):
    lines = ["# FedPall PACS Summary", "", "## By Seed", ""]
    lines.append("| seed | best round | art best | cartoon best | photo best | sketch best | avg best | avg final |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary["seeds"]:
        lines.append(
            f"| {row['seed']} | {row['best_round']} | {row['art_painting_best']:.2f} | "
            f"{row['cartoon_best']:.2f} | {row['photo_best']:.2f} | {row['sketch_best']:.2f} | "
            f"{row['average_best']:.2f} | {row['average_final']:.2f} |"
        )
    lines.extend(["", "## Mean +/- Std", ""])
    lines.append("| metric | mean | std |")
    lines.append("|---|---:|---:|")
    for key, value in summary["aggregate"].items():
        lines.append(f"| {key} | {fmt(value['mean'])} | {fmt(value['std'])} |")
    lines.extend(["", "## Gap To ICCV 2025 Table 1 Reference", ""])
    lines.append("| domain | reference | best mean gap |")
    lines.append("|---|---:|---:|")
    for key, ref in REFERENCE.items():
        lines.append(f"| {key} | {ref:.2f} | {fmt(summary['paper_reference_gap_best_mean'][key])} |")
    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/fedpall_baseline/pacs")
    summarize(parser.parse_args().root)

