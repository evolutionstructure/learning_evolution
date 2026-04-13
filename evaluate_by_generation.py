# Evaluate by generation

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import torch

from fitness_metrics import regression_metrics


def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions_jsonl", required=True)
    p.add_argument("--truth_jsonl", required=True)
    args = p.parse_args()

    preds = load_jsonl(args.predictions_jsonl)
    truth = load_jsonl(args.truth_jsonl)

    pred_map = {row["id"]: row for row in preds}
    truth_map = {row["id"]: row for row in truth}

    by_gen_pred = defaultdict(list)
    by_gen_true = defaultdict(list)

    shared_ids = sorted(set(pred_map) & set(truth_map))
    if not shared_ids:
        raise ValueError("No overlapping IDs between predictions and truth.")

    for sid in shared_ids:
        p_row = pred_map[sid]
        t_row = truth_map[sid]

        gen = int(t_row.get("generation", p_row.get("generation", -1)))
        by_gen_pred[gen].append(float(p_row["predicted_fitness"]))
        by_gen_true[gen].append(float(t_row["fitness"]))

    print("===== METRICS BY GENERATION =====")
    for gen in sorted(by_gen_pred):
        pred = torch.tensor(by_gen_pred[gen], dtype=torch.float32)
        true = torch.tensor(by_gen_true[gen], dtype=torch.float32)
        m = regression_metrics(pred, true)
        print(
            f"gen={gen} "
            f"n={len(pred)} "
            f"pearson={m['pearson']:.4f} "
            f"spearman={m['spearman']:.4f} "
            f"rmse={m['rmse']:.4f} "
            f"mae={m['mae']:.4f} "
            f"r2={m['r2']:.4f}"
        )

    all_pred = torch.tensor(
        [x for gen in sorted(by_gen_pred) for x in by_gen_pred[gen]],
        dtype=torch.float32,
    )
    all_true = torch.tensor(
        [x for gen in sorted(by_gen_true) for x in by_gen_true[gen]],
        dtype=torch.float32,
    )
    m = regression_metrics(all_pred, all_true)

    print("\n===== OVERALL =====")
    print(
        f"n={len(all_pred)} "
        f"pearson={m['pearson']:.4f} "
        f"spearman={m['spearman']:.4f} "
        f"rmse={m['rmse']:.4f} "
        f"mae={m['mae']:.4f} "
        f"r2={m['r2']:.4f}" 
    )


if __name__ == "__main__":
    main()