# Compute metrics by  generation

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from fitness_metrics import regression_metrics


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} at line {line_num}") from e
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object in {path} at line {line_num}, got {type(obj).__name__}"
                )
            rows.append(obj)
    return rows


def save_json(path: str | Path, obj: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def as_float_or_none(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, str) and not x.strip():
        return None
    try:
        y = float(x)
    except Exception:
        return None
    if not math.isfinite(y):
        return None
    return float(y)


def as_int_or_none(x: Any) -> int | None:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions_jsonl", required=True)
    p.add_argument("--output_json", required=True)
    p.add_argument("--generation_key", default="generation")
    p.add_argument("--prediction_key", default="predicted_fitness")
    p.add_argument("--target_key", default="actual_fitness")
    args = p.parse_args()

    rows = load_jsonl(args.predictions_jsonl)

    by_gen_pred: dict[int, list[float]] = {}
    by_gen_true: dict[int, list[float]] = {}

    all_pred: list[float] = []
    all_true: list[float] = []

    for row in rows:
        gen = as_int_or_none(row.get(args.generation_key))
        pred = as_float_or_none(row.get(args.prediction_key))
        true = as_float_or_none(row.get(args.target_key))

        if gen is None or pred is None or true is None:
            continue

        by_gen_pred.setdefault(gen, []).append(pred)
        by_gen_true.setdefault(gen, []).append(true)

        all_pred.append(pred)
        all_true.append(true)

    if not all_true:
        raise ValueError("No valid rows with generation, predicted_fitness, and actual_fitness were found.")

    out: dict[str, Any] = {
        "overall": regression_metrics(all_pred, all_true),
        "metrics_by_generation": {},
    }

    for gen in sorted(by_gen_pred):
        out["metrics_by_generation"][str(gen)] = regression_metrics(
            by_gen_pred[gen],
            by_gen_true[gen],
        )

    save_json(args.output_json, out)
    print(f"[DONE] wrote metrics to {args.output_json}")


if __name__ == "__main__":
    main()
