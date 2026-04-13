# prepare_f1_ligase_generation_data 

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported file type: {suffix}. Use .csv or .xlsx")


def save_table(df: pd.DataFrame, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    suffix = out.suffix.lower()
    if suffix == ".csv":
        df.to_csv(out, index=False)
        return

    if suffix in {".xlsx", ".xls"}:
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="data")
        return

    raise ValueError(f"Unsupported output type: {suffix}. Use .csv or .xlsx")


def normalize_sequence(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip().upper()
    if s.lower() == "nan":
        return ""
    return "".join(s.split())


def as_float_or_none(x: Any) -> float | None:
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    if isinstance(x, str) and not x.strip():
        return None
    try:
        y = float(x)
    except Exception:
        return None
    if y != y:
        return None
    return y


def required_column(df: pd.DataFrame, name: str, source: str) -> None:
    if name not in df.columns:
        raise KeyError(f"{source} is missing required column '{name}'")


def load_generation_file(
    path: str,
    generation_number: int,
    *,
    sequence_col: str,
    fitness_col: str,
    min_length: int,
    id_prefix: str,
) -> pd.DataFrame:
    df = load_table(path)
    required_column(df, sequence_col, path)
    required_column(df, fitness_col, path)

    rows = []
    for i, row in df.iterrows():
        seq = normalize_sequence(row.get(sequence_col))
        if not seq or len(seq) < min_length:
            continue

        fitness = as_float_or_none(row.get(fitness_col))

        rows.append(
            {
                "id": str(row.get("id", f"{id_prefix}_g{generation_number}_{i}")),
                "Sequences": seq,
                "Mean_RA": fitness,
                "Generation": generation_number,
            }
        )

    if not rows:
        raise ValueError(f"No valid rows loaded from {path}")

    out = pd.DataFrame(rows)
    out = out.drop_duplicates(subset=["Sequences"]).reset_index(drop=True)
    return out


def dataframe_to_jsonl(
    df: pd.DataFrame,
    path: str,
    *,
    sequence_col: str = "Sequences",
    fitness_col: str = "Mean_RA",
    generation_col: str = "Generation",
    id_col: str = "id",
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            seq = normalize_sequence(row.get(sequence_col))
            fit = as_float_or_none(row.get(fitness_col))
            gen = int(row.get(generation_col, -1))
            rid = str(row.get(id_col, ""))

            if not seq or fit is None:
                continue

            obj = {
                "id": rid,
                "sequence": seq,
                "fitness": fit,
                "generation": gen,
            }
            f.write(json.dumps(obj) + "\n")


def split_train_val_calibration(
    df: pd.DataFrame,
    *,
    val_frac: float,
    calibration_frac: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be between 0 and 1")
    if not 0.0 < calibration_frac < 1.0:
        raise ValueError("calibration_frac must be between 0 and 1")
    if val_frac + calibration_frac >= 1.0:
        raise ValueError("val_frac + calibration_frac must be < 1")

    idx = list(df.index)
    rng = random.Random(seed)
    rng.shuffle(idx)

    n = len(idx)
    n_val = max(1, int(round(n * val_frac)))
    n_cal = max(1, int(round(n * calibration_frac)))

    val_idx = set(idx[:n_val])
    cal_idx = set(idx[n_val:n_val + n_cal])

    train_idx = [i for i in idx if i not in val_idx and i not in cal_idx]

    train_df = df.loc[train_idx].copy().reset_index(drop=True)
    val_df = df.loc[list(val_idx)].copy().reset_index(drop=True)
    cal_df = df.loc[list(cal_idx)].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or cal_df.empty:
        raise RuntimeError("One of train/val/calibration splits is empty.")

    return train_df, val_df, cal_df


def make_blinded_eval_files(eval_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    answer_key_df = eval_df.copy()
    blinded_input_df = eval_df.copy()
    blinded_input_df["Mean_RA"] = None
    return blinded_input_df, answer_key_df


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--gen1", required=True)
    p.add_argument("--gen2", required=True)
    p.add_argument("--gen3", required=True)
    p.add_argument("--gen4", required=True)
    p.add_argument("--gen5", required=True)
    p.add_argument("--gen6", required=True)

    p.add_argument("--workspace", required=True)

    p.add_argument("--sequence_col", default="Sequences")
    p.add_argument("--fitness_col", default="Mean_RA")
    p.add_argument("--min_length", type=int, default=1)

    p.add_argument("--val_frac", type=float, default=0.10)
    p.add_argument("--calibration_frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def main():
    args = parse_args()
    workspace = Path(args.workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    gen1_df = load_generation_file(
        args.gen1, 1,
        sequence_col=args.sequence_col,
        fitness_col=args.fitness_col,
        min_length=args.min_length,
        id_prefix="train",
    )
    gen2_df = load_generation_file(
        args.gen2, 2,
        sequence_col=args.sequence_col,
        fitness_col=args.fitness_col,
        min_length=args.min_length,
        id_prefix="train",
    )

    train_pool_df = pd.concat([gen1_df, gen2_df], ignore_index=True)
    train_pool_df = train_pool_df.drop_duplicates(subset=["Sequences"]).reset_index(drop=True)

    train_df, val_df, calibration_df = split_train_val_calibration(
        train_pool_df,
        val_frac=args.val_frac,
        calibration_frac=args.calibration_frac,
        seed=args.seed,
    )

    gen3_df = load_generation_file(
        args.gen3, 3,
        sequence_col=args.sequence_col,
        fitness_col=args.fitness_col,
        min_length=args.min_length,
        id_prefix="eval",
    )
    gen4_df = load_generation_file(
        args.gen4, 4,
        sequence_col=args.sequence_col,
        fitness_col=args.fitness_col,
        min_length=args.min_length,
        id_prefix="eval",
    )
    gen5_df = load_generation_file(
        args.gen5, 5,
        sequence_col=args.sequence_col,
        fitness_col=args.fitness_col,
        min_length=args.min_length,
        id_prefix="eval",
    )
    gen6_df = load_generation_file(
        args.gen6, 6,
        sequence_col=args.sequence_col,
        fitness_col=args.fitness_col,
        min_length=args.min_length,
        id_prefix="eval",
    )

    eval_df = pd.concat([gen3_df, gen4_df, gen5_df, gen6_df], ignore_index=True)
    eval_df = eval_df.drop_duplicates(subset=["Sequences"]).reset_index(drop=True)

    blinded_input_df, answer_key_df = make_blinded_eval_files(eval_df)

    save_table(train_pool_df, str(workspace / "train_pool_trimmed.xlsx"))
    save_table(train_df, str(workspace / "train_trimmed.xlsx"))
    save_table(val_df, str(workspace / "val_trimmed.xlsx"))
    save_table(calibration_df, str(workspace / "calibration_trimmed.xlsx"))

    dataframe_to_jsonl(train_df, str(workspace / "train_split.jsonl"))
    dataframe_to_jsonl(val_df, str(workspace / "val_split.jsonl"))
    dataframe_to_jsonl(calibration_df, str(workspace / "calibration_split.jsonl"))

    save_table(eval_df, str(workspace / "eval_trimmed_with_truth.xlsx"))
    save_table(blinded_input_df, str(workspace / "eval_blinded_input.xlsx"))
    save_table(answer_key_df, str(workspace / "eval_answer_key.xlsx"))

    summary = {
        "train_pool_rows": int(len(train_pool_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "calibration_rows": int(len(calibration_df)),
        "eval_rows": int(len(eval_df)),
        "outputs": {
            "train_jsonl": str(workspace / "train_split.jsonl"),
            "val_jsonl": str(workspace / "val_split.jsonl"),
            "calibration_jsonl": str(workspace / "calibration_split.jsonl"),
            "eval_blinded_input": str(workspace / "eval_blinded_input.xlsx"),
            "eval_answer_key": str(workspace / "eval_answer_key.xlsx"),
            "eval_trimmed_with_truth": str(workspace / "eval_trimmed_with_truth.xlsx"),
        },
    }

    with (workspace / "prepare_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== DATA PREPARATION COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()