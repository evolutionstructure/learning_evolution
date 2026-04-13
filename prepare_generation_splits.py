# prepare_generation_splits.py


from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


# IO

def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_json(path: str | Path, obj: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)



# Helpers

def parse_generation_list(spec: str | None) -> set[int]:
    """
    Examples:
      "1,2"
      "1,2,5"
      "1-3"
      "1-3,7,9-10"
    """
    if spec is None:
        return set()

    spec = spec.strip()
    if not spec:
        return set()

    out: set[int] = set()

    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue

        if "-" in part:
            a, b = part.split("-", 1)
            start = int(a.strip())
            end = int(b.strip())
            if end < start:
                raise ValueError(f"Invalid generation range: {part!r}")
            out.update(range(start, end + 1))
        else:
            out.add(int(part))

    return out


def as_int_generation(row: dict[str, Any], default: int = 0) -> int:
    try:
        return int(row.get("generation", default))
    except Exception:
        return int(default)


def normalize_sequence(seq: str | None) -> str:
    if seq is None:
        return ""
    return "".join(str(seq).split()).upper()


def sequence_key(row: dict[str, Any]) -> str:
    if "sequence" in row and row.get("sequence") is not None:
        return normalize_sequence(str(row["sequence"]))
    if "mut_sequence" in row and "wt_sequence" in row:
        return (
            normalize_sequence(str(row.get("wt_sequence", "")))
            + ">>"
            + normalize_sequence(str(row.get("mut_sequence", "")))
        )
    return ""


def family_key(row: dict[str, Any]) -> str:
    fam = row.get("family", "unknown")
    fam = str(fam).strip()
    return fam if fam else "unknown"


def infer_row_id(row: dict[str, Any], idx: int) -> str:
    rid = row.get("id")
    if rid is not None and str(rid).strip():
        return str(rid)
    seq = sequence_key(row)
    if seq:
        return f"seq_{idx}_{seq[:24]}"
    return f"row_{idx}"


def has_known_fitness(row: dict[str, Any]) -> bool:
    val = row.get("fitness", None)
    if val is None:
        return False
    if isinstance(val, str) and not val.strip():
        return False
    try:
        x = float(val)
    except Exception:
        return False
    return x == x  # filters NaN


def deduplicate_rows(
    rows: list[dict[str, Any]],
    *,
    dedup_key: str,
    prefer_known_fitness: bool,
) -> list[dict[str, Any]]:
    """
    dedup_key:
      - sequence
      - id
      - sequence_or_id
    """
    if dedup_key not in {"sequence", "id", "sequence_or_id"}:
        raise ValueError(f"Unsupported dedup_key: {dedup_key}")

    buckets: dict[str, dict[str, Any]] = {}

    for i, row in enumerate(rows):
        if dedup_key == "sequence":
            key = sequence_key(row)
        elif dedup_key == "id":
            key = str(row.get("id", "")).strip()
        else:
            sid = str(row.get("id", "")).strip()
            key = sid if sid else sequence_key(row)

        if not key:
            continue

        prev = buckets.get(key)
        if prev is None:
            buckets[key] = row
            continue

        if not prefer_known_fitness:
            continue

        prev_has = has_known_fitness(prev)
        curr_has = has_known_fitness(row)

        # Prefer rows with known fitness.
        if curr_has and not prev_has:
            buckets[key] = row

    return list(buckets.values())


def filter_rows(
    rows: list[dict[str, Any]],
    *,
    min_sequence_length: int,
    require_sequence: bool,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    for row in rows:
        seq = sequence_key(row)
        if require_sequence and not seq:
            continue
        if seq and len(seq) < min_sequence_length:
            continue

        clean = dict(row)
        if "sequence" in clean:
            clean["sequence"] = normalize_sequence(str(clean["sequence"]))
        if "wt_sequence" in clean:
            clean["wt_sequence"] = normalize_sequence(str(clean["wt_sequence"]))
        if "mut_sequence" in clean:
            clean["mut_sequence"] = normalize_sequence(str(clean["mut_sequence"]))

        if "generation" in clean:
            clean["generation"] = as_int_generation(clean)

        out.append(clean)

    return out


def split_train_vs_future_by_generations(
    rows: list[dict[str, Any]],
    *,
    train_generations: set[int],
    future_min_generation: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if train_generations:
        train_rows = [r for r in rows if as_int_generation(r) in train_generations]
        future_rows = [r for r in rows if as_int_generation(r) not in train_generations]
        return train_rows, future_rows

    if future_min_generation is None:
        raise ValueError(
            "Either explicit train_generations or future_min_generation must be provided."
        )

    train_rows = [r for r in rows if as_int_generation(r) < future_min_generation]
    future_rows = [r for r in rows if as_int_generation(r) >= future_min_generation]
    return train_rows, future_rows


def split_by_fractional_generations(
    rows: list[dict[str, Any]],
    *,
    train_frac: float,
    val_frac: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Fallback mode:
    - train = earlier generations
    - calibration = next generations
    - future = later generations
    """
    gen_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        gen_map[as_int_generation(r)].append(r)

    gens = sorted(gen_map.keys())
    if not gens:
        return [], [], []

    n = len(gens)
    train_cut = max(1, int(n * train_frac))
    cal_cut = max(train_cut, int(n * (train_frac + val_frac)))

    train_g = set(gens[:train_cut])
    cal_g = set(gens[train_cut:cal_cut])
    future_g = set(gens[cal_cut:])

    train, cal, future = [], [], []

    for g in gens:
        if g in train_g:
            train.extend(gen_map[g])
        elif g in cal_g:
            cal.extend(gen_map[g])
        else:
            future.extend(gen_map[g])

    return train, cal, future


def split_calibration_from_train_rows(
    rows: list[dict[str, Any]],
    *,
    calibration_frac: float,
    rng: random.Random,
    family_disjoint: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if calibration_frac <= 0.0 or not rows:
        return rows, []

    if family_disjoint:
        fam_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            fam_map[family_key(r)].append(r)

        families = list(fam_map.keys())
        rng.shuffle(families)

        target = max(1, int(round(len(rows) * calibration_frac)))
        cal_families: set[str] = set()
        cal_count = 0

        for fam in families:
            if cal_count >= target:
                break
            cal_families.add(fam)
            cal_count += len(fam_map[fam])

        train_rows = [r for r in rows if family_key(r) not in cal_families]
        cal_rows = [r for r in rows if family_key(r) in cal_families]

        # Safety fallback if family split collapses train or cal.
        if not train_rows or not cal_rows:
            family_disjoint = False
        else:
            return train_rows, cal_rows

    # Row-level random split fallback
    idx = list(range(len(rows)))
    rng.shuffle(idx)

    n_cal = max(1, int(round(len(rows) * calibration_frac)))
    cal_idx = set(idx[:n_cal])

    train_rows = [r for i, r in enumerate(rows) if i not in cal_idx]
    cal_rows = [r for i, r in enumerate(rows) if i in cal_idx]

    return train_rows, cal_rows


def balance_split(
    rows: list[dict[str, Any]],
    *,
    max_per_family: int | None,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if max_per_family is None or max_per_family <= 0:
        return list(rows)

    fam_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        fam_map[family_key(r)].append(r)

    out: list[dict[str, Any]] = []
    for fam in sorted(fam_map.keys()):
        items = list(fam_map[fam])
        if len(items) > max_per_family:
            items = rng.sample(items, max_per_family)
        out.extend(items)

    return out


def assign_ids_if_missing(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        rr = dict(row)
        if "id" not in rr or rr["id"] is None or not str(rr["id"]).strip():
            rr["id"] = infer_row_id(rr, i)
        out.append(rr)
    return out


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    generations = sorted({as_int_generation(r) for r in rows}) if rows else []
    families = sorted({family_key(r) for r in rows}) if rows else []
    n_with_fitness = sum(1 for r in rows if has_known_fitness(r))

    family_counts: dict[str, int] = defaultdict(int)
    gen_counts: dict[int, int] = defaultdict(int)

    for r in rows:
        family_counts[family_key(r)] += 1
        gen_counts[as_int_generation(r)] += 1

    return {
        "n_rows": len(rows),
        "n_with_fitness": n_with_fitness,
        "n_families": len(families),
        "generations": generations,
        "generation_counts": {str(k): int(v) for k, v in sorted(gen_counts.items())},
        "family_counts": {str(k): int(v) for k, v in sorted(family_counts.items())},
    }


# Main


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare generation-aware downstream splits. "
            "Recommended mode for your workflow: train on gen 1-2, "
            "calibration from held-out subset of gen 1-2, predict on gen 3+."
        )
    )

    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)

    # Preferred explicit mode:
    parser.add_argument(
        "--train_generations",
        default="1,2",
        help='Explicit training generations, e.g. "1,2" or "1-2".',
    )
    parser.add_argument(
        "--future_min_generation",
        type=int,
        default=3,
        help="If train_generations is empty, generations >= this go to future split.",
    )

    # Fallback fractional mode:
    parser.add_argument(
        "--use_fractional_generation_split",
        action="store_true",
        help="Use generation-order fractions instead of explicit generation train/future split.",
    )
    parser.add_argument("--train_frac", type=float, default=0.7)
    parser.add_argument("--val_frac", type=float, default=0.15)

    # Calibration split inside train rows:
    parser.add_argument(
        "--calibration_frac",
        type=float,
        default=0.15,
        help="Held-out calibration/validation fraction carved from training generations.",
    )
    parser.add_argument(
        "--family_disjoint_calibration",
        action="store_true",
        help="Try to keep calibration families disjoint from train families.",
    )

    # Filtering / dedup / balance:
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_sequence_length", type=int, default=4)
    parser.add_argument(
        "--dedup_key",
        default="sequence",
        choices=["sequence", "id", "sequence_or_id"],
    )
    parser.add_argument(
        "--prefer_known_fitness",
        action="store_true",
        help="When deduplicating, keep rows with known fitness if possible.",
    )
    parser.add_argument(
        "--drop_missing_fitness_from_train",
        action="store_true",
        help="Remove rows without fitness from train and calibration splits.",
    )
    parser.add_argument(
        "--drop_known_fitness_from_future",
        action="store_true",
        help="Keep future split purely blinded by removing rows that already have fitness.",
    )
    parser.add_argument(
        "--max_per_family_train",
        type=int,
        default=5000,
        help="Optional cap per family for train split. Set <=0 to disable.",
    )
    parser.add_argument(
        "--max_per_family_calibration",
        type=int,
        default=5000,
        help="Optional cap per family for calibration split. Set <=0 to disable.",
    )
    parser.add_argument(
        "--max_per_family_future",
        type=int,
        default=0,
        help="Optional cap per family for future split. Set <=0 to disable.",
    )

    args = parser.parse_args()
    rng = random.Random(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    rows = load_jsonl(args.input_jsonl)
    print(f"Loaded rows: {len(rows)}")

    rows = filter_rows(
        rows,
        min_sequence_length=args.min_sequence_length,
        require_sequence=True,
    )
    print(f"After filtering: {len(rows)}")

    rows = assign_ids_if_missing(rows)

    rows = deduplicate_rows(
        rows,
        dedup_key=args.dedup_key,
        prefer_known_fitness=args.prefer_known_fitness,
    )
    print(f"After deduplication: {len(rows)}")

    train_generations = parse_generation_list(args.train_generations)

    if args.use_fractional_generation_split:
        train_rows, calibration_rows, future_rows = split_by_fractional_generations(
            rows,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        )
    else:
        train_pool, future_rows = split_train_vs_future_by_generations(
            rows,
            train_generations=train_generations,
            future_min_generation=args.future_min_generation,
        )

        train_rows, calibration_rows = split_calibration_from_train_rows(
            train_pool,
            calibration_frac=args.calibration_frac,
            rng=rng,
            family_disjoint=args.family_disjoint_calibration,
        )

    if args.drop_missing_fitness_from_train:
        train_before = len(train_rows)
        cal_before = len(calibration_rows)

        train_rows = [r for r in train_rows if has_known_fitness(r)]
        calibration_rows = [r for r in calibration_rows if has_known_fitness(r)]

        print(
            f"Dropped missing-fitness rows from train/calibration: "
            f"train {train_before}->{len(train_rows)} "
            f"calibration {cal_before}->{len(calibration_rows)}"
        )

    if args.drop_known_fitness_from_future:
        future_before = len(future_rows)
        future_rows = [r for r in future_rows if not has_known_fitness(r)]
        print(f"Dropped known-fitness rows from future: {future_before}->{len(future_rows)}")

    train_rows = balance_split(
        train_rows,
        max_per_family=(args.max_per_family_train if args.max_per_family_train > 0 else None),
        rng=rng,
    )
    calibration_rows = balance_split(
        calibration_rows,
        max_per_family=(
            args.max_per_family_calibration if args.max_per_family_calibration > 0 else None
        ),
        rng=rng,
    )
    future_rows = balance_split(
        future_rows,
        max_per_family=(args.max_per_family_future if args.max_per_family_future > 0 else None),
        rng=rng,
    )

    rng.shuffle(train_rows)
    rng.shuffle(calibration_rows)
    rng.shuffle(future_rows)

    # Output files
    save_jsonl(train_rows, out_dir / "train.jsonl")
    save_jsonl(calibration_rows, out_dir / "calibration.jsonl")
    save_jsonl(future_rows, out_dir / "future.jsonl")

    summary = {
        "config": {
            "input_jsonl": args.input_jsonl,
            "train_generations": sorted(train_generations),
            "future_min_generation": args.future_min_generation,
            "use_fractional_generation_split": bool(args.use_fractional_generation_split),
            "train_frac": args.train_frac,
            "val_frac": args.val_frac,
            "calibration_frac": args.calibration_frac,
            "family_disjoint_calibration": bool(args.family_disjoint_calibration),
            "seed": args.seed,
            "min_sequence_length": args.min_sequence_length,
            "dedup_key": args.dedup_key,
            "prefer_known_fitness": bool(args.prefer_known_fitness),
            "drop_missing_fitness_from_train": bool(args.drop_missing_fitness_from_train),
            "drop_known_fitness_from_future": bool(args.drop_known_fitness_from_future),
            "max_per_family_train": args.max_per_family_train,
            "max_per_family_calibration": args.max_per_family_calibration,
            "max_per_family_future": args.max_per_family_future,
        },
        "train": summarize_rows(train_rows),
        "calibration": summarize_rows(calibration_rows),
        "future": summarize_rows(future_rows),
    }
    save_json(out_dir / "split_summary.json", summary)

    print("Done.")
    print(f"Train rows:       {len(train_rows)}")
    print(f"Calibration rows: {len(calibration_rows)}")
    print(f"Future rows:      {len(future_rows)}")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()