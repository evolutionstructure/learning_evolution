# experiment_runner.py


from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Basic helpers


def run_command(cmd: list[str], *, dry_run: bool = False) -> None:
    print("\n[RUN]", " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def require_exists(path: str | Path, *, name: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing {name}: {p}")
    return p


def maybe_skip_if_exists(path: str | Path, *, skip_finished: bool, label: str) -> bool:
    p = Path(path)
    if skip_finished and p.exists():
        print(f"[SKIP] {label}: already exists at {p}", flush=True)
        return True
    return False


def metric_value(metrics: dict[str, Any], key: str) -> Any:
    if key in metrics:
        return metrics[key]
    return None



# Curriculum helpers


def copy_curriculum_with_stage_drop(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    drop_modes: set[str],
) -> Path:
    src = load_json(src_path)

    if isinstance(src, dict) and "stages" in src:
        stages = src["stages"]
        wrapper = dict(src)
    elif isinstance(src, list):
        stages = src
        wrapper = None
    else:
        raise ValueError("Curriculum must be a list or a dict with a 'stages' key.")

    out_stages = []
    for stage in stages:
        mode = str(stage.get("mode", "")).lower()
        if mode in drop_modes:
            continue
        out_stages.append(stage)

    if not out_stages:
        raise ValueError(f"Dropping {sorted(drop_modes)} removed all curriculum stages.")

    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if wrapper is None:
        save_json(dst_path, out_stages)
    else:
        wrapper["stages"] = out_stages
        save_json(dst_path, wrapper)

    return dst_path



# Variant definitions


def build_variants(args: argparse.Namespace) -> list[dict[str, Any]]:
    full_checkpoint = str(Path(args.pretrain_dir) / "final.pt")

    variants: list[dict[str, Any]] = [
        {
            "name": "full_model",
            "type": "downstream_only",
            "checkpoint": full_checkpoint,
            "disable_extra_features": False,
            "skip_pretrained": False,
        },
        {
            "name": "random_init",
            "type": "downstream_only",
            "checkpoint": None,
            "disable_extra_features": False,
            "skip_pretrained": True,
        },
        {
            "name": "no_evolution_features",
            "type": "downstream_only",
            "checkpoint": full_checkpoint,
            "disable_extra_features": True,
            "skip_pretrained": False,
        },
    ]

    if args.include_ablation_motif:
        variants.append(
            {
                "name": "no_motif_pretraining",
                "type": "pretrain_then_downstream",
                "drop_modes": {"motif"},
                "disable_extra_features": False,
                "skip_pretrained": False,
            }
        )

    if args.include_ablation_structure:
        variants.append(
            {
                "name": "no_structure_pretraining",
                "type": "pretrain_then_downstream",
                "drop_modes": {"structure"},
                "disable_extra_features": False,
                "skip_pretrained": False,
            }
        )

    if args.include_ablation_mutation:
        variants.append(
            {
                "name": "no_mutation_pretraining",
                "type": "pretrain_then_downstream",
                "drop_modes": {"mutation"},
                "disable_extra_features": False,
                "skip_pretrained": False,
            }
        )

    return variants


# Split preparation


def prepare_splits(
    args: argparse.Namespace,
    *,
    prepare_script: Path,
    split_dir: Path,
) -> dict[str, Path]:
    split_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl = split_dir / "train.jsonl"
    calibration_jsonl = split_dir / "calibration.jsonl"
    future_jsonl = split_dir / "future.jsonl"
    split_summary_json = split_dir / "split_summary.json"

    if not maybe_skip_if_exists(
        split_summary_json,
        skip_finished=args.skip_finished,
        label="split preparation",
    ):
        cmd = [
            sys.executable,
            str(prepare_script),
            "--input_jsonl",
            str(args.input_jsonl),
            "--output_dir",
            str(split_dir),
            "--train_generations",
            str(args.train_generations),
            "--future_min_generation",
            str(args.future_min_generation),
            "--calibration_frac",
            str(args.calibration_frac),
            "--seed",
            str(args.seed),
            "--min_sequence_length",
            str(args.min_sequence_length),
            "--dedup_key",
            str(args.dedup_key),
        ]
        if args.prefer_known_fitness:
            cmd.append("--prefer_known_fitness")
        if args.drop_missing_fitness_from_train:
            cmd.append("--drop_missing_fitness_from_train")

        run_command(cmd, dry_run=args.dry_run)

    for p, name in [
        (train_jsonl, "train split"),
        (calibration_jsonl, "calibration split"),
        (future_jsonl, "future split"),
    ]:
        require_exists(p, name=name)

    return {
        "train_jsonl": train_jsonl,
        "calibration_jsonl": calibration_jsonl,
        "future_jsonl": future_jsonl,
        "summary_json": split_summary_json,
    }


# Pretraining


def run_pretraining(
    args: argparse.Namespace,
    *,
    train_unified_script: Path,
    curriculum_path: Path,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = output_dir / "final.pt"

    if maybe_skip_if_exists(
        final_ckpt,
        skip_finished=args.skip_finished,
        label=f"pretraining {output_dir.name}",
    ):
        return final_ckpt

    cmd = [
        sys.executable,
        str(train_unified_script),
        "--curriculum",
        str(curriculum_path),
        "--output_dir",
        str(output_dir),
        "--device",
        str(args.device),
        "--seed",
        str(args.seed),
        "--num_workers",
        str(args.num_workers),
        "--warmup_steps",
        str(args.warmup_steps),
        "--grad_clip",
        str(args.grad_clip),
        "--log_every",
        str(args.log_every),
        "--save_every",
        str(args.save_every),
        "--metrics_jsonl",
        str(output_dir / "pretraining_metrics.jsonl"),
    ]
    run_command(cmd, dry_run=args.dry_run)

    if not args.dry_run:
        require_exists(final_ckpt, name=f"pretraining checkpoint for {output_dir.name}")

    return final_ckpt


# Downstream training

def run_train_fitness(
    args: argparse.Namespace,
    *,
    train_fitness_script: Path,
    variant_dir: Path,
    train_jsonl: Path,
    calibration_jsonl: Path,
    checkpoint_path: str | None,
    disable_extra_features: bool,
    skip_pretrained: bool,
) -> Path:
    variant_dir.mkdir(parents=True, exist_ok=True)
    output_ckpt = variant_dir / "fitness_model.pt"

    if maybe_skip_if_exists(
        output_ckpt,
        skip_finished=args.skip_finished,
        label=f"downstream training {variant_dir.name}",
    ):
        return output_ckpt

    cmd = [
        sys.executable,
        str(train_fitness_script),
        "--train_jsonl",
        str(train_jsonl),
        "--val_jsonl",
        str(calibration_jsonl),
        "--calibration_jsonl",
        str(calibration_jsonl),
        "--output",
        str(output_ckpt),
        "--save_last_output",
        str(variant_dir / "fitness_model_last.pt"),
        "--device",
        str(args.device),
        "--seed",
        str(args.seed),
        "--batch_size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--weight_decay",
        str(args.weight_decay),
        "--grad_clip",
        str(args.grad_clip),
        "--num_workers",
        str(args.num_workers),
        "--freeze_encoder_epochs",
        str(args.freeze_encoder_epochs),
        "--max_length",
        str(args.max_length),
        "--token_dim",
        str(args.token_dim),
        "--cnn_hidden_dim",
        str(args.cnn_hidden_dim),
        "--hidden_dim",
        str(args.hidden_dim),
        "--num_heads",
        str(args.num_heads),
        "--num_layers",
        str(args.num_layers),
        "--num_global_tokens",
        str(args.num_global_tokens),
        "--dropout",
        str(args.dropout),
        "--loss_type",
        str(args.loss_type),
        "--ranking_weight",
        str(args.ranking_weight),
        "--ranking_loss_type",
        str(args.ranking_loss_type),
        "--ranking_margin",
        str(args.ranking_margin),
        "--uncertainty_weight",
        str(args.uncertainty_weight),
        "--metrics_jsonl",
        str(variant_dir / "train_metrics.jsonl"),
        "--calibration_json",
        str(variant_dir / "calibration_summary.json"),
        "--extra_feature_hidden_dim",
        str(args.extra_feature_hidden_dim),
        "--constrained_threshold",
        str(args.constrained_threshold),
    ]

    if checkpoint_path is not None and not skip_pretrained:
        cmd.extend(["--checkpoint", str(checkpoint_path)])
    if skip_pretrained:
        cmd.append("--skip_pretrained")

    if args.normalize_targets:
        cmd.append("--normalize_targets")
    if args.disable_clip_targets:
        cmd.append("--disable_clip_targets")
    if args.rank_within_generations_only:
        cmd.append("--rank_within_generations_only")
    if args.disable_gated_fusion:
        cmd.append("--disable_gated_fusion")
    if args.disable_presence_flags:
        cmd.append("--disable_presence_flags")
    if disable_extra_features:
        cmd.append("--disable_extra_features")

    run_command(cmd, dry_run=args.dry_run)

    if not args.dry_run:
        require_exists(output_ckpt, name=f"fitness checkpoint for {variant_dir.name}")

    return output_ckpt


# Evaluation

def convert_jsonl_to_csv(
    future_jsonl: Path,
    csv_path: Path,
) -> None:
    rows = []
    with open(future_jsonl, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {future_jsonl} at line {line_num}") from e
            if not isinstance(obj, dict):
                continue

            rows.append(
                {
                    "id": obj.get("id"),
                    "Sequences": obj.get("sequence"),
                    "Mean_RA": obj.get("fitness"),
                    "Generation": obj.get("generation"),
                    "family": obj.get("family"),
                    "domain": obj.get("domain"),
                    "source": obj.get("source"),
                    "evolution": json.dumps(obj.get("evolution")) if obj.get("evolution") is not None else None,
                }
            )

    import pandas as pd
    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def run_evaluation(
    args: argparse.Namespace,
    *,
    evaluate_jsonl_script: Path,
    evaluate_sheet_script: Path,
    variant_dir: Path,
    future_jsonl: Path,
    fitness_checkpoint: Path,
) -> tuple[Path, Path]:
    variant_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_mode == "jsonl":
        output_preds = variant_dir / "future_predictions.jsonl"
        output_metrics = variant_dir / "future_metrics.json"

        if not maybe_skip_if_exists(
            output_metrics,
            skip_finished=args.skip_finished,
            label=f"evaluation {variant_dir.name}",
        ):
            cmd = [
                sys.executable,
                str(evaluate_jsonl_script),
                "--input_jsonl",
                str(future_jsonl),
                "--checkpoint",
                str(fitness_checkpoint),
                "--output_jsonl",
                str(output_preds),
                "--metrics_json",
                str(output_metrics),
                "--device",
                str(args.device),
                "--batch_size",
                str(max(1, args.eval_batch_size)),
                "--num_workers",
                str(args.num_workers),
                "--max_length",
                str(args.max_length),
                "--interval_level",
                str(args.interval_level),
                "--require_actual_fitness",
            ]
            if args.use_variance_interval:
                cmd.append("--use_variance_interval")
            if args.use_calibrated_interval:
                cmd.append("--use_calibrated_interval")

            run_command(cmd, dry_run=args.dry_run)

        return output_preds, output_metrics

    # spreadsheet mode
    future_csv = variant_dir / "future_eval_input.csv"
    if not future_csv.exists() and not args.dry_run:
        convert_jsonl_to_csv(future_jsonl, future_csv)

    output_table = variant_dir / "future_predictions.xlsx"
    output_metrics = variant_dir / "future_metrics.json"

    if not maybe_skip_if_exists(
        output_metrics,
        skip_finished=args.skip_finished,
        label=f"evaluation {variant_dir.name}",
    ):
        cmd = [
            sys.executable,
            str(evaluate_sheet_script),
            "--input_table",
            str(future_csv),
            "--checkpoint",
            str(fitness_checkpoint),
            "--output_table",
            str(output_table),
            "--metrics_json",
            str(output_metrics),
            "--sequence_col",
            "Sequences",
            "--fitness_col",
            "Mean_RA",
            "--generation_col",
            "Generation",
            "--id_col",
            "id",
            "--evolution_col",
            "evolution",
            "--device",
            str(args.device),
            "--batch_size",
            str(max(1, args.eval_batch_size)),
            "--num_workers",
            str(args.num_workers),
            "--max_length",
            str(args.max_length),
            "--interval_level",
            str(args.interval_level),
            "--require_actual_fitness",
            "--write_generation_sheets",
        ]
        if args.use_variance_interval:
            cmd.append("--use_variance_interval")
        if args.use_calibrated_interval:
            cmd.append("--use_calibrated_interval")

        run_command(cmd, dry_run=args.dry_run)

    return output_table, output_metrics



# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Production-ready runner for fitness baselines and ablations."
    )

    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--curriculum", required=True)

    p.add_argument("--train_unified_script", default="train_unified.py")
    p.add_argument("--prepare_splits_script", default="prepare_generation_splits.py")
    p.add_argument("--train_fitness_script", default="train_fitness.py")
    p.add_argument("--evaluate_jsonl_script", default="evaluate_blinded_fitness.py")
    p.add_argument("--evaluate_spreadsheet_script", default="evaluate_blinded_fitness_spreadsheet.py")

    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)

    # split config
    p.add_argument("--train_generations", default="1,2")
    p.add_argument("--future_min_generation", type=int, default=3)
    p.add_argument("--calibration_frac", type=float, default=0.15)
    p.add_argument("--dedup_key", default="sequence", choices=["sequence", "id", "sequence_or_id"])
    p.add_argument("--min_sequence_length", type=int, default=4)
    p.add_argument("--prefer_known_fitness", action="store_true")
    p.add_argument("--drop_missing_fitness_from_train", action="store_true")

    # pretraining
    p.add_argument("--run_pretraining", action="store_true")
    p.add_argument(
        "--pretrain_dir",
        default=None,
        help="If --run_pretraining is not set, this directory must already contain final.pt",
    )
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=20)

    # downstream
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--freeze_encoder_epochs", type=int, default=0)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--normalize_targets", action="store_true")
    p.add_argument("--disable_clip_targets", action="store_true")
    p.add_argument("--loss_type", default="gaussian_nll", choices=["mse", "gaussian_nll"])
    p.add_argument("--ranking_weight", type=float, default=0.4)
    p.add_argument("--ranking_loss_type", default="logistic", choices=["logistic", "margin"])
    p.add_argument("--ranking_margin", type=float, default=0.1)
    p.add_argument("--rank_within_generations_only", action="store_true")
    p.add_argument("--uncertainty_weight", type=float, default=0.01)

    # model config
    p.add_argument("--token_dim", type=int, default=256)
    p.add_argument("--cnn_hidden_dim", type=int, default=256)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--num_layers", type=int, default=8)
    p.add_argument("--num_global_tokens", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--extra_feature_hidden_dim", type=int, default=256)
    p.add_argument("--disable_gated_fusion", action="store_true")
    p.add_argument("--constrained_threshold", type=float, default=0.80)
    p.add_argument("--disable_presence_flags", action="store_true")

    # evaluation
    p.add_argument("--eval_mode", default="jsonl", choices=["jsonl", "spreadsheet"])
    p.add_argument("--use_variance_interval", action="store_true")
    p.add_argument("--use_calibrated_interval", action="store_true")
    p.add_argument("--interval_level", type=float, default=0.95)

    # ablations
    p.add_argument("--include_ablation_motif", action="store_true")
    p.add_argument("--include_ablation_structure", action="store_true")
    p.add_argument("--include_ablation_mutation", action="store_true")

    # execution
    p.add_argument("--skip_finished", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--clean_ablation_dirs", action="store_true")

    return p.parse_args()


# Main

def main() -> None:
    args = parse_args()

    workspace = Path(args.workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    if args.pretrain_dir is None:
        args.pretrain_dir = str(workspace / "pretraining_full")

    scripts = {
        "train_unified": require_exists(args.train_unified_script, name="train_unified script"),
        "prepare_splits": require_exists(args.prepare_splits_script, name="prepare_generation_splits script"),
        "train_fitness": require_exists(args.train_fitness_script, name="train_fitness script"),
        "evaluate_jsonl": require_exists(args.evaluate_jsonl_script, name="evaluate_blinded_fitness script"),
        "evaluate_spreadsheet": require_exists(args.evaluate_spreadsheet_script, name="evaluate_blinded_fitness_spreadsheet script"),
    }

    split_paths = prepare_splits(
        args,
        prepare_script=scripts["prepare_splits"],
        split_dir=workspace / "splits",
    )


    # Full pretraining checkpoint
    
    pretrain_dir = Path(args.pretrain_dir)
    full_ckpt = pretrain_dir / "final.pt"

    if args.run_pretraining:
        run_pretraining(
            args,
            train_unified_script=scripts["train_unified"],
            curriculum_path=Path(args.curriculum),
            output_dir=pretrain_dir,
        )
    else:
        require_exists(full_ckpt, name="full pretrained checkpoint")

    variants = build_variants(args)
    summary_rows: list[dict[str, Any]] = []

    for variant in variants:
        name = variant["name"]
        variant_dir = workspace / name

        if args.clean_ablation_dirs and variant_dir.exists() and variant["type"] == "pretrain_then_downstream":
            print(f"[CLEAN] Removing old ablation dir: {variant_dir}", flush=True)
            if not args.dry_run:
                shutil.rmtree(variant_dir)

        variant_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path: str | None = variant.get("checkpoint")

        
        # Variant-specific pretraining
    
        if variant["type"] == "pretrain_then_downstream":
            ablation_pretrain_dir = variant_dir / "pretraining"
            ablation_curriculum = variant_dir / "curriculum.json"

            copy_curriculum_with_stage_drop(
                args.curriculum,
                ablation_curriculum,
                drop_modes=set(variant.get("drop_modes", set())),
            )

            ablation_ckpt = run_pretraining(
                args,
                train_unified_script=scripts["train_unified"],
                curriculum_path=ablation_curriculum,
                output_dir=ablation_pretrain_dir,
            )
            checkpoint_path = str(ablation_ckpt)

        
        # Downstream
        
        fitness_ckpt = run_train_fitness(
            args,
            train_fitness_script=scripts["train_fitness"],
            variant_dir=variant_dir,
            train_jsonl=split_paths["train_jsonl"],
            calibration_jsonl=split_paths["calibration_jsonl"],
            checkpoint_path=checkpoint_path,
            disable_extra_features=bool(variant.get("disable_extra_features", False)),
            skip_pretrained=bool(variant.get("skip_pretrained", False)),
        )

    
        # Evaluation
        
        pred_path, metrics_path = run_evaluation(
            args,
            evaluate_jsonl_script=scripts["evaluate_jsonl"],
            evaluate_sheet_script=scripts["evaluate_spreadsheet"],
            variant_dir=variant_dir,
            future_jsonl=split_paths["future_jsonl"],
            fitness_checkpoint=fitness_ckpt,
        )

        summary_row: dict[str, Any] = {
            "variant": name,
            "variant_type": variant["type"],
            "drop_modes": sorted(list(variant.get("drop_modes", []))),
            "disable_extra_features": bool(variant.get("disable_extra_features", False)),
            "skip_pretrained": bool(variant.get("skip_pretrained", False)),
            "pretrained_checkpoint": checkpoint_path,
            "fitness_checkpoint": str(fitness_ckpt),
            "predictions_path": str(pred_path),
            "metrics_json": str(metrics_path),
            "eval_mode": args.eval_mode,
        }

        if metrics_path.exists():
            try:
                metrics = load_json(metrics_path)
                for key in [
                    "n",
                    "pearson",
                    "spearman",
                    "rmse",
                    "mae",
                    "r2",
                    "ece",
                    "gaussian_nll",
                    "variance_pi_coverage_95",
                    "calibrated_pi_coverage_95",
                    "n_rows",
                    "n_with_actual_fitness",
                ]:
                    val = metric_value(metrics, key)
                    if val is not None:
                        summary_row[key] = val
            except Exception as e:
                summary_row["metrics_load_error"] = str(e)

        summary_rows.append(summary_row)

        save_json(workspace / "experiment_summary.json", summary_rows)

    save_json(workspace / "experiment_summary.json", summary_rows)
    print(f"\n[DONE] Summary written to {workspace / 'experiment_summary.json'}", flush=True)


if __name__ == "__main__":
    main()