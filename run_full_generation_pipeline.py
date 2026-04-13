# run_full_generation_pipeline

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str]) -> None:
    print("\n[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--gen1", required=True)
    p.add_argument("--gen2", required=True)
    p.add_argument("--gen3", required=True)
    p.add_argument("--gen4", required=True)
    p.add_argument("--gen5", required=True)
    p.add_argument("--gen6", required=True)
    p.add_argument("--wild_type", default=None)

    p.add_argument("--pretrained_checkpoint", required=True)
    p.add_argument("--workspace", required=True)

    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--val_frac", type=float, default=0.10)
    p.add_argument("--calibration_frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--normalize_targets", action="store_true")
    p.add_argument("--disable_clip_targets", action="store_true")
    p.add_argument("--freeze_encoder_epochs", type=int, default=0)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)

    p.add_argument("--token_dim", type=int, default=256)
    p.add_argument("--cnn_hidden_dim", type=int, default=256)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--num_layers", type=int, default=8)
    p.add_argument("--num_global_tokens", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)

    p.add_argument("--loss_type", default="gaussian_nll", choices=["mse", "gaussian_nll"])
    p.add_argument("--ranking_weight", type=float, default=0.4)
    p.add_argument("--ranking_loss_type", default="logistic", choices=["logistic", "margin"])
    p.add_argument("--ranking_margin", type=float, default=0.1)
    p.add_argument("--rank_within_generations_only", action="store_true")
    p.add_argument("--uncertainty_weight", type=float, default=0.01)

    p.add_argument("--use_variance_interval", action="store_true")
    p.add_argument("--use_calibrated_interval", action="store_true")
    p.add_argument("--calibration_summary_json", default=None)
    p.add_argument("--top_k_per_generation", type=int, default=25)

    p.add_argument("--prepare_script", default="prepare_f1_ligase_generation_data.py")
    p.add_argument("--train_script", default="train_fitness.py")
    p.add_argument("--eval_script", default="evaluate_blinded_fitness_spreadsheet.py")

    return p.parse_args()


def main():
    args = parse_args()
    workspace = Path(args.workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    train_jsonl = workspace / "train_split.jsonl"
    val_jsonl = workspace / "val_split.jsonl"
    calibration_jsonl = workspace / "calibration_split.jsonl"
    eval_blinded_input = workspace / "eval_blinded_input.xlsx"

    fitness_checkpoint = workspace / "fitness_model.pt"
    training_metrics_jsonl = workspace / "fitness_training_metrics.jsonl"
    calibration_json = workspace / "calibration_summary.json"

    eval_output = workspace / "eval_gen3_6_predictions.xlsx"
    eval_metrics = workspace / "eval_gen3_6_metrics.json"

    prepare_cmd = [
        sys.executable,
        args.prepare_script,
        "--gen1", args.gen1,
        "--gen2", args.gen2,
        "--gen3", args.gen3,
        "--gen4", args.gen4,
        "--gen5", args.gen5,
        "--gen6", args.gen6,
        "--workspace", str(workspace),
        "--val_frac", str(args.val_frac),
        "--calibration_frac", str(args.calibration_frac),
        "--seed", str(args.seed),
    ]
    run_command(prepare_cmd)

    train_cmd = [
        sys.executable,
        args.train_script,
        "--train_jsonl", str(train_jsonl),
        "--val_jsonl", str(val_jsonl),
        "--calibration_jsonl", str(calibration_jsonl),
        "--checkpoint", args.pretrained_checkpoint,
        "--output", str(fitness_checkpoint),
        "--device", args.device,
        "--seed", str(args.seed),
        "--batch_size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--grad_clip", str(args.grad_clip),
        "--num_workers", str(args.num_workers),
        "--freeze_encoder_epochs", str(args.freeze_encoder_epochs),
        "--max_length", str(args.max_length),
        "--token_dim", str(args.token_dim),
        "--cnn_hidden_dim", str(args.cnn_hidden_dim),
        "--hidden_dim", str(args.hidden_dim),
        "--num_heads", str(args.num_heads),
        "--num_layers", str(args.num_layers),
        "--num_global_tokens", str(args.num_global_tokens),
        "--dropout", str(args.dropout),
        "--loss_type", args.loss_type,
        "--ranking_weight", str(args.ranking_weight),
        "--ranking_loss_type", args.ranking_loss_type,
        "--ranking_margin", str(args.ranking_margin),
        "--uncertainty_weight", str(args.uncertainty_weight),
        "--metrics_jsonl", str(training_metrics_jsonl),
        "--calibration_json", str(calibration_json),
    ]

    if args.normalize_targets:
        train_cmd.append("--normalize_targets")
    if args.disable_clip_targets:
        train_cmd.append("--disable_clip_targets")
    if args.rank_within_generations_only:
        train_cmd.append("--rank_within_generations_only")

    run_command(train_cmd)

    eval_cmd = [
        sys.executable,
        args.eval_script,
        "--input_table", str(eval_blinded_input),
        "--checkpoint", str(fitness_checkpoint),
        "--output_table", str(eval_output),
        "--metrics_json", str(eval_metrics),
        "--device", args.device,
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--sequence_col", "Sequences",
        "--fitness_col", "Mean_RA",
        "--generation_col", "Generation",
        "--min_generation", "3",
        "--top_k_per_generation", str(args.top_k_per_generation),
    ]

    if args.max_length is not None:
        eval_cmd.extend(["--max_length", str(args.max_length)])

    if args.use_variance_interval:
        eval_cmd.append("--use_variance_interval")

    if args.use_calibrated_interval:
        eval_cmd.append("--use_calibrated_interval")

    if args.calibration_summary_json is not None:
        eval_cmd.extend(["--calibration_summary_json", args.calibration_summary_json])

    run_command(eval_cmd)

    print("\n=== PIPELINE COMPLETE ===")
    print(f"Workspace: {workspace}")
    print(f"Train JSONL: {train_jsonl}")
    print(f"Val JSONL: {val_jsonl}")
    print(f"Calibration JSONL: {calibration_jsonl}")
    print(f"Downstream checkpoint: {fitness_checkpoint}")
    print(f"Calibration summary JSON: {calibration_json}")
    print(f"Blinded eval input: {eval_blinded_input}")
    print(f"Eval workbook: {eval_output}")
    print(f"Eval metrics JSON: {eval_metrics}")


if __name__ == "__main__":
    main()