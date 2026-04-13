# external_baseline_runner.py

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


# IO

def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def require_exists(path: str | Path, *, name: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing {name}: {p}")
    return p


# Helpers

def maybe_skip_if_exists(path: str | Path, *, skip_finished: bool, label: str) -> bool:
    p = Path(path)
    if skip_finished and p.exists():
        print(f"[SKIP] {label}: already exists at {p}", flush=True)
        return True
    return False


def metric_value(metrics: dict[str, Any], key: str) -> Any:
    return metrics.get(key, None)


def normalize_env(extra_env: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not extra_env:
        return out
    for k, v in extra_env.items():
        out[str(k)] = str(v)
    return out


def deep_format(obj: Any, variables: dict[str, Any]) -> Any:
    """
    Recursively format strings in nested dict/list structures.
    """
    if isinstance(obj, str):
        return obj.format(**variables)
    if isinstance(obj, list):
        return [deep_format(x, variables) for x in obj]
    if isinstance(obj, dict):
        return {k: deep_format(v, variables) for k, v in obj.items()}
    return obj


def command_from_config(cmd_obj: Any, variables: dict[str, Any]) -> list[str]:
    """
    Accept either:
      - list[str]
      - shell-like string
    Returns tokenized command list.
    """
    formatted = deep_format(cmd_obj, variables)
    if isinstance(formatted, list):
        return [str(x) for x in formatted]
    if isinstance(formatted, str):
        return shlex.split(formatted)
    raise TypeError(
        f"Command must be a list or string, got {type(formatted).__name__}"
    )


def run_command(
    cmd: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> None:
    cwd_str = str(cwd) if cwd is not None else None
    print("\n[RUN]", " ".join(shlex.quote(x) for x in cmd), flush=True)
    if cwd_str:
        print("[CWD]", cwd_str, flush=True)
    if env:
        print("[ENV-OVERRIDE]", env, flush=True)

    if dry_run:
        return

    proc_env = os.environ.copy()
    if env:
        proc_env.update(env)

    subprocess.run(
        cmd,
        check=True,
        cwd=cwd_str,
        env=proc_env,
    )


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


# Baseline execution

def run_baseline(
    baseline: dict[str, Any],
    *,
    shared_vars: dict[str, Any],
    skip_finished: bool,
    dry_run: bool,
) -> dict[str, Any]:
    name = str(baseline["name"])
    baseline_dir = Path(shared_vars["workspace"]) / name
    baseline_dir.mkdir(parents=True, exist_ok=True)

    vars_local = dict(shared_vars)
    vars_local["baseline_name"] = name
    vars_local["baseline_dir"] = str(baseline_dir)

    workdir = baseline.get("workdir", None)
    if workdir is not None:
        workdir = str(deep_format(workdir, vars_local))

    env = normalize_env(deep_format(baseline.get("env", {}), vars_local))

    metrics_json = baseline.get("metrics_json", "{baseline_dir}/future_metrics.json")
    metrics_json = Path(str(deep_format(metrics_json, vars_local)))

    predictions_path = baseline.get("predictions_path", None)
    if predictions_path is not None:
        predictions_path = Path(str(deep_format(predictions_path, vars_local)))

    
    # Optional prepare stage
    
    prepare_cmd_obj = baseline.get("prepare_cmd")
    if prepare_cmd_obj is not None:
        prepare_done = baseline_dir / ".prepare.done"
        if not maybe_skip_if_exists(
            prepare_done,
            skip_finished=skip_finished,
            label=f"{name} prepare stage",
        ):
            prepare_cmd = command_from_config(prepare_cmd_obj, vars_local)
            run_command(
                prepare_cmd,
                cwd=workdir,
                env=env,
                dry_run=dry_run,
            )
            if not dry_run:
                prepare_done.write_text("done\n", encoding="utf-8")


    # Train stage

    train_cmd_obj = baseline.get("train_cmd")
    if train_cmd_obj is not None:
        train_done = baseline_dir / ".train.done"
        if not maybe_skip_if_exists(
            train_done,
            skip_finished=skip_finished,
            label=f"{name} train stage",
        ):
            train_cmd = command_from_config(train_cmd_obj, vars_local)
            run_command(
                train_cmd,
                cwd=workdir,
                env=env,
                dry_run=dry_run,
            )
            if not dry_run:
                train_done.write_text("done\n", encoding="utf-8")

    # Eval stage
    
    eval_cmd_obj = baseline.get("eval_cmd")
    if eval_cmd_obj is None:
        raise KeyError(f"Baseline '{name}' is missing required key 'eval_cmd'.")

    if not maybe_skip_if_exists(
        metrics_json,
        skip_finished=skip_finished,
        label=f"{name} eval stage",
    ):
        eval_cmd = command_from_config(eval_cmd_obj, vars_local)
        run_command(
            eval_cmd,
            cwd=workdir,
            env=env,
            dry_run=dry_run,
        )

    if not dry_run:
        require_exists(metrics_json, name=f"{name} metrics_json")

    result: dict[str, Any] = {
        "baseline": name,
        "workdir": workdir,
        "baseline_dir": str(baseline_dir),
        "metrics_json": str(metrics_json),
        "predictions_path": str(predictions_path) if predictions_path is not None else None,
        "env": env,
    }

    if not dry_run and metrics_json.exists():
        try:
            metrics = load_json(metrics_json)
            if isinstance(metrics, dict):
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
                        result[key] = val
        except Exception as e:
            result["metrics_load_error"] = str(e)

    return result



# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Production-ready runner for external pretrained baselines."
    )

    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--baselines_config", required=True)

    p.add_argument("--prepare_splits_script", default="prepare_generation_splits.py")
    p.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") else "cpu")
    p.add_argument("--seed", type=int, default=42)

    # split config
    p.add_argument("--train_generations", default="1,2")
    p.add_argument("--future_min_generation", type=int, default=3)
    p.add_argument("--calibration_frac", type=float, default=0.15)
    p.add_argument("--dedup_key", default="sequence", choices=["sequence", "id", "sequence_or_id"])
    p.add_argument("--min_sequence_length", type=int, default=4)
    p.add_argument("--prefer_known_fitness", action="store_true")
    p.add_argument("--drop_missing_fitness_from_train", action="store_true")

    # runtime vars exposed to command templates
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--interval_level", type=float, default=0.95)

    # execution
    p.add_argument("--skip_finished", action="store_true")
    p.add_argument("--dry_run", action="store_true")

    return p.parse_args()


# Main

def main() -> None:
    args = parse_args()

    workspace = Path(args.workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    prepare_script = require_exists(
        args.prepare_splits_script,
        name="prepare_generation_splits script",
    )

    config = load_json(args.baselines_config)
    if not isinstance(config, dict) or "baselines" not in config:
        raise ValueError("Baselines config must be a JSON object with a 'baselines' list.")
    baselines = config["baselines"]
    if not isinstance(baselines, list) or not baselines:
        raise ValueError("'baselines' must be a non-empty list.")

    split_paths = prepare_splits(
        args,
        prepare_script=prepare_script,
        split_dir=workspace / "splits",
    )

    shared_vars: dict[str, Any] = {
        "python": sys.executable,
        "workspace": str(workspace),
        "input_jsonl": str(args.input_jsonl),
        "train_jsonl": str(split_paths["train_jsonl"]),
        "calibration_jsonl": str(split_paths["calibration_jsonl"]),
        "future_jsonl": str(split_paths["future_jsonl"]),
        "device": str(args.device),
        "seed": str(args.seed),
        "batch_size": str(args.batch_size),
        "eval_batch_size": str(args.eval_batch_size),
        "max_length": str(args.max_length),
        "interval_level": str(args.interval_level),
    }

    summary_rows: list[dict[str, Any]] = []

    for baseline in baselines:
        if not isinstance(baseline, dict):
            raise ValueError(f"Each baseline must be a dict, got {type(baseline).__name__}")
        if "name" not in baseline:
            raise KeyError("Each baseline must have a 'name'.")
        if "eval_cmd" not in baseline:
            raise KeyError(f"Baseline '{baseline.get('name', '?')}' missing required 'eval_cmd'.")

        result = run_baseline(
            baseline,
            shared_vars=shared_vars,
            skip_finished=args.skip_finished,
            dry_run=args.dry_run,
        )
        summary_rows.append(result)
        save_json(workspace / "external_baseline_summary.json", summary_rows)

    save_json(workspace / "external_baseline_summary.json", summary_rows)
    print(f"\n[DONE] Summary written to {workspace / 'external_baseline_summary.json'}", flush=True)


if __name__ == "__main__":
    main()