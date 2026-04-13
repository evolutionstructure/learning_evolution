# external_embedding_fitness_baseline.py

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from fitness_metrics import (
    regression_metrics,
    calibration_metrics,
    gaussian_nll_metrics,
)


# Reproducibility

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



# IO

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
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_embedding_store(path: str | Path) -> tuple[str, dict[str, torch.Tensor]]:
    """
    Returns:
      key_mode in {"id", "sequence", "direct"}
      store dict[str, Tensor[D]]
    """
    obj = torch.load(path, map_location="cpu")

    if not isinstance(obj, dict):
        raise TypeError(f"Embedding file must contain a dict, got {type(obj).__name__}")

    if "by_id" in obj:
        store = obj["by_id"]
        key_mode = "id"
    elif "by_sequence" in obj:
        store = obj["by_sequence"]
        key_mode = "sequence"
    else:
        store = obj
        key_mode = "direct"

    if not isinstance(store, dict) or not store:
        raise ValueError(f"Embedding store is empty or invalid in {path}")

    normalized: dict[str, torch.Tensor] = {}
    feature_dim: int | None = None

    for k, v in store.items():
        t = v if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32)
        t = t.detach().float().reshape(-1)
        if t.numel() == 0:
            continue

        if feature_dim is None:
            feature_dim = int(t.numel())
        elif int(t.numel()) != feature_dim:
            raise ValueError(
                f"Inconsistent embedding dimension in {path}: expected {feature_dim}, got {int(t.numel())}"
            )

        normalized[str(k)] = t

    if not normalized:
        raise ValueError(f"No usable embeddings found in {path}")

    return key_mode, normalized


# Helpers 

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
    if isinstance(x, str) and not x.strip():
        return None
    try:
        y = float(x)
    except Exception:
        return None
    if not math.isfinite(y):
        return None
    return float(y)


def z_from_interval_level(level: float) -> float:
    if not (0.0 < level < 1.0):
        raise ValueError(f"interval level must be in (0,1), got {level}")
    # common values without scipy dependency
    table = {
        0.68: 1.0,
        0.80: 1.2815515655446004,
        0.90: 1.6448536269514722,
        0.95: 1.959963984540054,
        0.98: 2.3263478740408408,
        0.99: 2.5758293035489004,
    }
    rounded = round(level, 2)
    if rounded in table:
        return table[rounded]
    # fallback approximation
    # Abramowitz-Stegun style inverse erf approximation
    a = 0.147
    x = 2.0 * level - 1.0
    ln = math.log(1.0 - x * x)
    term = 2.0 / (math.pi * a) + ln / 2.0
    erfinv = math.copysign(math.sqrt(math.sqrt(term * term - ln / a) - term), x)
    return math.sqrt(2.0) * erfinv


def variance_interval(
    mean: float,
    variance: float | None,
    *,
    z_value: float,
) -> tuple[float | None, float | None, float | None]:
    if variance is None or variance < 0 or not math.isfinite(variance):
        return None, None, None
    std = math.sqrt(max(variance, 0.0))
    lower = mean - z_value * std
    upper = mean + z_value * std
    return std, lower, upper


def conformal_interval(
    mean: float,
    calibration_summary: dict[str, Any] | None,
    *,
    level: float,
) -> tuple[float | None, float | None, float | None]:
    if calibration_summary is None:
        return None, None, None

    quantiles = calibration_summary.get("quantiles", {})
    if not isinstance(quantiles, dict) or not quantiles:
        return None, None, None

    key = str(level)
    if key in quantiles:
        radius = float(quantiles[key])
    else:
        available = []
        for k, v in quantiles.items():
            try:
                available.append((float(k), float(v)))
            except Exception:
                continue
        if not available:
            return None, None, None
        _, radius = min(available, key=lambda kv: abs(kv[0] - level))

    lower = mean - radius
    upper = mean + radius
    return radius, lower, upper


# Dataset

class EmbeddingFitnessDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        embedding_store: dict[str, torch.Tensor],
        *,
        key_mode: str,
        require_fitness: bool,
    ):
        self.rows: list[dict[str, Any]] = []
        self.embedding_dim: int | None = None

        for idx, row in enumerate(rows):
            seq = normalize_sequence(row.get("sequence", ""))
            if not seq:
                continue

            rid = str(row.get("id", f"row_{idx}"))
            target = as_float_or_none(row.get("fitness"))

            if require_fitness and target is None:
                continue

            if key_mode == "id":
                key = rid
            elif key_mode == "sequence":
                key = seq
            else:
                # direct fallback: prefer id, then sequence
                key = rid if rid in embedding_store else seq

            if key not in embedding_store:
                continue

            emb = embedding_store[key].float().reshape(-1)
            if self.embedding_dim is None:
                self.embedding_dim = int(emb.numel())
            elif int(emb.numel()) != self.embedding_dim:
                raise ValueError(
                    f"Inconsistent embedding dimension in dataset: expected {self.embedding_dim}, got {int(emb.numel())}"
                )

            self.rows.append(
                {
                    "id": rid,
                    "sequence": seq,
                    "generation": int(row.get("generation", -1)) if str(row.get("generation", "")).strip() else -1,
                    "family": str(row.get("family", "unknown")),
                    "domain": str(row.get("domain", "unknown")),
                    "source": str(row.get("source", "unknown")),
                    "fitness": target,
                    "embedding": emb,
                    "raw_row": row,
                }
            )

        if not self.rows:
            raise ValueError("No usable rows remained after aligning rows with embeddings.")

        if self.embedding_dim is None:
            raise RuntimeError("Failed to infer embedding_dim.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def collate_embedding_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Received empty batch.")

    embeddings = torch.stack([x["embedding"].float() for x in batch], dim=0)

    targets = []
    has_target = True
    for x in batch:
        if x["fitness"] is None:
            has_target = False
            break
        targets.append(float(x["fitness"]))

    out = {
        "embedding": embeddings,
        "id": [x["id"] for x in batch],
        "sequence": [x["sequence"] for x in batch],
        "generation": [x["generation"] for x in batch],
        "family": [x["family"] for x in batch],
        "domain": [x["domain"] for x in batch],
        "source": [x["source"] for x in batch],
        "raw_row": [x["raw_row"] for x in batch],
        "actual_fitness": [x["fitness"] for x in batch],
    }

    if has_target:
        out["target"] = torch.tensor(targets, dtype=torch.float32)

    return out


# Model

class ExternalEmbeddingRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        *,
        hidden_dim: int = 512,
        depth: int = 2,
        dropout: float = 0.2,
        use_variance_head: bool = True,
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim must be > 0, got {input_dim}")

        layers: list[nn.Module] = []
        dim = input_dim
        for _ in range(depth):
            layers.append(nn.LayerNorm(dim))
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.pred_head = nn.Linear(dim, 1)
        self.use_variance_head = bool(use_variance_head)
        self.logvar_head = nn.Linear(dim, 1) if self.use_variance_head else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 2:
            raise ValueError(f"Expected [B, D] embedding tensor, got {tuple(x.shape)}")

        h = self.backbone(x)
        pred = self.pred_head(h).squeeze(-1)

        if self.use_variance_head:
            log_var = self.logvar_head(h).squeeze(-1).clamp(-10, 10)
            return {
                "prediction": pred,
                "log_variance": log_var,
            }

        return {
            "prediction": pred,
            "log_variance": None,
        }


# Losses

def gaussian_nll_loss(
    pred: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    log_var = log_var.clamp(-10, 10)
    var = torch.exp(log_var)
    return torch.mean((pred - target) ** 2 / var + log_var)


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


# Training / evaluation

def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def maybe_denormalize(
    x: torch.Tensor,
    *,
    mean: torch.Tensor | None,
    std: torch.Tensor | None,
) -> torch.Tensor:
    if mean is None or std is None:
        return x
    return x * std.to(x.device) + mean.to(x.device)


def compute_grad_norm(model: nn.Module) -> float:
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        total_sq += float(torch.sum(g * g).item())
    return math.sqrt(total_sq) if total_sq > 0.0 else 0.0


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    use_variance_head: bool,
    grad_clip: float,
) -> dict[str, float]:
    model.train()

    total_loss = 0.0
    total_grad_norm = 0.0
    steps = 0

    autocast_enabled = (device.type == "cuda")
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_enabled,
        ):
            outputs = model(batch["embedding"])
            pred = outputs["prediction"]
            target = batch["target"]

            if use_variance_head:
                loss = gaussian_nll_loss(pred, outputs["log_variance"], target)
            else:
                loss = mse_loss(pred, target)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss encountered: {float(loss.detach().cpu())}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        grad_norm = compute_grad_norm(model)

        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().cpu().item())
        total_grad_norm += grad_norm
        steps += 1

    if steps == 0:
        raise RuntimeError("Training loader produced zero batches.")

    return {
        "loss": total_loss / steps,
        "grad_norm": total_grad_norm / steps,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    target_mean: torch.Tensor | None,
    target_std: torch.Tensor | None,
    use_variance_head: bool,
) -> dict[str, float]:
    model.eval()

    preds = []
    targets = []
    vars_ = []
    log_vars = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["embedding"])

        pred = maybe_denormalize(outputs["prediction"], mean=target_mean, std=target_std)
        target = maybe_denormalize(batch["target"], mean=target_mean, std=target_std)

        preds.append(pred.detach().cpu())
        targets.append(target.detach().cpu())

        if use_variance_head and outputs["log_variance"] is not None:
            log_var = outputs["log_variance"]
            if target_std is not None:
                std_value = float(target_std.detach().cpu().item())
                if std_value > 0:
                    log_var = log_var + (2.0 * math.log(std_value))
            log_vars.append(log_var.detach().cpu())
            vars_.append(torch.exp(log_var.detach().cpu()))

    pred_t = torch.cat(preds)
    target_t = torch.cat(targets)
    metrics = regression_metrics(pred_t, target_t)

    if use_variance_head and log_vars:
        var_t = torch.cat(vars_)
        log_var_t = torch.cat(log_vars)
        metrics.update(calibration_metrics(pred_t, var_t, target_t))
        metrics.update(gaussian_nll_metrics(pred_t, log_var_t, target_t))

    return metrics


@torch.no_grad()
def build_calibration_summary(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    target_mean: torch.Tensor | None,
    target_std: torch.Tensor | None,
) -> dict[str, Any]:
    model.eval()

    preds = []
    targets = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["embedding"])

        pred = maybe_denormalize(outputs["prediction"], mean=target_mean, std=target_std)
        target = maybe_denormalize(batch["target"], mean=target_mean, std=target_std)

        preds.append(pred.detach().cpu())
        targets.append(target.detach().cpu())

    pred_t = torch.cat(preds).reshape(-1)
    target_t = torch.cat(targets).reshape(-1)
    abs_resid = torch.abs(pred_t - target_t)

    levels = [0.68, 0.80, 0.90, 0.95, 0.99]
    quantiles: dict[str, float] = {}
    for level in levels:
        q = torch.quantile(abs_resid, q=torch.tensor(level, dtype=torch.float32))
        quantiles[str(level)] = float(q.item())

    return {
        "method": "absolute_residual_quantiles",
        "n": int(abs_resid.numel()),
        "avg_abs_residual": float(abs_resid.mean().item()),
        "quantiles": quantiles,
    }



# Checkpointing

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    best_val_pearson: float,
    target_mean: torch.Tensor | None,
    target_std: torch.Tensor | None,
    config_payload: dict[str, Any],
    calibration_summary: dict[str, Any] | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_val_pearson": float(best_val_pearson),
        "target_mean": float(target_mean) if target_mean is not None else 0.0,
        "target_std": float(target_std) if target_std is not None else 1.0,
        "config": config_payload,
        "calibration_summary": calibration_summary,
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device)


# Main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--train_jsonl", required=True)
    p.add_argument("--val_jsonl", required=True)
    p.add_argument("--future_jsonl", required=True)

    p.add_argument("--train_embeddings", required=True)
    p.add_argument("--val_embeddings", required=True)
    p.add_argument("--future_embeddings", required=True)

    p.add_argument("--output_checkpoint", required=True)
    p.add_argument("--output_predictions", required=True)
    p.add_argument("--metrics_json", required=True)

    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)

    p.add_argument("--normalize_targets", action="store_true")
    p.add_argument("--use_variance_head", action="store_true")
    p.add_argument("--interval_level", type=float, default=0.95)
    p.add_argument("--use_variance_interval", action="store_true")
    p.add_argument("--use_calibrated_interval", action="store_true")
    p.add_argument("--save_last_output", default=None)

    return p.parse_args()


@torch.no_grad()
def run_future_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    target_mean: torch.Tensor | None,
    target_std: torch.Tensor | None,
    use_variance_head: bool,
    calibration_summary: dict[str, Any] | None,
    interval_level: float,
    use_variance_interval: bool,
    use_calibrated_interval: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()

    z_value = z_from_interval_level(interval_level)
    level_pct = int(round(interval_level * 100))

    output_rows: list[dict[str, Any]] = []
    all_pred: list[float] = []
    all_true: list[float] = []
    all_var: list[float] = []
    all_log_var: list[float] = []

    n_cov_var_den = 0
    n_cov_var_num = 0
    n_cov_cal_den = 0
    n_cov_cal_num = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["embedding"])

        pred_t = maybe_denormalize(outputs["prediction"], mean=target_mean, std=target_std)
        pred_list = pred_t.reshape(-1).detach().cpu().tolist()

        if use_variance_head and outputs["log_variance"] is not None:
            log_var_t = outputs["log_variance"]
            if target_std is not None:
                std_value = float(target_std.detach().cpu().item())
                if std_value > 0:
                    log_var_t = log_var_t + (2.0 * math.log(std_value))
            var_list = torch.exp(log_var_t).reshape(-1).detach().cpu().tolist()
            logvar_list = log_var_t.reshape(-1).detach().cpu().tolist()
        else:
            var_list = [None] * len(pred_list)
            logvar_list = [None] * len(pred_list)

        for i, mean_pred in enumerate(pred_list):
            row = dict(batch["raw_row"][i])

            actual = batch["actual_fitness"][i]
            variance = var_list[i]
            log_variance = logvar_list[i]

            row["predicted_fitness"] = float(mean_pred)
            row["actual_fitness"] = None if actual is None else float(actual)

            if actual is not None:
                err = float(mean_pred) - float(actual)
                row["error"] = err
                row["abs_error"] = abs(err)
                row["squared_error"] = err * err
                all_pred.append(float(mean_pred))
                all_true.append(float(actual))
            else:
                row["error"] = None
                row["abs_error"] = None
                row["squared_error"] = None

            if variance is not None:
                row["predicted_variance"] = float(variance)
                row["predicted_log_variance"] = float(log_variance)
                if actual is not None:
                    all_var.append(float(variance))
                    all_log_var.append(float(log_variance))
            else:
                row["predicted_variance"] = None
                row["predicted_log_variance"] = None

            if use_variance_interval:
                std, lower, upper = variance_interval(
                    float(mean_pred),
                    float(variance) if variance is not None else None,
                    z_value=z_value,
                )
                row["predicted_std"] = None if std is None else float(std)
                row[f"variance_pi_lower_{level_pct}"] = None if lower is None else float(lower)
                row[f"variance_pi_upper_{level_pct}"] = None if upper is None else float(upper)

                if actual is not None and lower is not None and upper is not None:
                    covered = float(lower <= float(actual) <= upper)
                    row["covered_variance_pi"] = covered
                    n_cov_var_den += 1
                    n_cov_var_num += int(covered)
                else:
                    row["covered_variance_pi"] = None
            else:
                row["predicted_std"] = None
                row[f"variance_pi_lower_{level_pct}"] = None
                row[f"variance_pi_upper_{level_pct}"] = None
                row["covered_variance_pi"] = None

            if use_calibrated_interval:
                radius, lower, upper = conformal_interval(
                    float(mean_pred),
                    calibration_summary,
                    level=interval_level,
                )
                row["calibrated_radius"] = None if radius is None else float(radius)
                row[f"calibrated_pi_lower_{level_pct}"] = None if lower is None else float(lower)
                row[f"calibrated_pi_upper_{level_pct}"] = None if upper is None else float(upper)

                if actual is not None and lower is not None and upper is not None:
                    covered = float(lower <= float(actual) <= upper)
                    row["covered_calibrated_pi"] = covered
                    n_cov_cal_den += 1
                    n_cov_cal_num += int(covered)
                else:
                    row["covered_calibrated_pi"] = None
            else:
                row["calibrated_radius"] = None
                row[f"calibrated_pi_lower_{level_pct}"] = None
                row[f"calibrated_pi_upper_{level_pct}"] = None
                row["covered_calibrated_pi"] = None

            output_rows.append(row)

    metrics: dict[str, Any] = {
        "n_rows": len(output_rows),
        "n_with_actual_fitness": len(all_true),
        "interval_level": float(interval_level),
        "used_variance_interval": bool(use_variance_interval),
        "used_calibrated_interval": bool(use_calibrated_interval),
    }

    if all_true:
        metrics.update(regression_metrics(all_pred, all_true))

    if all_var and len(all_var) == len(all_true) and len(all_log_var) == len(all_true):
        metrics.update(calibration_metrics(all_pred, all_var, all_true))
        metrics.update(gaussian_nll_metrics(all_pred, all_log_var, all_true))

    if use_variance_interval and n_cov_var_den > 0:
        metrics[f"variance_pi_coverage_{level_pct}"] = float(n_cov_var_num / n_cov_var_den)
        metrics[f"variance_pi_coverage_count_{level_pct}"] = int(n_cov_var_den)

    if use_calibrated_interval and n_cov_cal_den > 0:
        metrics[f"calibrated_pi_coverage_{level_pct}"] = float(n_cov_cal_num / n_cov_cal_den)
        metrics[f"calibrated_pi_coverage_count_{level_pct}"] = int(n_cov_cal_den)

    return output_rows, metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)

    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.val_jsonl)
    future_rows = load_jsonl(args.future_jsonl)

    train_key_mode, train_store = load_embedding_store(args.train_embeddings)
    val_key_mode, val_store = load_embedding_store(args.val_embeddings)
    future_key_mode, future_store = load_embedding_store(args.future_embeddings)

    train_ds = EmbeddingFitnessDataset(
        train_rows,
        train_store,
        key_mode=train_key_mode,
        require_fitness=True,
    )
    val_ds = EmbeddingFitnessDataset(
        val_rows,
        val_store,
        key_mode=val_key_mode,
        require_fitness=True,
    )
    future_ds = EmbeddingFitnessDataset(
        future_rows,
        future_store,
        key_mode=future_key_mode,
        require_fitness=False,
    )

    embedding_dim = int(train_ds.embedding_dim)
    if int(val_ds.embedding_dim) != embedding_dim or int(future_ds.embedding_dim) != embedding_dim:
        raise RuntimeError("Embedding dimension mismatch across train/val/future stores.")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_embedding_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_embedding_batch,
    )
    future_loader = DataLoader(
        future_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_embedding_batch,
    )

    target_mean = None
    target_std = None
    if args.normalize_targets:
        targets = torch.tensor([float(x["fitness"]) for x in train_ds.rows], dtype=torch.float32)
        target_mean = targets.mean()
        target_std = targets.std().clamp_min(1e-6)

    model = ExternalEmbeddingRegressor(
        input_dim=embedding_dim,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        dropout=args.dropout,
        use_variance_head=args.use_variance_head,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = float("-inf")
    best_calibration_summary: dict[str, Any] | None = None

    output_ckpt = Path(args.output_checkpoint)
    output_ckpt.parent.mkdir(parents=True, exist_ok=True)

    save_last_path = Path(args.save_last_output) if args.save_last_output else None
    if save_last_path is not None:
        save_last_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_stats = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            use_variance_head=args.use_variance_head,
            grad_clip=args.grad_clip,
        )

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            target_mean=target_mean,
            target_std=target_std,
            use_variance_head=args.use_variance_head,
        )

        print(
            f"[external_baseline] epoch={epoch} "
            f"train_loss={train_stats['loss']:.4f} "
            f"grad_norm={train_stats['grad_norm']:.4f} "
            f"pearson={float(val_metrics.get('pearson', float('nan'))):.4f} "
            f"spearman={float(val_metrics.get('spearman', float('nan'))):.4f} "
            f"rmse={float(val_metrics.get('rmse', float('nan'))):.4f} "
            f"mae={float(val_metrics.get('mae', float('nan'))):.4f}",
            flush=True,
        )

        score = float(val_metrics.get("pearson", float("-inf")))
        if math.isfinite(score) and score > best_score:
            best_score = score
            best_calibration_summary = build_calibration_summary(
                model,
                val_loader,
                device,
                target_mean=target_mean,
                target_std=target_std,
            )
            save_checkpoint(
                output_ckpt,
                model,
                optimizer,
                epoch=epoch,
                best_val_pearson=best_score,
                target_mean=target_mean,
                target_std=target_std,
                config_payload={
                    "input_dim": embedding_dim,
                    "hidden_dim": int(args.hidden_dim),
                    "depth": int(args.depth),
                    "dropout": float(args.dropout),
                    "use_variance_head": bool(args.use_variance_head),
                    "normalize_targets": bool(args.normalize_targets),
                    "baseline_type": "external_embedding_regressor",
                },
                calibration_summary=best_calibration_summary,
            )

    if save_last_path is not None:
        save_checkpoint(
            save_last_path,
            model,
            optimizer,
            epoch=args.epochs,
            best_val_pearson=best_score,
            target_mean=target_mean,
            target_std=target_std,
            config_payload={
                "input_dim": embedding_dim,
                "hidden_dim": int(args.hidden_dim),
                "depth": int(args.depth),
                "dropout": float(args.dropout),
                "use_variance_head": bool(args.use_variance_head),
                "normalize_targets": bool(args.normalize_targets),
                "baseline_type": "external_embedding_regressor",
            },
            calibration_summary=best_calibration_summary,
        )

    # reload best
    ckpt = load_checkpoint(output_ckpt, device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing:
        print(f"[WARN] Missing keys when reloading best checkpoint: {missing[:10]}")
    if unexpected:
        print(f"[WARN] Unexpected keys when reloading best checkpoint: {unexpected[:10]}")

    ckpt_target_mean = torch.tensor(float(ckpt.get("target_mean", 0.0)), dtype=torch.float32)
    ckpt_target_std = torch.tensor(float(ckpt.get("target_std", 1.0)), dtype=torch.float32)
    calibration_summary = ckpt.get("calibration_summary", best_calibration_summary)

    output_rows, metrics = run_future_inference(
        model,
        future_loader,
        device,
        target_mean=ckpt_target_mean if args.normalize_targets else None,
        target_std=ckpt_target_std if args.normalize_targets else None,
        use_variance_head=args.use_variance_head,
        calibration_summary=calibration_summary,
        interval_level=args.interval_level,
        use_variance_interval=args.use_variance_interval,
        use_calibrated_interval=args.use_calibrated_interval,
    )

    save_jsonl(args.output_predictions, output_rows)
    save_json(args.metrics_json, metrics)

    print(f"[DONE] wrote predictions to {args.output_predictions}", flush=True)
    print(f"[DONE] wrote metrics to {args.metrics_json}", flush=True)


if __name__ == "__main__":
    main()