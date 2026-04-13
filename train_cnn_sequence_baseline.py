
# train_cnn_sequence_baseline.py


from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tokenizer import NucleotideTokenizer, TokenizerConfig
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
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")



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


def infer_row_id(row: dict[str, Any], idx: int) -> str:
    rid = row.get("id", None)
    if rid is not None and str(rid).strip():
        return str(rid)
    seq = normalize_sequence(row.get("sequence", ""))
    if seq:
        return f"row_{idx}_{seq[:24]}"
    return f"row_{idx}"


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def maybe_denormalize(
    x: torch.Tensor,
    *,
    mean: torch.Tensor | None,
    std: torch.Tensor | None,
) -> torch.Tensor:
    if mean is None or std is None:
        return x
    return x * std.to(x.device) + mean.to(x.device)


def z_from_interval_level(level: float) -> float:
    if not (0.0 < level < 1.0):
        raise ValueError(f"interval level must be in (0,1), got {level}")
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


def compute_grad_norm(model: nn.Module) -> float:
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        total_sq += float(torch.sum(g * g).item())
    return math.sqrt(total_sq) if total_sq > 0.0 else 0.0


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }

# Dataset

class SequenceFitnessDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: NucleotideTokenizer,
        *,
        require_fitness: bool,
        min_length: int = 1,
        max_length: int | None = None,
        normalize_targets: bool = False,
    ):
        self.tokenizer = tokenizer
        self.normalize_targets = bool(normalize_targets)

        cleaned_rows: list[dict[str, Any]] = []

        for idx, row in enumerate(rows):
            seq = normalize_sequence(row.get("sequence", ""))
            if not seq:
                continue

            if max_length is not None:
                seq = seq[:max_length]
            if len(seq) < min_length:
                continue

            fitness = as_float_or_none(row.get("fitness"))
            if require_fitness and fitness is None:
                continue

            cleaned_rows.append(
                {
                    "id": infer_row_id(row, idx),
                    "sequence": seq,
                    "generation": int(row.get("generation", -1)) if str(row.get("generation", "")).strip() else -1,
                    "family": str(row.get("family", "unknown")),
                    "domain": str(row.get("domain", "unknown")),
                    "source": str(row.get("source", "unknown")),
                    "fitness": fitness,
                    "raw_row": row,
                    "input_ids": tokenizer.encode_to_tensor(seq),
                }
            )

        if not cleaned_rows:
            raise ValueError("No valid rows remained after filtering.")

        self.rows = cleaned_rows

        target_values = [r["fitness"] for r in self.rows if r["fitness"] is not None]
        if self.normalize_targets and target_values:
            t = torch.tensor(target_values, dtype=torch.float32)
            self.target_mean = t.mean()
            self.target_std = t.std().clamp_min(1e-6)
        else:
            self.target_mean = None
            self.target_std = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = dict(self.rows[idx])

        fitness = row["fitness"]
        if fitness is not None and self.normalize_targets and self.target_mean is not None and self.target_std is not None:
            target = (torch.tensor(float(fitness), dtype=torch.float32) - self.target_mean) / self.target_std
            row["target"] = target
        elif fitness is not None:
            row["target"] = torch.tensor(float(fitness), dtype=torch.float32)

        return row


def collate_sequence_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    if not batch:
        raise ValueError("Received empty batch.")

    max_len = max(int(x["input_ids"].numel()) for x in batch)

    input_ids = []
    attention_mask = []

    ids = []
    seqs = []
    gens = []
    fams = []
    domains = []
    sources = []
    actuals = []
    raw_rows = []

    has_target = all("target" in x for x in batch)
    targets = []

    for x in batch:
        ids_t = x["input_ids"]
        L = int(ids_t.numel())
        pad = max_len - L

        input_ids.append(
            torch.cat(
                [ids_t, torch.full((pad,), pad_token_id, dtype=ids_t.dtype)],
                dim=0,
            )
        )
        attention_mask.append(
            torch.cat(
                [torch.ones(L, dtype=torch.bool), torch.zeros(pad, dtype=torch.bool)],
                dim=0,
            )
        )

        ids.append(x["id"])
        seqs.append(x["sequence"])
        gens.append(x["generation"])
        fams.append(x["family"])
        domains.append(x["domain"])
        sources.append(x["source"])
        actuals.append(x.get("fitness"))
        raw_rows.append(x["raw_row"])

        if has_target:
            targets.append(x["target"].float())

    out = {
        "input_ids": torch.stack(input_ids).long(),
        "attention_mask": torch.stack(attention_mask).bool(),
        "id": ids,
        "sequence": seqs,
        "generation": gens,
        "family": fams,
        "domain": domains,
        "source": sources,
        "actual_fitness": actuals,
        "raw_row": raw_rows,
    }

    if has_target:
        out["target"] = torch.stack(targets).float()

    return out


# Model

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dropout: float):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNSequenceRegressor(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_token_id: int,
        *,
        embed_dim: int = 128,
        conv_channels: list[int] | None = None,
        kernel_size: int = 5,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        use_variance_head: bool = True,
    ):
        super().__init__()

        if conv_channels is None:
            conv_channels = [128, 256]

        if not conv_channels:
            raise ValueError("conv_channels must be non-empty.")

        self.pad_token_id = int(pad_token_id)
        self.use_variance_head = bool(use_variance_head)

        self.embedding = nn.Embedding(
            num_embeddings=int(vocab_size),
            embedding_dim=int(embed_dim),
            padding_idx=self.pad_token_id,
        )

        channels = [int(embed_dim)] + [int(c) for c in conv_channels]
        convs = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            convs.append(ConvBlock(in_ch, out_ch, kernel_size=kernel_size, dropout=dropout))
        self.conv = nn.Sequential(*convs)

        final_ch = channels[-1]
        pooled_dim = final_ch * 2  # max + mean

        self.mlp = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.pred_head = nn.Linear(hidden_dim, 1)
        self.logvar_head = nn.Linear(hidden_dim, 1) if self.use_variance_head else None

    def masked_pool(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x:    [B, C, L]
        mask: [B, L] True = valid
        """
        if x.ndim != 3:
            raise ValueError(f"Expected x [B,C,L], got {tuple(x.shape)}")
        if mask.ndim != 2 or mask.shape[0] != x.shape[0] or mask.shape[1] != x.shape[2]:
            raise ValueError(f"Mask shape mismatch: x={tuple(x.shape)} mask={tuple(mask.shape)}")

        mask_f = mask.float().unsqueeze(1)  # [B,1,L]

        x_mean = (x * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp_min(1.0)

        x_masked = x.masked_fill(~mask.unsqueeze(1), float("-inf"))
        x_max = x_masked.max(dim=-1).values
        x_max = torch.where(torch.isfinite(x_max), x_max, torch.zeros_like(x_max))

        return torch.cat([x_max, x_mean], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids [B,L], got {tuple(input_ids.shape)}")
        if attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                f"Expected attention_mask {tuple(input_ids.shape)}, got {tuple(attention_mask.shape)}"
            )

        x = self.embedding(input_ids)      # [B,L,E]
        x = x.transpose(1, 2)              # [B,E,L]
        x = self.conv(x)                   # [B,C,L]

        pooled = self.masked_pool(x, attention_mask)  # [B,2C]
        h = self.mlp(pooled)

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


# Loss

def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def gaussian_nll_loss(
    pred: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    log_var = log_var.clamp(-10, 10)
    var = torch.exp(log_var)
    return torch.mean((pred - target) ** 2 / var + log_var)


# Train / Eval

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
            outputs = model(batch["input_ids"], batch["attention_mask"])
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
        outputs = model(batch["input_ids"], batch["attention_mask"])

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
        outputs = model(batch["input_ids"], batch["attention_mask"])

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


# Future inference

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
        outputs = model(batch["input_ids"], batch["attention_mask"])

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
        "baseline_type": "cnn_sequence",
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


# CLI


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--train_jsonl", required=True)
    p.add_argument("--val_jsonl", required=True)
    p.add_argument("--future_jsonl", required=True)

    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--min_length", type=int, default=1)
    p.add_argument("--max_length", type=int, default=512)

    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--conv_channels", default="128,256")
    p.add_argument("--kernel_size", type=int, default=5)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)

    p.add_argument("--normalize_targets", action="store_true")
    p.add_argument("--use_variance_head", action="store_true")

    p.add_argument("--interval_level", type=float, default=0.95)
    p.add_argument("--use_variance_interval", action="store_true")
    p.add_argument("--use_calibrated_interval", action="store_true")

    p.add_argument("--save_last_output", action="store_true")
    return p.parse_args()


# Main

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = NucleotideTokenizer(
        TokenizerConfig(
            add_bos=True,
            add_eos=True,
            map_t_to_u=True,
            allow_ambiguous_iupac=True,
        )
    )

    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.val_jsonl)
    future_rows = load_jsonl(args.future_jsonl)

    train_ds = SequenceFitnessDataset(
        train_rows,
        tokenizer=tokenizer,
        require_fitness=True,
        min_length=args.min_length,
        max_length=args.max_length,
        normalize_targets=args.normalize_targets,
    )
    val_ds = SequenceFitnessDataset(
        val_rows,
        tokenizer=tokenizer,
        require_fitness=True,
        min_length=args.min_length,
        max_length=args.max_length,
        normalize_targets=args.normalize_targets,
    )
    future_ds = SequenceFitnessDataset(
        future_rows,
        tokenizer=tokenizer,
        require_fitness=False,
        min_length=args.min_length,
        max_length=args.max_length,
        normalize_targets=False,
    )

    collate = lambda b: collate_sequence_batch(b, tokenizer.pad_token_id)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    future_loader = DataLoader(
        future_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )

    conv_channels = [int(x.strip()) for x in str(args.conv_channels).split(",") if x.strip()]
    if not conv_channels:
        raise ValueError("--conv_channels must contain at least one integer")

    model = CNNSequenceRegressor(
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_token_id,
        embed_dim=args.embed_dim,
        conv_channels=conv_channels,
        kernel_size=args.kernel_size,
        hidden_dim=args.hidden_dim,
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

    target_mean = train_ds.target_mean if args.normalize_targets else None
    target_std = train_ds.target_std if args.normalize_targets else None

    best_score = float("-inf")
    train_start = time.time()

    best_ckpt_path = out_dir / "model.pt"
    last_ckpt_path = out_dir / "model_last.pt"
    train_metrics_path = out_dir / "train_metrics.jsonl"
    calibration_json_path = out_dir / "calibration_summary.json"
    future_predictions_path = out_dir / "future_predictions.jsonl"
    future_metrics_path = out_dir / "future_metrics.json"

    best_calibration_summary: dict[str, Any] | None = None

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

        elapsed = time.time() - train_start

        log_row = {
            "epoch": epoch,
            "elapsed_sec": elapsed,
            "train_loss": float(train_stats["loss"]),
            "train_grad_norm": float(train_stats["grad_norm"]),
            "val_pearson": float(val_metrics.get("pearson", float("nan"))),
            "val_spearman": float(val_metrics.get("spearman", float("nan"))),
            "val_rmse": float(val_metrics.get("rmse", float("nan"))),
            "val_mae": float(val_metrics.get("mae", float("nan"))),
            "val_r2": float(val_metrics.get("r2", float("nan"))),
        }
        if "ece" in val_metrics:
            log_row["val_ece"] = float(val_metrics["ece"])
        if "gaussian_nll" in val_metrics:
            log_row["val_gaussian_nll"] = float(val_metrics["gaussian_nll"])

        append_jsonl(train_metrics_path, log_row)

        print(
            f"[cnn_baseline] epoch={epoch} "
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
                best_ckpt_path,
                model,
                optimizer,
                epoch=epoch,
                best_val_pearson=best_score,
                target_mean=target_mean,
                target_std=target_std,
                config_payload={
                    "baseline_type": "cnn_sequence",
                    "vocab_size": int(tokenizer.vocab_size),
                    "embed_dim": int(args.embed_dim),
                    "conv_channels": conv_channels,
                    "kernel_size": int(args.kernel_size),
                    "hidden_dim": int(args.hidden_dim),
                    "dropout": float(args.dropout),
                    "use_variance_head": bool(args.use_variance_head),
                    "normalize_targets": bool(args.normalize_targets),
                },
                calibration_summary=best_calibration_summary,
            )
            save_json(calibration_json_path, best_calibration_summary)

    if args.save_last_output:
        save_checkpoint(
            last_ckpt_path,
            model,
            optimizer,
            epoch=args.epochs,
            best_val_pearson=best_score,
            target_mean=target_mean,
            target_std=target_std,
            config_payload={
                "baseline_type": "cnn_sequence",
                "vocab_size": int(tokenizer.vocab_size),
                "embed_dim": int(args.embed_dim),
                "conv_channels": conv_channels,
                "kernel_size": int(args.kernel_size),
                "hidden_dim": int(args.hidden_dim),
                "dropout": float(args.dropout),
                "use_variance_head": bool(args.use_variance_head),
                "normalize_targets": bool(args.normalize_targets),
            },
            calibration_summary=best_calibration_summary,
        )

    # reload best checkpoint
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)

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

    save_jsonl(future_predictions_path, output_rows)
    save_json(future_metrics_path, metrics)

    print(f"[DONE] wrote best checkpoint to {best_ckpt_path}", flush=True)
    print(f"[DONE] wrote future predictions to {future_predictions_path}", flush=True)
    print(f"[DONE] wrote future metrics to {future_metrics_path}", flush=True)


if __name__ == "__main__":
    main()