"""Run model inference on a prepared single-window sample and compare with ground truth."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from training.modeling import SpatioTemporalTransformer

DEFAULT_CHECKPOINT = Path("training/outputs/checkpoint-120")
DEFAULT_SAMPLE_ROOT = Path("inference_inputs")

# ==== Global configuration parameters ====
CHECKPOINT_PATH = DEFAULT_CHECKPOINT
SAMPLE_DIR: Path | None = Path("inference_inputs/20250817T1600")
SAMPLE_KEY: str | None = None
DEVICE_STR = "cuda"
# =================================

logger = logging.getLogger(__name__)


def _load_sample(sample_dir: Path) -> tuple[Dict[str, Any], Dict[str, Any]]:
    metadata_path = sample_dir / "metadata.json"
    sample_path = sample_dir / "sample.npz"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found: {metadata_path}")
    if not sample_path.exists():
        raise FileNotFoundError(f"sample.npz not found: {sample_path}")

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    sample = np.load(sample_path)
    return metadata, sample


def _build_time_lag_features(delta_days: np.ndarray) -> np.ndarray:
    delta = np.array(delta_days, dtype=np.float32, copy=False)
    abs_delta = np.abs(delta)

    delta_scale_days = 30.0
    fast_decay_days = 1.0
    slow_decay_days = 7.0

    delta_scaled = np.clip(delta / delta_scale_days, -4.0, 4.0)
    abs_scaled = np.clip(abs_delta / delta_scale_days, 0.0, 4.0)
    delta_squared = delta_scaled ** 2
    fast_decay = np.exp(-abs_delta / fast_decay_days).astype(np.float32)
    slow_decay = np.exp(-abs_delta / slow_decay_days).astype(np.float32)
    same_day = (abs_delta < 1.0).astype(np.float32)
    market_leads = (delta >= 0.0).astype(np.float32)

    return np.stack(
        [
            delta_scaled,
            abs_scaled,
            delta_squared,
            fast_decay,
            slow_decay,
            same_day,
            market_leads,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)


def _format_item_row(
    item_name: str,
    taus: List[float],
    prediction: np.ndarray,
    target: np.ndarray,
) -> str:
    cells = [item_name]
    for tau, pred, truth in zip(taus, prediction, target):
        cells.append(f"τ={tau:.2f} pred={pred:+.4f} gt={truth:+.4f} Δ={pred - truth:+.4f}")
    return " | ".join(cells)


def run_inference(checkpoint: Path, sample_dir: Path, device: torch.device) -> None:
    metadata, sample = _load_sample(sample_dir)

    item_features = sample["item_features"]  # (L, N, F)
    market_features = sample["market_features"]  # (L_m, N_idx, F_idx)
    labels = sample["labels"]  # (N * Q,)
    delta_days = sample["time_delta_days"]  # (L, L_m)

    if item_features.ndim != 3:
        raise ValueError("item_features must have shape (sequence_length, num_items, feature_dim)")
    if market_features.ndim != 3:
        raise ValueError("market_features must have shape (market_length, num_indices, feature_dim)")

    num_items = len(metadata.get("item_ids", []))
    taus: List[float] = metadata.get("quantile_taus", [])
    if not taus:
        raise ValueError("metadata.json does not contain quantile_taus information")

    tensor_item = torch.from_numpy(np.transpose(item_features, (1, 0, 2)))  # (N, L, F)
    tensor_item = tensor_item.unsqueeze(0).to(device=device, dtype=torch.float32)

    tensor_market = torch.from_numpy(market_features).unsqueeze(0).to(device=device, dtype=torch.float32)

    time_lag_np = _build_time_lag_features(delta_days)
    tensor_time_lag = torch.from_numpy(time_lag_np).unsqueeze(0).to(device=device, dtype=torch.float32)

    model = SpatioTemporalTransformer.from_pretrained(
        checkpoint,
        torch_dtype=torch.float32,
    )
    model.to(device)
    model.eval()

    with torch.no_grad():
        outputs = model(
            item_features=tensor_item,
            market_features=tensor_market,
            time_lag_features=tensor_time_lag,
        )
    predictions = outputs.logits.squeeze(0).cpu().numpy()
    targets = labels.astype(np.float32, copy=False)

    q_per_item = len(taus)
    predictions = predictions.reshape(num_items, q_per_item)
    targets = targets.reshape(num_items, q_per_item)

    abs_errors = np.abs(predictions - targets)
    overall_mae = float(abs_errors.mean())
    per_tau_mae = abs_errors.mean(axis=0).tolist()

    item_names = metadata.get("item_names", metadata.get("item_ids", []))
    q_index = len(taus) - 1
    items_info: List[Dict[str, Any]] = []
    for idx, (item_id, name) in enumerate(zip(metadata.get("item_ids", []), item_names)):
        pred_row = predictions[idx]
        tgt_row = targets[idx]
        info = {
            "item_id": item_id,
            "item_name": name,
            "pred": pred_row.tolist(),
            "target": tgt_row.tolist(),
            "abs_error": abs_errors[idx].tolist(),
        }
        info["top_pred"] = float(pred_row[q_index])
        info["top_target"] = float(tgt_row[q_index])
        info["row"] = _format_item_row(name, taus, pred_row, tgt_row)
        items_info.append(info)

    sorted_by_pred = sorted(items_info, key=lambda x: x["top_pred"], reverse=True)
    sorted_by_target = sorted(items_info, key=lambda x: x["top_target"], reverse=True)

    result = {
        "checkpoint": str(checkpoint.resolve()),
        "sample_dir": str(sample_dir.resolve()),
        "history_end": metadata.get("history_end"),
        "overall_mae": overall_mae,
        "per_tau_mae": per_tau_mae,
        "taus": taus,
        "items": [
            {
                "item_id": info["item_id"],
                "item_name": info["item_name"],
                "pred": info["pred"],
                "target": info["target"],
                "abs_error": info["abs_error"],
            }
            for info in items_info
        ],
        "items_sorted_by_top_pred": [
            {
                "item_id": info["item_id"],
                "item_name": info["item_name"],
                "top_pred": info["top_pred"],
                "row": info["row"],
            }
            for info in sorted_by_pred
        ],
        "items_sorted_by_top_target": [
            {
                "item_id": info["item_id"],
                "item_name": info["item_name"],
                "top_target": info["top_target"],
                "row": info["row"],
            }
            for info in sorted_by_target
        ],
    }

    output_path = sample_dir / "inference_result.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info("Inference completed: overall MAE=%.6f", overall_mae)
    for idx, mae in enumerate(per_tau_mae):
        logger.info("τ=%.2f MAE=%.6f", taus[idx], mae)

    logger.info("Sorted by highest quantile predictions:")
    for info in sorted_by_pred:
        logger.info("%s", info["row"])

    logger.info("Sorted by highest quantile targets:")
    for info in sorted_by_target:
        logger.info("%s", info["row"])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    checkpoint = CHECKPOINT_PATH

    if SAMPLE_DIR is None:
        if not SAMPLE_KEY:
            raise ValueError("Set SAMPLE_DIR or SAMPLE_KEY to locate sample directory")
        sample_dir = DEFAULT_SAMPLE_ROOT / SAMPLE_KEY
    else:
        sample_dir = SAMPLE_DIR

    device = torch.device(DEVICE_STR)
    if device.type == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = torch.device("cpu")

    run_inference(checkpoint, sample_dir, device)


if __name__ == "__main__":
    main()
