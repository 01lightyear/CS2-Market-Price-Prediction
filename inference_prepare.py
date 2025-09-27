"""Prepare a single-window inference sample using the preprocessing pipeline."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from preprocess_csdata import (
    OptimizedCSMarketDataPreprocessor,
    SCALER_STATS_PATH,
)

# User-configurable inference timestamp (last history cycle start, must be Beijing time 0/4/8/12/16/20)
TARGET_HISTORY_END = datetime(2025, 8, 17, 16, 0, 0)
# Output directory for inference samples
OUTPUT_ROOT = Path("inference_inputs")

logger = logging.getLogger(__name__)


def _ensure_valid_target_hour(target: datetime, cycle_hours: int) -> None:
    valid_hours = {0, 4, 8, 12, 16, 20}
    if target.hour not in valid_hours or target.minute != 0 or target.second != 0:
        raise ValueError(
            "TARGET_HISTORY_END must be set to Beijing time 0/4/8/12/16/20 (hours only)"
        )
    if (24 % cycle_hours) != 0:
        raise ValueError("当前配置的 CYCLE_HOURS 无法均分 24 小时")


def _select_target_window(
    history_timestamps: List[List[str]],
    target_iso: str,
) -> int:
    for idx, stamps in enumerate(history_timestamps):
        if stamps and stamps[-1] == target_iso:
            return idx
    available = history_timestamps[-1][-1] if history_timestamps and history_timestamps[-1] else "<none>"
    raise RuntimeError(
        f"No window found for history_end={target_iso}, last window ends at {available}"
    )


def _normalise_with_saved_stats(
    preprocessor: OptimizedCSMarketDataPreprocessor,
    item_features: np.ndarray,
    market_features: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply log1p + standard scaling using scaler_stats.json."""
    # Force use of external scaler statistics
    original_mode = preprocessor.mode
    preprocessor.mode = "recent"
    preprocessor._cached_external_scaler_stats = None
    try:
        normalised_item, normalised_market, *_ = preprocessor.normalize_features(
            item_features,
            market_features,
            train_slice=(0, max(1, item_features.shape[0])),
        )
    finally:
        preprocessor.mode = original_mode
    return normalised_item, normalised_market


def _prepare_output_payload(
    item_features: np.ndarray,
    market_features: np.ndarray,
    labels: np.ndarray,
    delta_days: np.ndarray,
    history_timestamps: List[str],
    market_timestamps: List[str],
    quantile_taus: Tuple[float, ...],
    item_ids: List[str],
    item_names: List[str],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "sample.npz",
        item_features=item_features.astype(np.float32, copy=False),
        market_features=market_features.astype(np.float32, copy=False),
        labels=labels.astype(np.float32, copy=False),
        time_delta_days=delta_days.astype(np.float32, copy=False),
    )

    metadata: Dict[str, Any] = {
        "history_end": history_timestamps[-1],
        "history_start": history_timestamps[0],
        "history_timestamps": history_timestamps,
        "market_timestamps": market_timestamps,
        "quantile_taus": list(quantile_taus),
        "item_ids": item_ids,
        "item_names": item_names,
        "scaler_stats_path": str(SCALER_STATS_PATH.resolve()),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    logger.info("Generating inference sample with TARGET_HISTORY_END=%s", TARGET_HISTORY_END.isoformat())

    preprocessor = OptimizedCSMarketDataPreprocessor()
    _ensure_valid_target_hour(TARGET_HISTORY_END, preprocessor.CYCLE_HOURS)

    # Adjust time range to ensure history window and future labels are available
    history_span = (preprocessor.HISTORY_CYCLES - 1) * preprocessor.CYCLE_HOURS
    future_buffer = preprocessor.CYCLE_HOURS * (
        preprocessor.MAX_FUTURE_START_OFFSET_CYCLES + preprocessor.FUTURE_WINDOW_LENGTH
    )
    preprocessor.start_date = TARGET_HISTORY_END - timedelta(hours=history_span)
    preprocessor.end_date = TARGET_HISTORY_END + timedelta(hours=future_buffer)

    logger.info(
        "加载物品与市场数据，时间范围 [%s, %s]",
        preprocessor.start_date.isoformat(),
        preprocessor.end_date.isoformat(),
    )
    item_data = preprocessor.load_target_item_data()

    (
        item_features,
        market_features,
        labels,
        delta_days,
        history_timestamps,
        _history_start,
        market_timestamps,
    ) = preprocessor.create_joint_time_windows(item_data)

    if item_features.shape[0] == 0:
        raise RuntimeError("No valid windows generated in specified time range, check data or adjust TARGET_HISTORY_END")

    target_iso = TARGET_HISTORY_END.isoformat()
    window_idx = _select_target_window(history_timestamps, target_iso)

    normalised_item, normalised_market = _normalise_with_saved_stats(
        preprocessor,
        item_features,
        market_features,
    )

    sample_item = normalised_item[window_idx]
    sample_market = normalised_market[window_idx]
    sample_labels = labels[window_idx]
    sample_delta_days = delta_days[window_idx]
    sample_history = history_timestamps[window_idx]
    sample_market_ts = market_timestamps[window_idx]

    output_dir = OUTPUT_ROOT / TARGET_HISTORY_END.strftime("%Y%m%dT%H%M")
    _prepare_output_payload(
        sample_item,
        sample_market,
        sample_labels,
        sample_delta_days,
        sample_history,
        sample_market_ts,
        preprocessor.quantile_taus,
        preprocessor.target_item_ids,
        [name for _, name in preprocessor.target_items],
        output_dir,
    )

    logger.info("Inference sample saved to %s", output_dir.resolve())


if __name__ == "__main__":
    main()
