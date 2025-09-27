
"""
CS:GO Market Data Preprocessing Pipeline

Processes raw JSON market data into Hugging Face datasets for spatiotemporal transformer training.
Supports two modes: historical (2023-2024) and recent (2025).
training/outputs/checkpoint-120 中的模型用了2023.8.7-2024.12.1的数据先训base model 再用2025.4.1-2025.9.24的数据做了finetune
"""

# Normalization method constant retained for metadata compatibility
NORMALIZATION_METHOD = 'log1p_standard'

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Sequence
import logging
from datasets import Dataset, DatasetDict
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "hfdatasets"
DEFAULT_LOG_PATH = PROJECT_ROOT / "optimization.log"

# Dataset mode configuration
DATA_MODE = 'historical'  # Options: 'historical', 'recent'
HISTORICAL_DATE_RANGE = (datetime(2025, 3, 5, 0, 0, 0), datetime(2025, 9, 24, 0, 0, 0))
RECENT_DATE_RANGE = (datetime(2025, 3, 5, 0, 0, 0), datetime(2025, 9, 24, 0, 0, 0))
SCALER_STATS_PATH = PROJECT_ROOT / "scaler_stats.json"


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OptimizedCSMarketDataPreprocessor:
    def __init__(self, data_dir: str | Path | None = None, output_dir: str | Path | None = None):
        base_dir = PROJECT_ROOT
        resolved_data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        if not resolved_data_dir.is_absolute():
            resolved_data_dir = (base_dir / resolved_data_dir).resolve()
        resolved_output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
        if not resolved_output_dir.is_absolute():
            resolved_output_dir = (base_dir / resolved_output_dir).resolve()

        self.data_dir = resolved_data_dir
        self.output_dir = resolved_output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Mode configuration
        self.mode = DATA_MODE.lower()

        # Time constants
        self.CYCLE_HOURS = 4
        self.HISTORY_CYCLES = 270  # 45 days * 6 cycles/day
        self.FUTURE_WINDOW_LENGTH = 42  # 7 days * 6 cycles/day * 1 weeks coverage
        self.TARGET_HOUR = 16
        self.MIN_FUTURE_START_OFFSET_CYCLES = 37  # derived from 6d4h offset
        self.MAX_FUTURE_START_OFFSET_CYCLES = 48  # derived from 8d offset

        # Date range determines which slice of history we consume
        if self.mode == 'recent':
            self.start_date, self.end_date = RECENT_DATE_RANGE
        else:
            self.start_date, self.end_date = HISTORICAL_DATE_RANGE

        # Market indices use daily frequency for both historical and recent modes
        self.market_frequency = 'daily'

        # Black swan event period (Beijing Time: 2025.7.15 16:00 to 2025.7.25 16:00)
        # Convert to UTC: Beijing Time = UTC+8
        self.black_swan_start_utc = datetime(2025, 7, 15, 8, 0, 0)  # 16:00 Beijing = 8:00 UTC
        self.black_swan_end_utc = datetime(2025, 7, 20, 8, 0, 0)    # 16:00 Beijing = 8:00 UTC

        # Market index configuration (daily K-line with derived features)
        self.market_base_columns: Sequence[str] = ('o', 'c', 'h', 'l')
        self.derived_feature_columns: Sequence[str] = (
            'bollinger_bandwidth',
            'return_skewness',
            'return_kurtosis',
            'normalized_price_deviation',
        )
        self.market_features_per_index = len(self.market_base_columns) + len(self.derived_feature_columns)

        self.market_indices: List[str] = [
            "一代手套指数",
            "二代手套指数",
            "三代手套指数",
            "匕首指数",
            "伽马多普勒指数",
            "多普勒指数",
            "千战指数",
            "原皮指数",
            "手套指数",
            "探员指数",
            "收藏品指数",
            "百战指数",
            "租赁指数",
            "贴纸指数",
        ]

        self.market_index_configs = [
            {"name": name, "path": self.data_dir / f"{name}kline.json"}
            for name in self.market_indices
        ]
        self.market_feature_schema: List[str] = []

        # Cache for market indices (load once)
        self._market_indices_cache = None
        self._preprocessed_market_data = None
        self._cached_external_scaler_stats: Optional[Dict[str, np.ndarray]] = None

        self.target_items = self._load_target_items()
        self.target_item_ids = [item_id for item_id, _ in self.target_items]
        self.num_target_items = len(self.target_item_ids)

        # Unified quantile definitions for labels (no inc/dec split)
        # Must mirror training/config.py defaults unless overridden later in training metadata
        self.quantile_taus: Tuple[float, ...] = (0.10,  0.20, 0.80, 0.90)

        # Item feature engineering configuration
        self.base_item_feature_dim = 5  # OHLCV
        self.item_feature_dim = 9
        self.item_bollinger_window = 120  # 20 days of 4-hour cycles
        self.bollinger_std_multiplier = 2.0
        self.item_moment_window = 360  # 60 days of 4-hour cycles for skewness/kurtosis
        self.item_ema_window = 120
        self.item_atr_window = 84  # 14 days of 4-hour cycles
        self.item_warmup_cycles = max(
            self.item_bollinger_window,
            self.item_moment_window,
            self.item_ema_window,
            self.item_atr_window,
        )

        # Market indices operate on daily bars; reuse item horizons but convert from 4h cycles to days
        self.market_bollinger_window = max(1, self.item_bollinger_window // 6)
        self.market_moment_window = max(1, self.item_moment_window // 6)
        self.market_ema_window = max(1, self.item_ema_window // 6)
        self.market_atr_window = max(1, self.item_atr_window // 6)

        logger.info(
            "Initialized OptimizedCSMarketDataPreprocessor with %d target items",
            self.num_target_items,
        )

    def _load_target_items(self) -> List[Tuple[str, str]]:
        """Load target items from itemid.txt."""
        itemid_path = PROJECT_ROOT / "itemid.txt"
        if not itemid_path.exists():
            raise FileNotFoundError(f"Target item definition file not found: {itemid_path}")

        target_items: List[Tuple[str, str]] = []
        seen_ids: set[str] = set()

        with itemid_path.open('r', encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith('#'):
                    continue

                if ':' not in line:
                    logger.warning("Skipping malformed target item entry: %s", line)
                    continue

                item_id, _, item_name = line.partition(':')
                item_id = item_id.strip()
                item_name = item_name.strip() or item_id

                if not item_id:
                    logger.warning("Encountered empty item id in target list; skipping")
                    continue

                if item_id in seen_ids:
                    logger.warning("Duplicate item id %s in target list; keeping first occurrence", item_id)
                    continue

                seen_ids.add(item_id)
                target_items.append((item_id, item_name))

        if not target_items:
            raise ValueError("No target items found in itemid.txt")

        return target_items

    def load_json_data(self, file_path: Path) -> List[Dict]:
        """Load JSON data from file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return []

    def _build_item_file_map(self) -> Dict[str, Path]:
        """Create mapping from item_id to data file path."""
        file_map: Dict[str, Path] = {}

        for file_path in self.data_dir.glob("*.json"):
            stem = file_path.stem
            if not stem:
                continue

            prefix = stem.split('_', 1)[0]
            if not prefix.isdigit():
                continue

            if prefix in file_map:
                logger.debug("Duplicate data file detected for item %s; keeping first occurrence", prefix)
                continue

            file_map[prefix] = file_path

        return file_map

    def load_target_item_data(self) -> Dict[str, pd.DataFrame]:
        """Load dataframes for all target items."""
        file_map = self._build_item_file_map()
        item_data: Dict[str, pd.DataFrame] = {}
        missing_items: List[Tuple[str, str]] = []

        for item_id, item_name in self.target_items:
            file_path = file_map.get(item_id)
            if file_path is None:
                missing_items.append((item_id, item_name))
                continue

            df = self.load_item_data(file_path)
            if df.empty:
                logger.warning("No usable data found for item %s (%s)", item_id, item_name)
                missing_items.append((item_id, item_name))
                continue

            item_data[item_id] = df

        if missing_items:
            missing_str = ", ".join(f"{item_id}:{name}" for item_id, name in missing_items)
            raise RuntimeError(f"Missing data for target items: {missing_str}")

        return item_data

    def load_market_indices(self) -> Dict[str, pd.DataFrame]:
        """Load all market index data."""
        if self._market_indices_cache is None:
            indices_data = {}
            for config in self.market_index_configs:
                index_name = config['name']
                file_path = config['path']

                if not file_path.exists():
                    raise FileNotFoundError(f"市场指数文件缺失: {file_path}")

                data = self.load_json_data(file_path)
                if not data:
                    raise ValueError(f"市场指数文件 {file_path} 内容为空")

                df = pd.DataFrame(data)
                required_cols = {'t', 'o', 'c', 'h', 'l'}
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    raise ValueError(f"市场指数文件 {file_path} 缺少必要字段 {missing_cols}")

                df = df[['t', 'o', 'c', 'h', 'l']].copy()
                df['t'] = pd.to_numeric(df['t'], errors='coerce')
                df['timestamp'] = pd.to_datetime(df['t'], unit='ms', errors='coerce')
                df.dropna(subset=['timestamp'], inplace=True)

                for col in ('o', 'c', 'h', 'l'):
                    df[col] = pd.to_numeric(df[col], errors='coerce')

                df.set_index('timestamp', inplace=True)
                df = df[~df.index.duplicated(keep='last')]
                df.sort_index(inplace=True)

                if df.empty:
                    raise ValueError(f"市场指数 {index_name} 在指定时间范围内无有效数据")

                indices_data[index_name] = df[list(self.market_base_columns)]
                logger.info("Loaded %s: %d records", index_name, len(df))

            self._market_indices_cache = indices_data
            self._preprocess_market_indices()

        return self._market_indices_cache

    def _preprocess_market_indices(self):
        """Preprocess market indices data for fast lookup."""
        if self._preprocessed_market_data is None:
            self._preprocessed_market_data = {}
            feature_schema: List[str] = []

            for index_name, index_df in self._market_indices_cache.items():
                feature_order = list(self.market_base_columns) + list(self.derived_feature_columns)

                enhanced = self._compute_enhanced_ohlc_features(
                    index_df,
                    self.market_base_columns,
                    bollinger_window=self.market_bollinger_window,
                    moment_window=self.market_moment_window,
                    ema_window=self.market_ema_window,
                    atr_window=self.market_atr_window,
                )
                enhanced = enhanced[feature_order]

                timestamps = enhanced.index.to_numpy(dtype='datetime64[ns]')
                timestamp_ns = timestamps.astype('int64')
                feature_matrix = enhanced.to_numpy(dtype=np.float32, copy=True)

                self._preprocessed_market_data[index_name] = {
                    'timestamps': timestamps,
                    'timestamp_ns': timestamp_ns,
                    'features': feature_matrix,
                    'feature_names': feature_order,
                }

                feature_schema.extend(f"{index_name}:{feat}" for feat in feature_order)

            self.market_feature_schema = feature_schema
            logger.info(
                "Preprocessed market indices data (%d indices, %d features/日)",
                len(self._preprocessed_market_data),
                self.market_features_per_index,
            )

    def _compute_enhanced_ohlc_features(
        self,
        df: pd.DataFrame,
        base_columns: Sequence[str],
        *,
        bollinger_window: int,
        moment_window: int,
        ema_window: int,
        atr_window: int,
    ) -> pd.DataFrame:
        """Augment OHLC data with technical features."""

        required_columns = {'o', 'c', 'h', 'l'}
        missing_required = [col for col in required_columns if col not in df.columns]
        if missing_required:
            raise ValueError(f"缺少必要字段: {missing_required}")

        ordered_base = list(base_columns)
        cleaned = df[ordered_base].copy()
        for col in ordered_base:
            if col not in cleaned.columns:
                cleaned[col] = 0.0
        cleaned = cleaned[~cleaned.index.duplicated(keep='last')]
        cleaned.sort_index(inplace=True)

        for col in ('o', 'c', 'h', 'l'):
            cleaned[col] = cleaned[col].astype(np.float64)

        close_series = cleaned['c']
        high_series = cleaned['h']
        low_series = cleaned['l']

        rolling_mean = close_series.rolling(
            window=bollinger_window,
            min_periods=bollinger_window,
        ).mean()
        rolling_std = close_series.rolling(
            window=bollinger_window,
            min_periods=bollinger_window,
        ).std()
        upper_band = rolling_mean + self.bollinger_std_multiplier * rolling_std
        lower_band = rolling_mean - self.bollinger_std_multiplier * rolling_std
        bollinger_bandwidth = (upper_band - lower_band) / rolling_mean
        bollinger_bandwidth = bollinger_bandwidth.replace([np.inf, -np.inf], np.nan)
        cleaned['bollinger_bandwidth'] = bollinger_bandwidth

        log_returns = np.log(close_series / close_series.shift(1))
        cleaned['return_skewness'] = log_returns.rolling(
            window=moment_window,
            min_periods=moment_window,
        ).skew()
        cleaned['return_kurtosis'] = log_returns.rolling(
            window=moment_window,
            min_periods=moment_window,
        ).kurt()

        ema_values = np.full(close_series.shape, np.nan, dtype=np.float64)
        close_np = close_series.to_numpy(dtype=np.float64, copy=True)
        alpha_ema = 2.0 / (ema_window + 1)
        for idx, price in enumerate(close_np):
            if not np.isfinite(price):
                continue
            if idx == ema_window - 1:
                window_slice = close_np[idx - ema_window + 1 : idx + 1]
                if np.all(np.isfinite(window_slice)):
                    ema_values[idx] = float(window_slice.mean())
            elif idx >= ema_window:
                prev = ema_values[idx - 1]
                if np.isfinite(prev):
                    ema_values[idx] = alpha_ema * price + (1.0 - alpha_ema) * prev

        ema_series = pd.Series(ema_values, index=cleaned.index, dtype=np.float64)

        prev_close_series = close_series.shift(1)
        true_range = pd.concat(
            [
                (high_series - low_series),
                (high_series - prev_close_series).abs(),
                (low_series - prev_close_series).abs(),
            ],
            axis=1,
        ).max(axis=1)

        atr_values = np.full(true_range.shape, np.nan, dtype=np.float64)
        true_range_np = true_range.to_numpy(dtype=np.float64, copy=True)
        for idx, tr_val in enumerate(true_range_np):
            if not np.isfinite(tr_val):
                continue
            if idx == atr_window - 1:
                window_slice = true_range_np[idx - atr_window + 1 : idx + 1]
                if np.all(np.isfinite(window_slice)):
                    atr_values[idx] = float(window_slice.mean())
            elif idx >= atr_window:
                prev = atr_values[idx - 1]
                if np.isfinite(prev):
                    atr_values[idx] = ((prev * (atr_window - 1)) + tr_val) / atr_window

        atr_series = pd.Series(atr_values, index=cleaned.index, dtype=np.float64)
        atr_series = atr_series.where(atr_series > 0.0, np.nan)

        normalized_price_deviation = (close_series - ema_series) / atr_series
        normalized_price_deviation = normalized_price_deviation.replace([np.inf, -np.inf], np.nan)
        cleaned['normalized_price_deviation'] = normalized_price_deviation.astype(np.float64)

        return cleaned
    def _get_external_scaler_stats(self) -> Optional[Dict[str, np.ndarray]]:
        if self._cached_external_scaler_stats is not None:
            return self._cached_external_scaler_stats

        if not SCALER_STATS_PATH.exists():
            logger.warning("Scaler stats file not found at %s; falling back to data-driven normalization", SCALER_STATS_PATH)
            return None

        with SCALER_STATS_PATH.open('r', encoding='utf-8') as f:
            stats = json.load(f)

        try:
            item_means = np.asarray(stats['item_feature_means'], dtype=np.float64)
            item_stds = np.asarray(stats['item_feature_stds'], dtype=np.float64)
            market_means = np.asarray(stats['market_feature_means'], dtype=np.float64)
            market_stds = np.asarray(stats['market_feature_stds'], dtype=np.float64)
        except KeyError as exc:
            logger.error("Scaler stats file missing key: %s", exc)
            return None

        self._cached_external_scaler_stats = {
            'item_feature_means': item_means,
            'item_feature_stds': item_stds,
            'market_feature_means': market_means,
            'market_feature_stds': market_stds,
        }
        logger.info("Loaded external scaler stats from %s", SCALER_STATS_PATH)
        return self._cached_external_scaler_stats

    def _is_future_window_in_black_swan_period(self, future_start_timestamp: pd.Timestamp, future_end_timestamp: pd.Timestamp) -> bool:
        """Check if future window overlaps with black swan event period."""
        # Convert pandas Timestamp to datetime for comparison
        future_start_dt = future_start_timestamp.to_pydatetime()
        future_end_dt = future_end_timestamp.to_pydatetime()

        # Check if there's any overlap between future window and black swan period
        # Using the logic: two intervals [A,B] and [C,D] overlap if A <= D and C <= B
        overlap_start = max(future_start_dt, self.black_swan_start_utc)
        overlap_end = min(future_end_dt, self.black_swan_end_utc)

        # If overlap_start < overlap_end, there's an overlap
        return overlap_start < overlap_end

    def load_item_data(self, item_file: Path) -> pd.DataFrame:
        """Load and preprocess item data."""
        data = self.load_json_data(item_file)
        if not data:
            return pd.DataFrame()

        # Convert to DataFrame
        df = pd.DataFrame(data)
        df['datetime'] = pd.to_datetime(df['t'], unit='ms')
        df.set_index('datetime', inplace=True)

        # Include warmup history so rolling indicators at start_date are valid
        warmup_start = self.start_date - timedelta(hours=self.CYCLE_HOURS * self.item_warmup_cycles)
        mask = (df.index >= warmup_start) & (df.index <= self.end_date)
        df = df[mask]

        return df

    def get_daily_market_indices(
        self,
        window_start_timestamp: datetime,
    ) -> tuple[np.ndarray, list[pd.Timestamp]]:
        """Get daily market indices for a 45-day horizon."""
        start_dt = window_start_timestamp.to_pydatetime() if isinstance(window_start_timestamp, pd.Timestamp) else window_start_timestamp
        start_hour = start_dt.hour
        day_shift = -1 if start_hour in (0, 4, 8) else 0
        target_hour = 16

        market_features: List[np.ndarray] = []
        market_timestamps: List[pd.Timestamp] = []
        base_date = start_dt.date()
        zero_vector = np.zeros(self.market_features_per_index, dtype=np.float32)
        num_indices = len(self.market_indices)

        for day_offset in range(45):
            current_date = base_date + timedelta(days=day_offset)
            target_date = current_date + timedelta(days=day_shift)
            target_datetime = datetime(target_date.year, target_date.month, target_date.day, target_hour, 0, 0)

            target_ts = pd.Timestamp(target_datetime)
            market_timestamps.append(target_ts)
            target_ns = np.int64(target_ts.value)

            per_index_vectors: List[np.ndarray] = []
            for config in self.market_index_configs:
                index_name = config['name']
                preprocessed = self._preprocessed_market_data.get(index_name)
                if not preprocessed:
                    per_index_vectors.append(zero_vector.copy())
                    continue

                timestamp_ns = preprocessed['timestamp_ns']
                feature_matrix = preprocessed['features']
                if feature_matrix.size == 0:
                    per_index_vectors.append(zero_vector.copy())
                    continue

                insert_pos = np.searchsorted(timestamp_ns, target_ns, side='left')
                if insert_pos == 0:
                    idx = 0
                elif insert_pos == len(timestamp_ns):
                    idx = len(timestamp_ns) - 1
                else:
                    prev_idx = insert_pos - 1
                    next_idx = insert_pos
                    prev_ns = timestamp_ns[prev_idx]
                    next_ns = timestamp_ns[next_idx]
                    if abs(target_ns - prev_ns) <= abs(target_ns - next_ns):
                        idx = prev_idx
                    else:
                        idx = next_idx

                feature_vec = feature_matrix[idx]
                per_index_vectors.append(feature_vec.astype(np.float32, copy=False))

            if per_index_vectors:
                day_matrix = np.stack(per_index_vectors, axis=0)
            else:
                day_matrix = np.zeros((num_indices, self.market_features_per_index), dtype=np.float32)

            market_features.append(day_matrix.astype(np.float32, copy=False))

        daily_array = np.stack(market_features, axis=0).astype(np.float32, copy=False)

        return daily_array, market_timestamps

    def _compute_future_start_offset_cycles(self, timestamp: pd.Timestamp) -> int:
        """Determine future start offset in cycles based on closing time."""
        close_hour = (timestamp.hour + self.CYCLE_HOURS) % 24
        if close_hour == 0:
            close_hour = 24

        if close_hour < self.TARGET_HOUR:
            hours_until_target = self.TARGET_HOUR - close_hour
            offset_hours = hours_until_target + 6 * 24
        else:
            hours_until_target = (24 - close_hour) + self.TARGET_HOUR
            offset_hours = hours_until_target + 7 * 24

        return offset_hours // self.CYCLE_HOURS

    def create_joint_time_windows(
        self,
        item_data: Dict[str, pd.DataFrame],
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        List[List[str]],
        List[str],
        List[List[str]],
    ]:
        """Create synchronized time windows spanning all target items."""
        empty_item_features = np.empty(
            (0, self.HISTORY_CYCLES, self.num_target_items, self.item_feature_dim),
            dtype=np.float32,
        )
        market_sequence_length = 45
        market_feature_shape = (
            market_sequence_length,
            len(self.market_indices),
            self.market_features_per_index,
        )
        empty_market_features = np.empty((0,) + market_feature_shape, dtype=np.float32)
        target_dim = self.num_target_items * (len(self.quantile_taus))
        empty_labels = np.empty((0, target_dim), dtype=np.float32)
        empty_time_deltas = np.empty((0, self.HISTORY_CYCLES, market_sequence_length), dtype=np.float32)

        if not item_data:
            logger.warning("No item data provided for joint window creation")
            return empty_item_features, empty_market_features, empty_labels, empty_time_deltas, [], [], []

        # Ensure market indices are loaded and preprocessed
        self.load_market_indices()

        item_base_columns = ['o', 'c', 'h', 'l', 'v']
        feature_order = item_base_columns + list(self.derived_feature_columns)
        aligned_frames: Dict[str, pd.DataFrame] = {}
        common_index: Optional[pd.DatetimeIndex] = None

        for item_id in self.target_item_ids:
            df = item_data.get(item_id)
            if df is None or df.empty:
                logger.warning("Item %s is missing or empty after loading; aborting joint window creation", item_id)
                return empty_item_features, empty_market_features, empty_labels, empty_time_deltas, [], [], []

            try:
                enhanced = self._compute_enhanced_ohlc_features(
                    df,
                    item_base_columns,
                    bollinger_window=self.item_bollinger_window,
                    moment_window=self.item_moment_window,
                    ema_window=self.item_ema_window,
                    atr_window=self.item_atr_window,
                )
            except ValueError as exc:
                logger.error("Item %s 缺少必要字段: %s", item_id, exc)
                return empty_item_features, empty_market_features, empty_labels, empty_time_deltas, [], [], []

            trimmed = enhanced.loc[self.start_date : self.end_date, feature_order]
            if trimmed.empty:
                logger.warning("Item %s 没有在目标区间内的有效数据", item_id)
                return empty_item_features, empty_market_features, empty_labels, empty_time_deltas, [], [], []

            aligned_frames[item_id] = trimmed

            if common_index is None:
                common_index = aligned_frames[item_id].index
            else:
                common_index = common_index.intersection(aligned_frames[item_id].index)

        if common_index is None or len(common_index) == 0:
            logger.warning("No common timestamps found across target items")
            return empty_item_features, empty_market_features, empty_labels, empty_time_deltas, [], [], []

        common_index = common_index.sort_values()
        minimum_required_length = (
            self.HISTORY_CYCLES + self.MIN_FUTURE_START_OFFSET_CYCLES + self.FUTURE_WINDOW_LENGTH
        )

        if len(common_index) < minimum_required_length:
            logger.warning(
                "Common timeline length %d is shorter than required minimum %d",
                len(common_index),
                minimum_required_length,
            )
            return empty_item_features, empty_market_features, empty_labels, empty_time_deltas, [], [], []

        for item_id in self.target_item_ids:
            aligned_frames[item_id] = aligned_frames[item_id].loc[common_index]

        feature_arrays: Dict[str, np.ndarray] = {}
        close_arrays: Dict[str, np.ndarray] = {}
        for item_id in self.target_item_ids:
            aligned = aligned_frames[item_id]
            feature_arrays[item_id] = aligned.to_numpy(dtype=np.float32, copy=True)
            close_arrays[item_id] = aligned['c'].to_numpy(dtype=np.float32, copy=True)

        common_timestamps: List[pd.Timestamp] = list(common_index)

        num_timestamps = len(common_timestamps)
        max_window_start = num_timestamps - (
            self.HISTORY_CYCLES + self.MIN_FUTURE_START_OFFSET_CYCLES + self.FUTURE_WINDOW_LENGTH
        )

        if max_window_start < 0:
            logger.warning("Not enough timestamps (%d) to create a single training window", num_timestamps)
            return empty_item_features, empty_market_features, empty_labels, empty_time_deltas, [], [], []

        item_features_list: List[np.ndarray] = []
        market_features_list: List[np.ndarray] = []
        labels_list: List[np.ndarray] = []
        history_timestamps_list: List[List[str]] = []
        history_start_list: List[str] = []
        market_timestamps_list: List[List[str]] = []
        time_delta_days_list: List[np.ndarray] = []
        black_swan_filtered_count = 0  # Count of windows filtered due to black swan period

        for window_start in range(0, max_window_start + 1):
            window_end = window_start + self.HISTORY_CYCLES
            history_timestamps = common_timestamps[window_start:window_end]

            future_offset = self._compute_future_start_offset_cycles(history_timestamps[-1])
            label_start = window_end + future_offset
            label_end = label_start + self.FUTURE_WINDOW_LENGTH

            if label_end > num_timestamps:
                continue

            # Check if future window overlaps with black swan period
            future_start_timestamp = common_timestamps[label_start]
            future_end_timestamp = common_timestamps[label_end - 1]  # -1 because label_end is exclusive

            if self._is_future_window_in_black_swan_period(future_start_timestamp, future_end_timestamp):
                black_swan_filtered_count += 1
                continue

            per_item_histories = [
                feature_arrays[item_id][window_start:window_end]
                for item_id in self.target_item_ids
            ]
            # Keep item features as (seq_len, num_items, feature_per_item)
            item_features = np.stack(per_item_histories, axis=1)  # (seq_len, num_items, feature_per_item)

            window_start_timestamp = history_timestamps[0]
            market_features, market_target_timestamps = self.get_daily_market_indices(window_start_timestamp)

            if not np.all(np.isfinite(item_features)) or not np.all(np.isfinite(market_features)):
                logger.debug("Skipping window %d due to non-finite feature values", window_start)
                continue

            history_np = np.array(history_timestamps, dtype='datetime64[ns]')
            market_np = np.array(market_target_timestamps, dtype='datetime64[ns]')
            delta_days = (history_np[:, None] - market_np[None, :]) / np.timedelta64(1, 'D')

            labels_quantiles_per_item: List[List[float]] = []
            for item_id in self.target_item_ids:
                # Use explicit copies to prevent array reference issues
                reference_price = float(close_arrays[item_id][window_end - 1])
                future_prices = close_arrays[item_id][label_start:label_end].copy()
                if reference_price > 0 and future_prices.size > 0:
                    valid_mask = np.isfinite(future_prices) & (future_prices > 0)
                    valid_future = future_prices[valid_mask]
                    if valid_future.size > 0:
                        q_values: List[float] = []
                        for tau in self.quantile_taus:
                            q = float(np.percentile(valid_future, 100.0 * tau))
                            change = (q - reference_price) / reference_price
                            q_values.append(float(change))
                        labels_quantiles_per_item.append(q_values)
                    else:
                        labels_quantiles_per_item.append([0.0] * len(self.quantile_taus))
                else:
                    labels_quantiles_per_item.append([0.0] * len(self.quantile_taus))

            # Per-item block layout: [q(τ1), q(τ2), ..., q(τM)] then next item
            label_vector = np.zeros(
                self.num_target_items * (len(self.quantile_taus)),
                dtype=np.float32,
            )
            for i in range(self.num_target_items):
                start = i * len(self.quantile_taus)
                q_block = np.array(labels_quantiles_per_item[i], dtype=np.float32)
                label_vector[start : start + len(self.quantile_taus)] = q_block

            item_features_list.append(item_features.astype(np.float32, copy=False))
            market_features_list.append(market_features.astype(np.float32, copy=False))
            labels_list.append(label_vector)
            history_timestamps_list.append([ts.isoformat() for ts in history_timestamps])
            history_start_list.append(history_timestamps[0].isoformat())
            market_timestamps_list.append([ts.isoformat() for ts in market_target_timestamps])
            time_delta_days_list.append(delta_days.astype(np.float32))

        # Use manual array construction instead of np.stack to avoid data corruption
        num_windows = len(item_features_list)
        if num_windows > 0:
            item_features_array = np.zeros((num_windows,) + item_features_list[0].shape, dtype=np.float32)
            market_features_array = np.zeros((num_windows,) + market_features_list[0].shape, dtype=np.float32)
            labels_array = np.zeros((num_windows,) + labels_list[0].shape, dtype=np.float32)
            time_delta_days_array = np.zeros((num_windows,) + time_delta_days_list[0].shape, dtype=np.float32)

            for i in range(num_windows):
                item_features_array[i] = item_features_list[i].copy()
                market_features_array[i] = market_features_list[i].copy()
                labels_array[i] = labels_list[i].copy()
                time_delta_days_array[i] = time_delta_days_list[i].copy()
        else:
            item_features_array = np.empty(
                (0, self.HISTORY_CYCLES, self.num_target_items, self.item_feature_dim),
                dtype=np.float32,
            )
            market_features_array = np.empty((0, 45, len(self.market_indices), self.market_features_per_index), dtype=np.float32)
            labels_array = np.empty((0, self.num_target_items * len(self.quantile_taus)), dtype=np.float32)
            time_delta_days_array = np.empty((0, self.HISTORY_CYCLES, 45), dtype=np.float32)

        if not item_features_list:
            logger.warning("No valid windows were generated for the joint dataset")
            return empty_item_features, empty_market_features, empty_labels, empty_time_deltas, [], [], []

        # Log black swan filtering statistics
        if black_swan_filtered_count > 0:
            logger.info(
                "Filtered out %d windows due to overlap with black swan event period (%s to %s)",
                black_swan_filtered_count,
                self.black_swan_start_utc.strftime('%Y-%m-%d %H:%M:%S UTC'),
                self.black_swan_end_utc.strftime('%Y-%m-%d %H:%M:%S UTC')
            )
        else:
            logger.debug("No windows filtered due to black swan event period")

        return (
            item_features_array,
            market_features_array,
            labels_array,
            time_delta_days_array,
            history_timestamps_list,
            history_start_list,
            market_timestamps_list,
        )

    def normalize_features(
        self,
        item_features: np.ndarray,
        market_features: np.ndarray,
        train_slice: slice | Tuple[int, int] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply log1p + standard scaling; fit statistics on training slice."""
        if item_features.size == 0 or market_features.size == 0:
            return item_features, market_features, np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.float32)

        num_samples = item_features.shape[0]

        use_external_stats = (
            self.mode == 'recent'
            and NORMALIZATION_METHOD == 'log1p_standard'
        )
        external_stats = None
        if use_external_stats:
            external_stats = self._get_external_scaler_stats()
            if external_stats is None:
                use_external_stats = False

        if train_slice is None:
            train_start, train_end = 0, num_samples
        elif isinstance(train_slice, slice):
            train_start = train_slice.start or 0
            train_end = train_slice.stop if train_slice.stop is not None else num_samples
        else:
            train_start, train_end = train_slice

        train_start = max(0, train_start)
        train_end = min(num_samples, train_end)
        if train_end <= train_start:
            train_start, train_end = 0, num_samples

        # Extract training data for fitting normalization
        train_item_features = item_features[train_start:train_end]
        train_market_features = market_features[train_start:train_end]

        num_item_features = item_features.shape[2] * item_features.shape[3]
        num_market_indices = market_features.shape[2]
        features_per_index = market_features.shape[3]
        num_market_features = num_market_indices * features_per_index
        base_dims = self.base_item_feature_dim * self.num_target_items
        derived_dims = num_item_features - base_dims
        std_floor = 1e-8

        if use_external_stats:
            item_means = external_stats['item_feature_means']
            item_stds = external_stats['item_feature_stds']
            market_means = external_stats['market_feature_means']
            market_stds = external_stats['market_feature_stds']

            if len(item_means) != num_item_features or len(item_stds) != num_item_features:
                logger.error(
                    "External scaler stats length mismatch for item features (expected %d, got %d)",
                    num_item_features,
                    len(item_means),
                )
                raise ValueError("External scaler stats do not match item feature dimensionality")

            if len(market_means) != num_market_features or len(market_stds) != num_market_features:
                logger.error(
                    "External scaler stats length mismatch for market features (expected %d, got %d)",
                    num_market_features,
                    len(market_means),
                )
                raise ValueError("External scaler stats do not match market feature dimensionality")

            item_stds = np.where(item_stds < std_floor, 1.0, item_stds)
            market_stds = np.where(market_stds < std_floor, 1.0, market_stds)

            item_flat = item_features.reshape(-1, num_item_features).astype(np.float64)

            base_item = item_flat[:, :base_dims]
            derived_item = item_flat[:, base_dims:] if derived_dims > 0 else None

            clipped_base = np.clip(base_item, a_min=-0.999999, a_max=None)
            log_base = np.log1p(clipped_base)
            if derived_item is not None:
                transformed_item = np.concatenate([log_base, derived_item], axis=1)
            else:
                transformed_item = log_base

            normalized_item_flat = (transformed_item - item_means) / item_stds
            normalized_item_features = normalized_item_flat.reshape(item_features.shape)

            market_means_matrix = market_means.reshape(num_market_indices, features_per_index)
            market_stds_matrix = market_stds.reshape(num_market_indices, features_per_index)
            normalized_market = (
                market_features - market_means_matrix[None, None, :, :]
            ) / market_stds_matrix[None, None, :, :]
            normalized_market_features = normalized_market.astype(np.float32, copy=False)

            item_means = item_means.astype(np.float32)
            item_stds = item_stds.astype(np.float32)
            market_means = market_means_matrix.reshape(-1).astype(np.float32)
            market_stds = market_stds_matrix.reshape(-1).astype(np.float32)
        else:
            train_item_flat = train_item_features.reshape(-1, num_item_features).astype(np.float64)
            all_item_flat = item_features.reshape(-1, num_item_features).astype(np.float64)

            train_base = train_item_flat[:, :base_dims]
            train_derived = train_item_flat[:, base_dims:] if derived_dims > 0 else None
            clipped_train_base = np.clip(train_base, a_min=-0.999999, a_max=None)
            log_train_base = np.log1p(clipped_train_base)
            if train_derived is not None:
                transformed_train_item = np.concatenate([log_train_base, train_derived], axis=1)
            else:
                transformed_train_item = log_train_base

            train_item_mean = transformed_train_item.mean(axis=0)
            train_item_std = transformed_train_item.std(axis=0)
            train_item_std = np.where(train_item_std < std_floor, 1.0, train_item_std)

            all_base = all_item_flat[:, :base_dims]
            all_derived = all_item_flat[:, base_dims:] if derived_dims > 0 else None
            clipped_all_base = np.clip(all_base, a_min=-0.999999, a_max=None)
            log_all_base = np.log1p(clipped_all_base)
            if all_derived is not None:
                transformed_all_item = np.concatenate([log_all_base, all_derived], axis=1)
            else:
                transformed_all_item = log_all_base

            normalized_item_flat = (transformed_all_item - train_item_mean) / train_item_std
            normalized_item_features = normalized_item_flat.reshape(item_features.shape)

            train_market_matrix = train_market_features.reshape(-1, num_market_indices, features_per_index).astype(np.float64)
            all_market_matrix = market_features.reshape(-1, num_market_indices, features_per_index).astype(np.float64)

            train_market_mean = train_market_matrix.mean(axis=0)
            train_market_std = train_market_matrix.std(axis=0)
            train_market_std = np.where(train_market_std < std_floor, 1.0, train_market_std)

            normalized_market = (
                all_market_matrix - train_market_mean[None, :, :]
            ) / train_market_std[None, :, :]
            normalized_market_features = normalized_market.reshape(market_features.shape).astype(np.float32, copy=False)

            item_means = train_item_mean.astype(np.float32)
            item_stds = train_item_std.astype(np.float32)
            market_means = train_market_mean.reshape(-1).astype(np.float32)
            market_stds = train_market_std.reshape(-1).astype(np.float32)

        return normalized_item_features, normalized_market_features, item_means, item_stds, market_means, market_stds

    def _compute_split_counts(self, num_samples: int) -> Tuple[int, int, int]:
        """Compute temporal split sizes respecting an 8:1:1 ratio."""
        if num_samples == 0:
            return 0, 0, 0

        base = num_samples // 10
        remainder = num_samples % 10

        train_count = base * 8
        val_count = base
        test_count = base

        for i in range(remainder):
            if i < 8:
                train_count += 1
            elif i == 8:
                val_count += 1
            else:
                test_count += 1

        if num_samples >= 2 and val_count == 0:
            if train_count > 1:
                train_count -= 1
                val_count = 1
            elif test_count > 0:
                test_count -= 1
                val_count = 1

        if num_samples >= 3 and test_count == 0:
            if train_count > 1:
                train_count -= 1
                test_count = 1
            elif val_count > 1:
                val_count -= 1
                test_count = 1

        return train_count, val_count, test_count

    def process_all_items(self):
        """Create the joint dataset covering all target items."""

        try:
            item_data = self.load_target_item_data()
        except Exception as exc:
            logger.error("Failed to load target item data: %s", exc)
            return

        (
            item_features,
            market_features,
            labels,
            time_delta_days,
            history_timestamps,
            history_start_ts,
            market_timestamps,
        ) = self.create_joint_time_windows(item_data)
        if item_features.shape[0] == 0:
            logger.error("Joint preprocessing produced no training windows; aborting save step")
            return

        num_samples = item_features.shape[0]
        train_count, val_count, test_count = self._compute_split_counts(num_samples)
        train_slice = slice(0, train_count if train_count > 0 else num_samples)

        normalized_item_features, normalized_market_features, item_means, item_stds, market_means, market_stds = self.normalize_features(
            item_features, market_features, train_slice=train_slice
        )
        labels_array = labels.astype(np.float32, copy=False)
        time_delta_days_array = time_delta_days.astype(np.float32, copy=False)

        item_features_list = normalized_item_features.astype(np.float32).tolist()
        market_features_list = normalized_market_features.astype(np.float32).tolist()
        labels_list = labels_array.tolist()
        time_delta_days_list = time_delta_days_array.tolist()

        dataset = Dataset.from_dict({
            'item_features': item_features_list,
            'market_features': market_features_list,
            'labels': labels_list,
            'history_timestamps': history_timestamps,
            'history_start_timestamp': history_start_ts,
            'market_timestamps': market_timestamps,
            'time_delta_days': time_delta_days_list,
        })

        train_end = train_count
        val_end = train_end + val_count

        dataset_dict = DatasetDict({
            'train': dataset.select(list(range(0, train_end))),
            'validation': dataset.select(list(range(train_end, val_end))) if val_count > 0 else dataset.select([]),
            'test': dataset.select(list(range(val_end, num_samples))) if test_count > 0 else dataset.select([])
        })

        logger.info(
            "Created joint dataset: %d train, %d val, %d test samples",
            len(dataset_dict['train']),
            len(dataset_dict['validation']),
            len(dataset_dict['test']),
        )

        joint_output_dir = self.output_dir / "joint_44_items"
        joint_output_dir.mkdir(parents=True, exist_ok=True)

        dataset_dict.save_to_disk(str(joint_output_dir))

        scaler_stats = {
            'item_feature_means': [float(x) for x in item_means],
            'item_feature_stds': [float(x) for x in item_stds],
            'market_feature_means': [float(x) for x in market_means],
            'market_feature_stds': [float(x) for x in market_stds],
        }

        scaler_path = joint_output_dir / "scaler_stats.json"
        with scaler_path.open('w', encoding='utf-8') as f:
            json.dump(scaler_stats, f, ensure_ascii=False)

        metadata = {
            'target_items': [
                {'item_id': item_id, 'name': item_name}
                for item_id, item_name in self.target_items
            ],
            'num_items': self.num_target_items,
            'sequence_length': self.HISTORY_CYCLES,
            'item_feature_dim': normalized_item_features.shape[-1],
            'market_feature_dim': normalized_market_features.shape[-1],
            'market_features_per_index': self.market_features_per_index,
            'market_num_indices': len(self.market_indices),
            'market_feature_schema': self.market_feature_schema,
            'time_delta_shape': list(time_delta_days_array.shape[1:]),
            'target_dim': labels_array.shape[-1],
            'quantile_taus': list(self.quantile_taus),
            'market_indices': self.market_indices,
            'market_sequence_length': normalized_market_features.shape[1],
            'market_frequency': self.market_frequency,
            'num_samples': num_samples,
            'normalization_info': {
                'method': NORMALIZATION_METHOD,
                'description': f'Item features ({normalized_item_features.shape[-1]} dims) and market features ({normalized_market_features.shape[-1]} dims) normalized separately using {NORMALIZATION_METHOD} method',
                'num_item_normalization_params': len(item_means),
                'num_market_normalization_params': len(market_means)
            }
        }

        metadata_path = joint_output_dir / "metadata.json"
        with metadata_path.open('w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info("Joint preprocessing artifacts saved to %s", joint_output_dir)


def main():
    """Main function."""
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(str(DEFAULT_LOG_PATH)),
            logging.StreamHandler()
        ]
    )

    preprocessor = OptimizedCSMarketDataPreprocessor()

    # Process all items
    preprocessor.process_all_items()

    logger.info("Optimized preprocessing completed successfully!")


if __name__ == "__main__":
    main()
