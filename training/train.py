import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_from_disk
from sklearn.metrics import mean_absolute_error, mean_squared_error
from transformers import Trainer, TrainingArguments, set_seed

from config import DEFAULT_CONFIG, TrainingConfig
from modeling import (
    MoEFeedForward,
    SpatioTemporalTransformerConfig,
    SpatioTemporalTransformer,
)


logger = logging.getLogger(__name__)

def _configure_precision_and_kernels(logger) -> bool:
    """Enable bf16 mixed precision and Flash/SDPA kernels if supported."""
    use_bf16 = False
    if torch.cuda.is_available():
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            use_bf16 = True
            logger.info("bf16 is supported by this GPU. Enabling bf16 mixed precision.")
        else:
            logger.warning("bf16 is NOT supported on this GPU. You can consider fp16 as a fallback.")

        try:
            torch.backends.cuda.sdp_kernel(
                enable_flash=True,
                enable_mem_efficient=True,
                enable_math=False,
            )
            logger.info("Enabled Flash/mem-efficient SDPA kernels (math kernel disabled).")
        except Exception as e:
            logger.warning("Could not force Flash/mem-efficient SDPA kernels: %s", e)
    else:
        logger.warning("CUDA is not available; bf16 and Flash SDPA won't be used.")

    return use_bf16

def _count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def _count_moe_parameters(model: torch.nn.Module) -> int:
    moe_params = 0
    seen: set[int] = set()
    for module in model.modules():
        if isinstance(module, MoEFeedForward):
            for param in module.parameters():
                if not param.requires_grad:
                    continue
                param_id = id(param)
                if param_id in seen:
                    continue
                moe_params += param.numel()
                seen.add(param_id)
    return moe_params


class CSDataCollator:
    """Convert dataset samples into batched tensors for the spatio-temporal transformer model."""

    def __init__(self, feature_dtype: torch.dtype = torch.float32):
        self.feature_dtype = feature_dtype
        self.delta_scale_days = 30.0
        self.fast_decay_days = 1.0
        self.slow_decay_days = 7.0

    def _build_time_lag_features(self, delta_days: np.ndarray) -> np.ndarray:
        """Derive bias features from day-level deltas."""
        delta = np.array(delta_days, dtype=np.float32, copy=False)
        abs_delta = np.abs(delta)

        delta_scaled = np.clip(delta / self.delta_scale_days, -4.0, 4.0)
        abs_scaled = np.clip(abs_delta / self.delta_scale_days, 0.0, 4.0)
        delta_squared = delta_scaled ** 2

        fast_decay = np.exp(-abs_delta / self.fast_decay_days).astype(np.float32)
        slow_decay = np.exp(-abs_delta / self.slow_decay_days).astype(np.float32)
        same_day = (abs_delta < 1.0).astype(np.float32)
        market_leads = (delta >= 0.0).astype(np.float32)

        features = np.stack(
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
        return features

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        # Handle separated item and market features
        item_features_list = []
        market_features_list = []
        labels_list = []
        time_lag_features_list = []

        for sample in features:
            # Extract item features - currently (L, N, F), need to transpose to (N, L, F)
            item_features = np.array(sample["item_features"], dtype=np.float32)
            item_features = np.transpose(item_features, (1, 0, 2))  # (44, 270, F)
            # Extract market features (L, N_idx, F_idx)
            market_features = np.array(sample["market_features"], dtype=np.float32)
            if market_features.ndim != 3:
                raise ValueError(
                    "market_features must have shape (sequence_length, num_indices, features_per_index)"
                )
            # Extract labels
            labels = np.array(sample["labels"], dtype=np.float32)
            # Day-level deltas between item and market timesteps
            delta_days = np.array(sample["time_delta_days"], dtype=np.float32)
            time_lag_features = self._build_time_lag_features(delta_days)

            item_features_list.append(item_features)
            market_features_list.append(market_features)
            labels_list.append(labels)
            time_lag_features_list.append(time_lag_features)

        # Stack into batches
        item_features_stack = torch.tensor(
            np.stack(item_features_list, axis=0),
            dtype=self.feature_dtype,
        )
        market_features_stack = torch.tensor(
            np.stack(market_features_list, axis=0),
            dtype=self.feature_dtype,
        )
        label_stack = torch.tensor(
            np.stack(labels_list, axis=0),
            dtype=torch.float32,
        )
        time_lag_stack = torch.tensor(
            np.stack(time_lag_features_list, axis=0),
            dtype=self.feature_dtype,
        )

        batch: Dict[str, torch.Tensor] = {
            "item_features": item_features_stack,
            "market_features": market_features_stack,
            "labels": label_stack,
            "time_lag_features": time_lag_stack,
        }

        return batch


def _load_metadata(data_dir: Path) -> Dict[str, Any]:
    metadata_path = data_dir / "metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def prepare_datasets(config: TrainingConfig) -> Tuple[Dataset, Dataset, Dataset, Dict[str, Any]]:
    data_dir = Path(config.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory {data_dir} does not exist")

    dataset_dict: DatasetDict = load_from_disk(str(data_dir))
    metadata = _load_metadata(data_dir)

    def _prepare_split(split: Dataset | None) -> Dataset | None:
        if split is None:
            return None

        keep_columns = {"item_features", "market_features", "labels", "time_delta_days"}
        drop_columns = [col for col in split.column_names if col not in keep_columns]
        if drop_columns:
            split = split.remove_columns(drop_columns)
        return split

    train_dataset = _prepare_split(dataset_dict.get("train"))
    eval_dataset = _prepare_split(dataset_dict.get("validation"))
    test_dataset = _prepare_split(dataset_dict.get("test"))

    if train_dataset is None:
        raise ValueError("Training split is missing from the dataset")

    if eval_dataset is None:
        logger.warning("Validation split is empty; defaulting to a subset of the training data for eval.")
        eval_dataset = train_dataset.select(range(min(len(train_dataset), 256)))

    if test_dataset is None:
        logger.warning("Test split is empty; mirroring validation split for testing.")
        test_dataset = eval_dataset

    return train_dataset, eval_dataset, test_dataset, metadata


def create_model(config: TrainingConfig, metadata: Dict[str, Any]) -> SpatioTemporalTransformer:
    num_items = metadata.get("num_items", config.num_items)
    if num_items != config.num_items:
        logger.warning(
            "Config num_items (%d) differs from metadata (%d); using metadata value",
            config.num_items,
            num_items,
        )
    # Create spatio-temporal transformer model
    # Allow metadata to override quantile taus if present (unified list)
    quantile_taus = tuple(metadata.get("quantile_taus", getattr(config, "quantile_taus", (0.10, 0.15, 0.20, 0.80, 0.85, 0.90))))

    market_feature_dim = metadata.get(
        "market_feature_dim",
        getattr(config, "market_feature_dim", 8),
    )
    if market_feature_dim != config.market_feature_dim:
        logger.warning(
            "Config market_feature_dim (%d) differs from metadata (%d); using metadata value",
            config.market_feature_dim,
            market_feature_dim,
        )

    market_num_indices = metadata.get(
        "market_num_indices",
        getattr(config, "market_num_indices", 1),
    )
    if hasattr(config, "market_num_indices") and market_num_indices != config.market_num_indices:
        logger.warning(
            "Config market_num_indices (%d) differs from metadata (%d); using metadata value",
            config.market_num_indices,
            market_num_indices,
        )

    model_config = SpatioTemporalTransformerConfig(
        num_items=num_items,
        sequence_length=config.sequence_length,
        item_feature_dim=config.item_feature_dim,
        market_feature_dim=market_feature_dim,
        market_num_indices=market_num_indices,
        market_index_hidden_size=getattr(config, 'market_index_hidden_size', None),
        market_index_mlp_hidden_size=getattr(config, 'market_index_mlp_hidden_size', None),
        market_index_embedding_dim=getattr(config, 'market_index_embedding_dim', 64),
        market_index_num_layers=getattr(config, 'market_index_num_layers', 2),
        market_index_num_heads=getattr(config, 'market_index_num_heads', 4),
        market_index_ffn_hidden_size=getattr(config, 'market_index_ffn_hidden_size', None),
        market_index_dropout=getattr(config, 'market_index_dropout', config.dropout_prob),
        time_hidden_size=config.time_hidden_size,
        space_hidden_size=config.space_hidden_size,
        num_time_transformer_layers=config.num_time_transformer_layers,
        num_space_transformer_layers=config.num_space_transformer_layers,
        cross_attention_dim=config.cross_attention_dim,
        num_attention_heads=config.num_attention_heads,
        use_time_lag_bias=getattr(config, 'use_time_lag_bias', True),
        time_lag_num_features=getattr(config, 'time_lag_num_features', 7),
        time_lag_hidden_size=getattr(config, 'time_lag_hidden_size', 64),
        time_lag_bias_clamp=getattr(config, 'time_lag_bias_clamp', 5.0),
        num_moe_experts=config.num_moe_experts,
        moe_top_k=getattr(config, 'moe_top_k', config.num_moe_experts),
        moe_intermediate_size=config.moe_intermediate_size,
        dropout_prob=config.dropout_prob,
        layer_norm_eps=config.layer_norm_eps,
        initializer_range=config.initializer_range,
        use_rope=config.use_rope,
        rope_theta=config.rope_theta,
        time_pool_num_segments=getattr(config, 'time_pool_num_segments', 4),
        time_pool_dropout=getattr(config, 'time_pool_dropout', config.dropout_prob),
        use_short_term_conv=getattr(config, 'use_short_term_conv', True),
        short_term_kernel_size=getattr(config, 'short_term_kernel_size', 5),
        short_term_dropout=getattr(config, 'short_term_dropout', config.dropout_prob),
        short_term_conv_spans=getattr(config, 'short_term_conv_spans', None),
        # Quantile settings (unified)
        quantile_taus=quantile_taus,
        enable_smooth_quantile_loss=getattr(config, 'enable_smooth_quantile_loss', True),
        quantile_smooth_alpha=getattr(config, 'quantile_smooth_alpha', 0.0),
        quantile_huber_beta=getattr(config, 'quantile_huber_beta', 0.0),
        quantile_crossing_penalty_weight=getattr(config, 'quantile_crossing_penalty_weight', 0.0),
        # Identity embedding
        id_embedding_dim=getattr(config, 'id_embedding_dim', 32),
    )
    return SpatioTemporalTransformer(model_config)


def main(config: TrainingConfig | None = None) -> None:
    config = config or DEFAULT_CONFIG

    logging.basicConfig(level=logging.INFO)
    logger.info("Using configuration: %s", json.dumps(config.__dict__, indent=2, default=str))

    set_seed(config.seed)
    use_bf16 = _configure_precision_and_kernels(logger)
    train_dataset, eval_dataset, test_dataset, metadata = prepare_datasets(config)

    model = create_model(config, metadata)
    num_items = metadata.get("num_items", config.num_items)
    if metadata:
        if metadata.get("sequence_length") and metadata["sequence_length"] != config.sequence_length:
            logger.warning("Config sequence_length (%d) differs from metadata (%d)", config.sequence_length, metadata["sequence_length"])

    q = len(metadata.get("quantile_taus", getattr(config, 'quantile_taus', (0.10, 0.15, 0.20, 0.80, 0.85, 0.90))))
    target_dim = num_items * q
    logger.info("Using joint dataset with %d items and %d regression targets", num_items, target_dim)

    total_params = _count_trainable_parameters(model)
    moe_params = _count_moe_parameters(model)
    logger.info("Model trainable parameters: %s (%.2fM)", f"{total_params:,}", total_params / 1_000_000)
    logger.info("MoE trainable parameters: %s (%.2fM)", f"{moe_params:,}", moe_params / 1_000_000)

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        weight_decay=config.weight_decay,
        num_train_epochs=config.num_train_epochs,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        eval_strategy=config.eval_strategy,
        eval_steps=config.eval_steps,
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=False,
        max_grad_norm=config.max_grad_norm,
        lr_scheduler_type=config.lr_scheduler_type,
        seed=config.seed,
        save_total_limit=config.save_total_limit,
        report_to=list(config.report_to),
        bf16=use_bf16,
        remove_unused_columns=False,
    )

    def compute_metrics(eval_pred) -> Dict[str, float]:
        predictions, labels = eval_pred
        predictions = np.asarray(predictions)
        labels = np.asarray(labels)

        # Derive target_dim from metadata
        taus: List[float] = list(metadata.get("quantile_taus", getattr(config, 'quantile_taus', (0.10, 0.15, 0.20, 0.80, 0.85, 0.90))))
        q_per_item = len(taus)
        num_items = metadata.get("num_items", config.num_items)
        target_dim = num_items * q_per_item

        if predictions.ndim != 2 or predictions.shape[1] != target_dim:
            raise ValueError(
                f"Expected predictions with shape (batch_size, {target_dim}); got {predictions.shape}"
            )

        # Overall metrics across all quantiles/heads
        mse_all = mean_squared_error(labels.reshape(-1, target_dim), predictions.reshape(-1, target_dim))
        mae_all = mean_absolute_error(labels.reshape(-1, target_dim), predictions.reshape(-1, target_dim))
        rmse_all = mse_all ** 0.5

        # Optionally track extremes: lowest and highest tau per item
        def slice_quantile(arr: np.ndarray, q_index: int) -> np.ndarray:
            out = []
            for i in range(num_items):
                start = i * q_per_item
                idx = start + q_index
                out.append(arr[:, idx:idx+1])
            return np.concatenate(out, axis=1)

        lowest_idx = 0
        highest_idx = q_per_item - 1
        pred_q_low = slice_quantile(predictions, lowest_idx)
        pred_q_high = slice_quantile(predictions, highest_idx)
        true_q_low = slice_quantile(labels, lowest_idx)
        true_q_high = slice_quantile(labels, highest_idx)

        mse_q_low = mean_squared_error(true_q_low.reshape(-1), pred_q_low.reshape(-1))
        mae_q_low = mean_absolute_error(true_q_low.reshape(-1), pred_q_low.reshape(-1))
        rmse_q_low = mse_q_low ** 0.5

        mse_q_high = mean_squared_error(true_q_high.reshape(-1), pred_q_high.reshape(-1))
        mae_q_high = mean_absolute_error(true_q_high.reshape(-1), pred_q_high.reshape(-1))
        rmse_q_high = mse_q_high ** 0.5

        return {
            "mse": mse_all,
            "rmse": rmse_all,
            "mae": mae_all,
            "mse_q_lowest": mse_q_low,
            "mae_q_lowest": mae_q_low,
            "rmse_q_lowest": rmse_q_low,
            "mse_q_highest": mse_q_high,
            "mae_q_highest": mae_q_high,
            "rmse_q_highest": rmse_q_high,
        }

    data_collator = CSDataCollator()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training with %d samples", len(train_dataset))
    trainer.train()

    logger.info("Evaluating on validation data (%d samples)", len(eval_dataset))
    trainer.evaluate()

    logger.info("Evaluating on test data (%d samples)", len(test_dataset))
    test_metrics = trainer.evaluate(test_dataset)
    logger.info("Test metrics: %s", test_metrics)


if __name__ == "__main__":
    main()
