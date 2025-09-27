from __future__ import annotations

import json
import logging
import sys
from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from datasets import DatasetDict, load_from_disk
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.optim import AdamW, Optimizer
from transformers import Trainer, TrainerCallback, TrainingArguments, get_scheduler, set_seed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finetune_config import (
    DEFAULT_FINETUNE_CONFIG,
    FINETUNE_GROUP_EMBED,
    FINETUNE_GROUP_HIGH,
    FINETUNE_GROUP_SPACE,
    FINETUNE_GROUP_TIME,
    FinetuneConfig,
    FinetuneStageConfig,
)
from modeling import SpatioTemporalTransformer, SpatioTemporalTransformerConfig
from train import CSDataCollator, _configure_precision_and_kernels, _load_metadata


logger = logging.getLogger(__name__)


def _validate_required_columns(
    dataset_dict: DatasetDict,
    required_columns: Sequence[str],
    dataset_dir: Path | None = None,
) -> None:
    missing_info: List[str] = []
    for split_name, split in dataset_dict.items():
        if len(split) == 0:
            continue
        missing = [col for col in required_columns if col not in split.column_names]
        if missing:
            missing_info.append(f"{split_name}: {', '.join(missing)}")
    if missing_info:
        detail = "; ".join(missing_info)
        where = f" (data_dir={dataset_dir})" if dataset_dir is not None else ""
        raise ValueError(
            f"Fine-tune dataset missing required columns: {detail}{where}."
        )


def _map_parameter_to_group(param_name: str) -> str:
    if param_name.startswith("item_id_embedding"):
        return FINETUNE_GROUP_EMBED
    if "index_embeddings" in param_name:
        return FINETUNE_GROUP_EMBED

    if param_name.startswith("time_transformer_layers"):
        return FINETUNE_GROUP_TIME
    if param_name.startswith("space_transformer_layers"):
        return FINETUNE_GROUP_SPACE

    high_sensitivity_prefixes = (
        "feature_projection",
        "short_term_enhancer",
        "time_pooling",
        "time_to_space_proj",
        "final_layer_norm",
        "per_item_quantile_head",
        "time_lag_bias",
        "time_film_gamma",
        "time_film_beta",
    )
    if param_name.startswith(high_sensitivity_prefixes):
        return FINETUNE_GROUP_HIGH

    return FINETUNE_GROUP_HIGH


def _is_no_decay_parameter(param_name: str, param: torch.nn.Parameter) -> bool:
    if param_name.endswith(".bias"):
        return True
    lower = param_name.lower()
    if "layernorm" in lower or "layer_norm" in lower or ".norm" in lower:
        return True
    if "embedding" in lower:
        return True
    if param.ndim == 1:
        return True
    return False


def _group_model_parameters(
    model: SpatioTemporalTransformer,
) -> Dict[str, Dict[str, List[torch.nn.Parameter]]]:
    grouped: Dict[str, Dict[str, List[torch.nn.Parameter]]] = {
        FINETUNE_GROUP_HIGH: {"decay": [], "no_decay": []},
        FINETUNE_GROUP_TIME: {"decay": [], "no_decay": []},
        FINETUNE_GROUP_SPACE: {"decay": [], "no_decay": []},
        FINETUNE_GROUP_EMBED: {"decay": [], "no_decay": []},
    }

    for name, param in model.named_parameters():
        group_name = _map_parameter_to_group(name)
        bucket = "no_decay" if _is_no_decay_parameter(name, param) else "decay"
        grouped.setdefault(group_name, {"decay": [], "no_decay": []})
        grouped[group_name][bucket].append(param)

    return grouped


def _initial_param_groups(
    config: FinetuneConfig,
    grouped_params: Dict[str, Dict[str, List[torch.nn.Parameter]]],
) -> List[Dict]:
    param_groups: List[Dict] = []
    for group_name, buckets in grouped_params.items():
        base_lr_scale = config.group_lr_scales.get(group_name, 0.0)
        base_lr = config.base_learning_rate * base_lr_scale
        base_wd_scale = config.group_weight_decay_scales.get(group_name, 1.0)
        base_weight_decay = config.weight_decay * base_wd_scale

        for decay_type, params in buckets.items():
            if not params:
                continue
            weight_decay = 0.0 if decay_type == "no_decay" else base_weight_decay
            param_groups.append(
                {
                    "params": params,
                    "lr": base_lr,
                    "initial_lr": base_lr,
                    "weight_decay": weight_decay,
                    "group_name": group_name,
                    "decay_type": decay_type,
                }
            )
    return param_groups


def _estimate_training_steps(train_size: int, args: TrainingArguments) -> int:
    if train_size <= 0:
        return 0
    per_device_batch = args.per_device_train_batch_size
    batches_per_epoch = math.ceil(train_size / per_device_batch)
    if args.gradient_accumulation_steps > 1:
        updates = batches_per_epoch // args.gradient_accumulation_steps
        if batches_per_epoch % args.gradient_accumulation_steps:
            updates += 1
    else:
        updates = batches_per_epoch
    updates = max(updates, 1)
    total_epochs = max(args.num_train_epochs, 0.0)
    total_steps = int(math.ceil(total_epochs * updates))
    return max(total_steps, 1)


class FinetuneStageCallback(TrainerCallback):
    def __init__(
        self,
        config: FinetuneConfig,
        optimizer: Optimizer,
        grouped_params: Dict[str, Dict[str, List[torch.nn.Parameter]]],
    ) -> None:
        self.config = config
        self.optimizer = optimizer
        self.grouped_params = grouped_params
        self.current_stage_index: int | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._apply_stage(0, args)
        return control

    def on_epoch_begin(self, args, state, control, **kwargs):
        epoch_float = state.epoch or 0.0
        epoch_index = int(math.floor(epoch_float))
        stage_index = self._stage_for_epoch(epoch_index)
        if stage_index != self.current_stage_index:
            self._apply_stage(stage_index, args)
        return control

    def _stage_for_epoch(self, epoch_index: int) -> int:
        if not self.config.stage_schedule:
            return 0
        remaining = max(epoch_index, 0)
        for idx, stage in enumerate(self.config.stage_schedule):
            duration = stage.num_epochs
            if duration is None:
                return idx
            if remaining < duration:
                return idx
            remaining -= duration
        return len(self.config.stage_schedule) - 1

    def _apply_stage(self, stage_index: int, args: TrainingArguments) -> None:
        if not self.config.stage_schedule:
            stage = None
        else:
            if stage_index < 0:
                stage_index = 0
            if stage_index >= len(self.config.stage_schedule):
                stage_index = len(self.config.stage_schedule) - 1
            stage = self.config.stage_schedule[stage_index]

        for group in self.optimizer.param_groups:
            group_name = group.get("group_name", FINETUNE_GROUP_HIGH)
            base_lr_scale = self.config.group_lr_scales.get(group_name, 0.0)
            stage_lr_scale = 1.0 if stage is None else stage.lr_scales.get(group_name, 0.0)
            target_lr = self.config.base_learning_rate * base_lr_scale * stage_lr_scale
            group["lr"] = target_lr
            group["initial_lr"] = target_lr

            base_wd_scale = self.config.group_weight_decay_scales.get(group_name, 1.0)
            stage_wd_scale = 1.0 if stage is None else stage.weight_decay_scales.get(group_name, 1.0)
            if group.get("decay_type") == "no_decay":
                group["weight_decay"] = 0.0
            else:
                group["weight_decay"] = self.config.weight_decay * base_wd_scale * stage_wd_scale

            requires_grad = target_lr > 0
            buckets = self.grouped_params.get(group_name, {})
            for params in buckets.values():
                for param in params:
                    param.requires_grad = requires_grad
                    if not requires_grad and param.grad is not None:
                        param.grad = None

        if stage is not None:
            args.max_grad_norm = (
                stage.max_grad_norm
                if stage.max_grad_norm is not None
                else self.config.max_grad_norm_default
            )
            logger.info(
                "[Fine-tune] Entering stage '%s' (index %d): lr_scales=%s, max_grad_norm=%.4f",
                stage.name,
                stage_index,
                stage.lr_scales,
                args.max_grad_norm,
            )
            self.current_stage_index = stage_index
        else:
            args.max_grad_norm = self.config.max_grad_norm_default
            logger.info("[Fine-tune] Stage scheduling disabled; using base settings")
            self.current_stage_index = 0

def _ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _load_finetune_config() -> FinetuneConfig:
    # Load default config to prevent runtime modification
    return deepcopy(DEFAULT_FINETUNE_CONFIG)


def fine_tune() -> None:
    logging.basicConfig(level=logging.INFO)

    config = _load_finetune_config()
    logger.info("Fine-tuning configuration: %s", json.dumps(asdict(config), indent=2, default=str))

    set_seed(config.seed)

    dataset_dir = Path(config.data_dir).resolve()
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"找不到微调数据目录: {dataset_dir}. 请在 finetune_config 中设置正确的 data_dir 并确保该目录已通过预处理生成。"
        )

    checkpoint_path = Path(config.base_checkpoint).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_path}")

    dataset_dict = load_from_disk(str(dataset_dir))
    _validate_required_columns(
        dataset_dict,
        ("item_features", "market_features", "labels", "time_delta_days"),
        dataset_dir=dataset_dir,
    )

    metadata = _load_metadata(dataset_dir)
    if not metadata:
        logger.warning("Metadata missing at %s/metadata.json", dataset_dir)

    train_dataset = dataset_dict.get("train")
    eval_dataset = dataset_dict.get("validation") or dataset_dict.get("val")
    test_dataset = dataset_dict.get("test")

    if train_dataset is None or len(train_dataset) == 0:
        raise ValueError("Training split is required but missing or empty")

    if eval_dataset is None or len(eval_dataset) == 0:
        logger.warning("Validation split missing; using 256-sample subset of training data as eval")
        eval_dataset = train_dataset.select(range(min(len(train_dataset), 256)))

    if test_dataset is None:
        logger.warning("Test split missing; duplicating validation split")
        test_dataset = eval_dataset

    use_bf16 = _configure_precision_and_kernels(logger)

    model_config = SpatioTemporalTransformerConfig.from_pretrained(str(checkpoint_path))

    # Sync fundamental dimensions with the current fine-tune setup / metadata.
    dataset_num_items = metadata.get("num_items")
    if dataset_num_items and dataset_num_items != model_config.num_items:
        logger.warning(
            "Fine-tune num_items mismatch: checkpoint=%d, dataset=%d; using dataset value",
            model_config.num_items,
            dataset_num_items,
        )
        model_config.num_items = dataset_num_items

    model_config.sequence_length = config.sequence_length
    model_config.item_feature_dim = config.item_feature_dim

    market_feature_dim = metadata.get("market_feature_dim", config.market_feature_dim)
    if market_feature_dim != model_config.market_feature_dim:
        logger.info(
            "Overriding market_feature_dim: checkpoint=%d -> target=%d",
            model_config.market_feature_dim,
            market_feature_dim,
        )
    model_config.market_feature_dim = market_feature_dim

    market_num_indices = metadata.get("market_num_indices", config.market_num_indices)
    if market_num_indices != model_config.market_num_indices:
        logger.info(
            "Overriding market_num_indices: checkpoint=%d -> target=%d",
            model_config.market_num_indices,
            market_num_indices,
        )
    model_config.market_num_indices = market_num_indices

    model_config.market_index_hidden_size = getattr(
        config,
        "market_index_hidden_size",
        model_config.market_index_hidden_size,
    )
    model_config.market_index_mlp_hidden_size = getattr(
        config,
        "market_index_mlp_hidden_size",
        model_config.market_index_mlp_hidden_size,
    )
    model_config.market_index_embedding_dim = getattr(
        config,
        "market_index_embedding_dim",
        model_config.market_index_embedding_dim,
    )
    model_config.market_index_num_layers = getattr(
        config,
        "market_index_num_layers",
        model_config.market_index_num_layers,
    )
    model_config.market_index_num_heads = getattr(
        config,
        "market_index_num_heads",
        model_config.market_index_num_heads,
    )
    model_config.market_index_ffn_hidden_size = getattr(
        config,
        "market_index_ffn_hidden_size",
        model_config.market_index_ffn_hidden_size,
    )
    model_config.market_index_dropout = getattr(
        config,
        "market_index_dropout",
        model_config.market_index_dropout,
    )

    model_config.use_time_lag_bias = getattr(
        config,
        "use_time_lag_bias",
        getattr(model_config, "use_time_lag_bias", True),
    )
    model_config.time_lag_num_features = getattr(
        config,
        "time_lag_num_features",
        getattr(model_config, "time_lag_num_features", 7),
    )
    model_config.time_lag_hidden_size = getattr(
        config,
        "time_lag_hidden_size",
        getattr(model_config, "time_lag_hidden_size", 64),
    )
    model_config.time_lag_bias_clamp = getattr(
        config,
        "time_lag_bias_clamp",
        getattr(model_config, "time_lag_bias_clamp", 5.0),
    )

    model_config.time_hidden_size = config.time_hidden_size
    model_config.space_hidden_size = config.space_hidden_size
    model_config.num_time_transformer_layers = config.num_time_transformer_layers
    model_config.num_space_transformer_layers = config.num_space_transformer_layers
    model_config.cross_attention_dim = config.cross_attention_dim
    model_config.num_attention_heads = config.num_attention_heads
    model_config.dropout_prob = config.dropout_prob
    model_config.layer_norm_eps = config.layer_norm_eps
    model_config.initializer_range = config.initializer_range
    model_config.use_rope = config.use_rope
    model_config.rope_theta = config.rope_theta
    model_config.time_pool_num_segments = config.time_pool_num_segments
    model_config.time_pool_dropout = config.time_pool_dropout


    quantile_taus_override = tuple(metadata.get("quantile_taus", config.quantile_taus))
    model_config.quantile_taus = quantile_taus_override
    model_config.enable_smooth_quantile_loss = config.enable_smooth_quantile_loss
    model_config.quantile_smooth_alpha = config.quantile_smooth_alpha
    model_config.quantile_huber_beta = config.quantile_huber_beta

    model_config.use_short_term_conv = config.use_short_term_conv
    model_config.short_term_kernel_size = config.short_term_kernel_size
    model_config.short_term_dropout = config.short_term_dropout
    model_config.short_term_conv_spans = getattr(
        config,
        "short_term_conv_spans",
        getattr(model_config, "short_term_conv_spans", None),
    )
    model_config.num_moe_experts = config.num_moe_experts
    model_config.moe_top_k = min(config.moe_top_k, config.num_moe_experts)
    model_config.quantile_crossing_penalty_weight = getattr(
        config,
        "quantile_crossing_penalty_weight",
        getattr(model_config, "quantile_crossing_penalty_weight", 0.0),
    )

    missing_ignore = config.ignore_missing_keys
    model = SpatioTemporalTransformer.from_pretrained(
        str(checkpoint_path),
        config=model_config,
        ignore_mismatched_sizes=missing_ignore,
    )

    logger.info("Loaded base model from %s", checkpoint_path)

    collator = CSDataCollator()

    training_args = TrainingArguments(
        output_dir=str(Path(config.output_dir).resolve()),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        learning_rate=config.base_learning_rate,
        num_train_epochs=config.num_train_epochs,
        weight_decay=config.weight_decay,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        eval_strategy=config.eval_strategy,
        eval_steps=config.eval_steps,
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=False,
        max_grad_norm=config.max_grad_norm_default,
        lr_scheduler_type=config.lr_scheduler_type,
        seed=config.seed,
        report_to=list(config.report_to),
        bf16=use_bf16,
        remove_unused_columns=False,
    )

    quantile_taus = quantile_taus_override
    num_items = metadata.get("num_items", config.num_items)
    q_per_item = len(quantile_taus)
    target_dim = num_items * q_per_item

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.asarray(predictions)
        labels = np.asarray(labels)

        if predictions.ndim != 2 or predictions.shape[1] != target_dim:
            raise ValueError(
                f"Expected predictions with shape (batch, {target_dim}); got {predictions.shape}"
            )

        mse_all = mean_squared_error(labels, predictions)
        mae_all = mean_absolute_error(labels, predictions)
        rmse_all = mse_all ** 0.5

        def slice_quantile(arr: np.ndarray, index: int) -> np.ndarray:
            parts = []
            for i in range(num_items):
                start = i * q_per_item + index
                parts.append(arr[:, start : start + 1])
            return np.concatenate(parts, axis=1)

        lowest_idx = 0
        highest_idx = q_per_item - 1
        pred_low = slice_quantile(predictions, lowest_idx)
        true_low = slice_quantile(labels, lowest_idx)
        pred_high = slice_quantile(predictions, highest_idx)
        true_high = slice_quantile(labels, highest_idx)

        mse_low = mean_squared_error(true_low.reshape(-1), pred_low.reshape(-1))
        mae_low = mean_absolute_error(true_low.reshape(-1), pred_low.reshape(-1))
        rmse_low = mse_low ** 0.5

        mse_high = mean_squared_error(true_high.reshape(-1), pred_high.reshape(-1))
        mae_high = mean_absolute_error(true_high.reshape(-1), pred_high.reshape(-1))
        rmse_high = mse_high ** 0.5

        return {
            "mse": mse_all,
            "rmse": rmse_all,
            "mae": mae_all,
            "mse_q_lowest": mse_low,
            "mae_q_lowest": mae_low,
            "rmse_q_lowest": rmse_low,
            "mse_q_highest": mse_high,
            "mae_q_highest": mae_high,
            "rmse_q_highest": rmse_high,
        }

    grouped_params = _group_model_parameters(model)
    param_groups = _initial_param_groups(config, grouped_params)
    optimizer = AdamW(param_groups)

    total_train_steps = _estimate_training_steps(len(train_dataset), training_args)
    warmup_steps = int(max(0.0, training_args.warmup_ratio) * total_train_steps)
    scheduler = get_scheduler(
        name=training_args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )

    for group in param_groups:
        group_name = group.get("group_name", "unknown")
        logger.info(
            "[Fine-tune] Param group '%s': %d tensors, base_lr=%.3e, weight_decay=%.3e",
            group_name,
            len(group["params"]),
            group.get("lr", 0.0),
            group.get("weight_decay", 0.0),
        )

    stage_callback = FinetuneStageCallback(config, optimizer, grouped_params)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, scheduler),
        callbacks=[stage_callback],
    )

    _ensure_output_dir(Path(config.output_dir))
    logger.info("Starting fine-tuning on %d samples", len(train_dataset))
    trainer.train()

    logger.info("Evaluating on validation split (%d samples)", len(eval_dataset))
    trainer.evaluate()

    if test_dataset is not None:
        logger.info("Evaluating on test split (%d samples)", len(test_dataset))
        test_metrics = trainer.evaluate(test_dataset)
        logger.info("Test metrics: %s", test_metrics)


if __name__ == "__main__":
    fine_tune()
