from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


# Parameter groups used in fine-tune scheduling logic
FINETUNE_GROUP_HIGH = "high_sensitivity"
FINETUNE_GROUP_TIME = "time_backbone"
FINETUNE_GROUP_SPACE = "space_backbone"
FINETUNE_GROUP_EMBED = "embeddings"


@dataclass(frozen=True)
class FinetuneStageConfig:
    """Configuration for a single fine-tuning stage."""

    name: str
    num_epochs: int | None
    lr_scales: Dict[str, float] = field(default_factory=dict)
    weight_decay_scales: Dict[str, float] = field(default_factory=dict)
    max_grad_norm: float | None = None


@dataclass
class FinetuneConfig:
    # Data / checkpoint paths
    data_dir: str = "hfdatasets-recent/joint_44_items"
    output_dir: str = "training/outputs/finetune/"
    raw_data_dir: str = "data"
    base_checkpoint: str = "training/outputs/checkpoint-120"
    seed: int = 42

    # Core model dimensions (kept in sync with pretraining defaults)
    num_items: int = 44
    sequence_length: int = 270
    item_feature_dim: int = 9
    market_feature_dim: int = 8
    market_num_indices: int = 14
    market_index_hidden_size: int = 64
    market_index_mlp_hidden_size: int = 128
    market_index_embedding_dim: int = 16
    market_index_num_layers: int = 1
    market_index_num_heads: int = 2
    market_index_ffn_hidden_size: int = 256
    market_index_dropout: float = 0.1
    use_time_lag_bias: bool = True
    time_lag_num_features: int = 7
    time_lag_hidden_size: int = 64
    time_lag_bias_clamp: float = 5.0
    time_hidden_size: int = 256
    space_hidden_size: int = 256
    num_time_transformer_layers: int = 4
    num_space_transformer_layers: int = 2
    cross_attention_dim: int = 256
    num_attention_heads: int = 8
    dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    use_rope: bool = True
    rope_theta: float = 10000.0
    time_pool_num_segments: int = 4
    time_pool_dropout: float = 0.1
    use_short_term_conv: bool = True
    short_term_kernel_size: int = 5
    short_term_dropout: float = 0.1
    short_term_conv_spans: Tuple[Tuple[int, int], ...] = ((0, 20),(21,60),(61,120))

    num_moe_experts: int = 1
    moe_intermediate_size: int = 512
    moe_top_k: int = 1

    # Quantile regression
    quantile_taus: Tuple[float, ...] = (0.10, 0.20, 0.80, 0.90)
    enable_smooth_quantile_loss: bool = True
    quantile_smooth_alpha: float = 1e-2
    quantile_huber_beta: float = 5e-2
    quantile_crossing_penalty_weight: float = 0.1

    ignore_missing_keys: bool = False

    # Training arguments shared with Trainer
    base_learning_rate: float = 1e-6
    batch_size: int = 32
    weight_decay: float = 0.005
    num_train_epochs: float = 10.0
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    logging_steps: int = 20
    eval_strategy: str = "steps"
    eval_steps: int = 20
    save_strategy: str = "steps"
    save_steps: int = 20
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "mse"
    lr_scheduler_type: str = "cosine"
    report_to: Tuple[str, ...] = ("none",)
    max_grad_norm_default: float = 1.0

    # Group-wise learning rate / regularisation base scales
    group_lr_scales: Dict[str, float] = field(
        default_factory=lambda: {
            FINETUNE_GROUP_HIGH: 1.0,
            FINETUNE_GROUP_TIME: 0.3,
            FINETUNE_GROUP_SPACE: 0.1,
            FINETUNE_GROUP_EMBED: 0.0,
        }
    )
    group_weight_decay_scales: Dict[str, float] = field(
        default_factory=lambda: {
            FINETUNE_GROUP_HIGH: 1.0,
            FINETUNE_GROUP_TIME: 1.0,
            FINETUNE_GROUP_SPACE: 1.0,
            FINETUNE_GROUP_EMBED: 0.0,
        }
    )

    stage_schedule: Tuple[FinetuneStageConfig, ...] = field(
        default_factory=lambda: (
            FinetuneStageConfig(
                name="adapt_heads",
                num_epochs=1,
                lr_scales={
                    FINETUNE_GROUP_HIGH: 1.0,
                    FINETUNE_GROUP_TIME: 0.0,
                    FINETUNE_GROUP_SPACE: 0.0,
                    FINETUNE_GROUP_EMBED: 0.0,
                },
                max_grad_norm=1.0,
                weight_decay_scales={
                    FINETUNE_GROUP_HIGH: 1.0,
                    FINETUNE_GROUP_TIME: 1.0,
                    FINETUNE_GROUP_SPACE: 1.0,
                    FINETUNE_GROUP_EMBED: 1.0,
                },
            ),
            FinetuneStageConfig(
                name="time_bridge",
                num_epochs=1,
                lr_scales={
                    FINETUNE_GROUP_HIGH: 1.0,
                    FINETUNE_GROUP_TIME: 0.6,
                    FINETUNE_GROUP_SPACE: 0.0,
                    FINETUNE_GROUP_EMBED: 0.0,
                },
                max_grad_norm=0.75,
                weight_decay_scales={
                    FINETUNE_GROUP_HIGH: 1.0,
                    FINETUNE_GROUP_TIME: 1.0,
                    FINETUNE_GROUP_SPACE: 1.0,
                    FINETUNE_GROUP_EMBED: 1.0,
                },
            ),
            FinetuneStageConfig(
                name="space_refine",
                num_epochs=None,
                lr_scales={
                    FINETUNE_GROUP_HIGH: 0.7,
                    FINETUNE_GROUP_TIME: 0.4,
                    FINETUNE_GROUP_SPACE: 0.5,
                    FINETUNE_GROUP_EMBED: 0.02,
                },
                max_grad_norm=0.5,
                weight_decay_scales={
                    FINETUNE_GROUP_HIGH: 0.9,
                    FINETUNE_GROUP_TIME: 0.9,
                    FINETUNE_GROUP_SPACE: 0.8,
                    FINETUNE_GROUP_EMBED: 1.0,
                },
            ),
        )
    )


DEFAULT_FINETUNE_CONFIG = FinetuneConfig()
