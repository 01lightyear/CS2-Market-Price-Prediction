from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class TrainingConfig:
    # Data
    data_dir: str = "hfdatasets/joint_44_items"
    output_dir: str = "training/outputs"
    finetune_output_dir: str = "training/outputs/finetune"
    raw_data_dir: str = "data"
    seed: int = 42
    # Model dimensions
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
    ignore_missing_keys: bool = False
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
    short_term_kernel_size: int = 5  #odd number
    short_term_dropout: float = 0.1
    short_term_conv_spans: Tuple[Tuple[int, int], ...] = ((0, 20),(21,60),(61,120))

    # Mixture-of-Experts 
    num_moe_experts: int = 3
    moe_intermediate_size: int = 384
    moe_top_k: int = 1

    # Training hyperparameters
    learning_rate: float = 5e-6
    batch_size: int = 32
    weight_decay: float = 0.01
    num_train_epochs: float = 60.0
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
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"
    report_to: Tuple[str, ...] = ("none",)

    # Quantile settings
    quantile_taus: Tuple[float, ...] = (0.10, 0.20, 0.80, 0.90)
    enable_smooth_quantile_loss: bool = True
    quantile_smooth_alpha: float = 1e-2
    quantile_huber_beta: float = 5e-2
    quantile_crossing_penalty_weight: float = 0.1


DEFAULT_CONFIG = TrainingConfig()
