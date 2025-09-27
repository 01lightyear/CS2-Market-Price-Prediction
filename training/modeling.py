from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import SequenceClassifierOutput


class SpatioTemporalTransformerConfig(PretrainedConfig):
    model_type = "csdata-spatiotemporal"

    def __init__(
        self,
        num_items: int = 44,
        sequence_length: int = 270,
        item_feature_dim: int = 9,
        market_feature_dim: int = 8,
        market_num_indices: int = 14,
        market_index_hidden_size: Optional[int] = None,
        market_index_mlp_hidden_size: Optional[int] = None,
        market_index_embedding_dim: int = 64,
        market_index_num_layers: int = 2,
        market_index_num_heads: int = 4,
        market_index_ffn_hidden_size: Optional[int] = None,
        market_index_dropout: float = 0.1,
        time_hidden_size: int = 256,
        space_hidden_size: int = 256,
        num_time_transformer_layers: int = 4,
        num_space_transformer_layers: int = 2,
        cross_attention_dim: int = 256,
        num_attention_heads: int = 8,
        num_moe_experts: int = 4,
        moe_intermediate_size: int = 512,
        dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-5,
        initializer_range: float = 0.02,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        use_time_lag_bias: bool = True,
        time_lag_num_features: int = 7,
        time_lag_hidden_size: int = 64,
        time_lag_bias_clamp: float = 5.0,
        time_pool_num_segments: int = 4,
        time_pool_dropout: float = 0.1,
        use_short_term_conv: bool = True,
        short_term_kernel_size: int = 5,
        short_term_dropout: float = 0.1,
        short_term_conv_spans: Optional[tuple[tuple[int, int], ...]] = None,
        quantile_taus: tuple[float, ...] = (0.10, 0.15, 0.20, 0.80, 0.85, 0.90),
        enable_smooth_quantile_loss: bool = True,
        quantile_smooth_alpha: float = 1e-2,
        quantile_huber_beta: float = 1e-1,
        quantile_crossing_penalty_weight: float = 0.1,
        num_mixture_components: int = 5,
        mdn_min_b: float = 1e-6,
        moe_top_k: int = 2,
        id_embedding_dim: int = 32,
        **kwargs,
    ):
        legacy_short_term_window = kwargs.pop("short_term_window", None)
        super().__init__(**kwargs)
        self.num_items = num_items
        self.sequence_length = sequence_length
        self.item_feature_dim = item_feature_dim
        self.market_feature_dim = market_feature_dim
        self.time_hidden_size = time_hidden_size
        self.space_hidden_size = space_hidden_size
        self.num_time_transformer_layers = num_time_transformer_layers
        self.num_space_transformer_layers = num_space_transformer_layers
        self.cross_attention_dim = cross_attention_dim
        self.num_attention_heads = num_attention_heads
        self.num_moe_experts = num_moe_experts
        self.moe_intermediate_size = moe_intermediate_size
        self.dropout_prob = dropout_prob
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.market_num_indices = max(1, int(market_num_indices))
        hidden_size = int(market_index_hidden_size) if market_index_hidden_size is not None else self.cross_attention_dim
        self.market_index_hidden_size = hidden_size
        mlp_hidden = int(market_index_mlp_hidden_size) if market_index_mlp_hidden_size is not None else hidden_size * 2
        self.market_index_mlp_hidden_size = mlp_hidden
        self.market_index_embedding_dim = max(1, int(market_index_embedding_dim))
        self.market_index_num_layers = max(0, int(market_index_num_layers))
        self.market_index_num_heads = max(1, int(market_index_num_heads))
        ffn_hidden = int(market_index_ffn_hidden_size) if market_index_ffn_hidden_size is not None else hidden_size * 4
        self.market_index_ffn_hidden_size = ffn_hidden
        self.market_index_dropout = float(market_index_dropout)
        if self.market_index_hidden_size % self.market_index_num_heads != 0:
            raise ValueError("market_index_hidden_size must be divisible by market_index_num_heads")
        self.use_time_lag_bias = bool(use_time_lag_bias)
        self.time_lag_num_features = max(1, int(time_lag_num_features))
        self.time_lag_hidden_size = max(1, int(time_lag_hidden_size))
        self.time_lag_bias_clamp = float(abs(time_lag_bias_clamp))
        self.time_pool_num_segments = int(time_pool_num_segments)
        self.time_pool_dropout = float(time_pool_dropout)
        self.use_short_term_conv = bool(use_short_term_conv)
        self.short_term_kernel_size = int(short_term_kernel_size)
        self.short_term_dropout = float(short_term_dropout)
        if short_term_conv_spans is not None:
            self.short_term_conv_spans = tuple(
                (int(start), int(end)) for start, end in short_term_conv_spans
            )
        elif legacy_short_term_window is not None:
            window = max(0, min(self.sequence_length, int(legacy_short_term_window)))
            self.short_term_conv_spans = ((0, window),) if window > 0 else None
        else:
            self.short_term_conv_spans = None
        self.quantile_taus = tuple(float(t) for t in quantile_taus)
        self.enable_smooth_quantile_loss = bool(enable_smooth_quantile_loss)
        self.quantile_smooth_alpha = float(quantile_smooth_alpha)
        self.quantile_huber_beta = float(quantile_huber_beta)
        self.quantile_crossing_penalty_weight = float(quantile_crossing_penalty_weight)
        self.num_mixture_components = num_mixture_components
        self.mdn_min_b = mdn_min_b
        self.moe_top_k = min(int(moe_top_k), self.num_moe_experts) if self.num_moe_experts > 0 else 0
        self.id_embedding_dim = id_embedding_dim


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, S, D); cos/sin: (S, 1, D)
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    return (x * cos) + (_rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=dtype)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=dtype))  # (S, D/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (S, D)
        cos = emb.cos()  # (S, D)
        sin = emb.sin()  # (S, D) 1, D)
        return cos, sin


class CrossAttention(nn.Module):
    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.time_hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        assert self.hidden_size % self.num_heads == 0, "hidden_size must be divisible by num_heads"

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.k_proj = nn.Linear(config.cross_attention_dim, self.hidden_size)
        self.v_proj = nn.Linear(config.cross_attention_dim, self.hidden_size)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.dropout = nn.Dropout(config.dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor,  # (B, N, Lq, H)
        market_states: torch.Tensor,   # (B, Lk, H_m)
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-attention using PyTorch scaled_dot_product_attention."""
        bsz, num_items, seq_len_q, hidden_size = hidden_states.shape
        assert hidden_size == self.hidden_size

        # 线性投影
        q = self.q_proj(hidden_states)        # (B, N, Lq, H)
        k = self.k_proj(market_states)        # (B, Lk, H)
        v = self.v_proj(market_states)        # (B, Lk, H)

        # 拆成多头
        # Q: (B*N, num_heads, Lq, head_dim)
        q = q.view(bsz * num_items, seq_len_q, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

        # K/V: (B, num_heads, Lk, head_dim)
        seq_len_k = k.size(1)
        k = k.view(bsz, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = v.view(bsz, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

        # 将 K/V 在 item 维“广播”到每个 item 上，避免显式重复计算
        # 利用 expand 生成视图，再 reshape 成 (B*N, num_heads, Lk, head_dim)
        k = k.unsqueeze(1).expand(bsz, num_items, self.num_heads, seq_len_k, self.head_dim) \
             .contiguous().view(bsz * num_items, self.num_heads, seq_len_k, self.head_dim)
        v = v.unsqueeze(1).expand(bsz, num_items, self.num_heads, seq_len_k, self.head_dim) \
             .contiguous().view(bsz * num_items, self.num_heads, seq_len_k, self.head_dim)

        bias = None
        if attn_bias is not None:
            if attn_bias.dim() != 4:
                raise ValueError("attn_bias must have shape (B, num_heads, Lq, Lk)")
            if attn_bias.size(0) != bsz or attn_bias.size(1) != self.num_heads or attn_bias.size(2) != seq_len_q or attn_bias.size(3) != seq_len_k:
                raise ValueError(
                    f"attn_bias shape mismatch; expected ({bsz}, {self.num_heads}, {seq_len_q}, {seq_len_k}), got {tuple(attn_bias.shape)}"
                )
            bias = attn_bias.to(q.dtype)
            bias = bias.unsqueeze(1).expand(bsz, num_items, self.num_heads, seq_len_q, seq_len_k)
            bias = bias.contiguous().view(bsz * num_items, self.num_heads, seq_len_q, seq_len_k)

        # 使用内建 SDPA/Flash Attention（根据环境自动选择高效实现）
        context = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False
        )  # (B*N, num_heads, Lq, head_dim)

        # 还原形状 -> (B, N, Lq, H)
        context = context.transpose(1, 2).contiguous().view(bsz, num_items, seq_len_q, hidden_size)

        # 输出投影
        output = self.out_proj(context)
        output = self.dropout(output)
        return output


class TimeLagBias(nn.Module):
    """Project per-token time lag features into additive attention biases."""

    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.feature_dim = config.time_lag_num_features
        hidden_size = config.time_lag_hidden_size

        self.layer_norm = nn.LayerNorm(self.feature_dim, eps=config.layer_norm_eps)
        self.fc1 = nn.Linear(self.feature_dim, hidden_size)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, self.num_heads)
        self.bias_clamp = max(0.0, float(config.time_lag_bias_clamp))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: Tensor of shape (B, Lq, Lk, F).

        Returns:
            Additive bias tensor shaped (B, num_heads, Lq, Lk).
        """
        if features.dim() != 4:
            raise ValueError("time lag features must have shape (batch, seq_len, market_len, feature_dim)")
        if features.size(-1) != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} lag features, got {features.size(-1)}"
            )

        input_dtype = features.dtype
        x = features.to(self.layer_norm.weight.dtype)
        x = self.layer_norm(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = x.permute(0, 3, 1, 2).contiguous()  # (B, num_heads, Lq, Lk)
        if self.bias_clamp > 0.0:
            x = x.clamp(min=-self.bias_clamp, max=self.bias_clamp)
        return x.to(input_dtype)


class TimeTransformerBlock(nn.Module):
    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.time_hidden_size
        self.num_items = config.num_items
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        assert self.hidden_size % self.num_heads == 0, "hidden_size must be divisible by num_heads"

        self.qkv = nn.Linear(self.hidden_size, 3 * self.hidden_size)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size)

        self.cross_attn = CrossAttention(config)

        self.ln1 = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.ln2 = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.ln3 = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)

        self.ffn = MoEFeedForward(
            hidden_size=self.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            num_experts=config.num_moe_experts,
            dropout_prob=config.dropout_prob,
            moe_top_k=config.moe_top_k,
        )

        self.dropout = nn.Dropout(config.dropout_prob)
        self.use_rope = config.use_rope
        self.rotary = RotaryEmbedding(self.head_dim, base=config.rope_theta) if self.use_rope else None

    def forward(
        self,
        hidden_states: torch.Tensor,  # (B, N, L, H)
        market_states: torch.Tensor,   # (B, L, H_m)
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self.ln1(hidden_states)

        bsz, num_items, seq_len, hidden_size = x.shape
        ti = x.view(bsz * num_items, seq_len, hidden_size)

        qkv = self.qkv(ti)
        q, k, v = qkv.split(self.hidden_size, dim=-1)
        q = q.view(bsz * num_items, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz * num_items, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz * num_items, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope and self.rotary is not None:
            cos, sin = self.rotary(seq_len, q.device, q.dtype)
            q = apply_rotary_pos_emb(q, cos, sin)
            k = apply_rotary_pos_emb(k, cos, sin)

        ctx = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        ctx = ctx.transpose(1, 2).contiguous().view(bsz * num_items, seq_len, hidden_size)
        time_output = self.out_proj(ctx)
        time_output = self.dropout(time_output)
        time_output = time_output.view(bsz, num_items, seq_len, hidden_size)

        hidden_states = residual + time_output

        residual = hidden_states
        hidden_states = self.ln2(hidden_states)
        cross_output = self.cross_attn(hidden_states, market_states, attn_bias=attn_bias)
        cross_output = self.dropout(cross_output)
        hidden_states = residual + cross_output

        residual = hidden_states
        hidden_states = self.ln3(hidden_states)
        original_shape = hidden_states.shape
        ffn_input = hidden_states.view(-1, self.hidden_size)
        ffn_output = self.ffn(ffn_input)
        ffn_output = ffn_output.view(*original_shape)
        ffn_output = self.dropout(ffn_output)
        hidden_states = residual + ffn_output

        return hidden_states


class ShortTermConvBranch(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        dropout: float,
        layer_norm_eps: float,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.depthwise_conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            padding=padding,
            bias=True,
        )
        self.pointwise_conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=1,
            bias=True,
        )
        self.gate_proj = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=1,
            bias=True,
        )
        self.scale = nn.Parameter(torch.zeros(1))
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, branch_states: torch.Tensor) -> torch.Tensor:
        reshaped = branch_states.transpose(1, 2).contiguous()
        conv_features = self.depthwise_conv(reshaped)
        conv_features = F.gelu(conv_features)
        conv_features = self.pointwise_conv(conv_features)
        gate = torch.sigmoid(self.gate_proj(conv_features))
        conv_features = self.dropout(conv_features * gate)

        conv_features = conv_features.transpose(1, 2).contiguous()
        enhanced = branch_states + self.scale * conv_features
        return self.layer_norm(enhanced)


class ShortTermConvEnhancer(nn.Module):
    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        self.hidden_size = config.time_hidden_size
        self.sequence_length = config.sequence_length
        kernel_size = max(1, int(config.short_term_kernel_size))
        if kernel_size % 2 == 0:
            raise ValueError("short_term_kernel_size must be odd to preserve sequence length")

        configured_spans = config.short_term_conv_spans or tuple()

        valid_spans = []
        for start, end in configured_spans:
            if end <= start:
                continue
            valid_spans.append((int(start), int(end)))

        self.spans: tuple[tuple[int, int], ...] = tuple(valid_spans)
        self.branches = nn.ModuleList(
            [
                ShortTermConvBranch(
                    hidden_size=self.hidden_size,
                    kernel_size=kernel_size,
                    dropout=config.short_term_dropout,
                    layer_norm_eps=config.layer_norm_eps,
                )
                for _ in self.spans
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.spans:
            return hidden_states

        batch_size, num_items, seq_len, hidden_size = hidden_states.shape
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"Short-term conv expects hidden size {self.hidden_size}, got {hidden_size}"
            )

        for branch, (start_offset, end_offset) in zip(self.branches, self.spans):
            if end_offset <= 0:
                continue

            start_idx = max(0, seq_len - end_offset)
            end_idx = min(seq_len, seq_len - max(0, start_offset))
            if end_idx <= start_idx:
                continue

            segment = hidden_states[:, :, start_idx:end_idx, :].contiguous()
            flat_segment = segment.view(batch_size * num_items, end_idx - start_idx, hidden_size)
            enhanced = branch(flat_segment)
            enhanced = enhanced.view(batch_size, num_items, end_idx - start_idx, hidden_size)

            prefix = hidden_states[:, :, :start_idx, :]
            suffix = hidden_states[:, :, end_idx:, :]
            hidden_states = torch.cat([prefix, enhanced, suffix], dim=2)

        return hidden_states


class TimeAttentionPooling(nn.Module):
    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.time_hidden_size
        self.num_items = config.num_items
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("time_hidden_size must be divisible by num_attention_heads")

        self.num_segments = max(1, config.time_pool_num_segments)

        # Learnable queries per item and segment
        self.time_queries = nn.Parameter(
            torch.zeros(self.num_items, self.num_segments, self.hidden_size)
        )
        nn.init.normal_(self.time_queries, mean=0.0, std=config.initializer_range)

        # Projections for cross-attention with temporal states
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size)

        self.dropout = nn.Dropout(config.time_pool_dropout)

        self.use_rope = config.use_rope
        self.rotary = (
            RotaryEmbedding(self.head_dim, base=config.rope_theta) if self.use_rope else None
        )

        # In-segment interaction (shared across items)
        self.segment_norm1 = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.segment_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=self.num_heads,
            dropout=config.time_pool_dropout,
            batch_first=True,
        )
        self.segment_norm2 = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.segment_ffn = nn.Sequential(
            nn.Linear(self.hidden_size, 4 * self.hidden_size),
            nn.GELU(),
            nn.Dropout(config.time_pool_dropout),
            nn.Linear(4 * self.hidden_size, self.hidden_size),
        )

        # Gating to collapse segments back into single vector per item
        self.segment_gate = nn.Linear(self.hidden_size, 1)

        # Stabilize outputs by anchoring to mean pooling baseline
        self.output_norm = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: (B, N, L, H)
        batch_size, num_items, seq_len, hidden_size = hidden_states.shape
        if num_items != self.num_items:
            raise ValueError(
                f"Expected {self.num_items} items for time pooling, received {num_items}"
            )
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"Time pooling hidden size mismatch: expected {self.hidden_size}, got {hidden_size}"
            )

        # Baseline: plain mean pooling along the temporal dimension for residual anchoring
        baseline = hidden_states.mean(dim=2)

        # Prepare learned queries per item
        queries = self.time_queries.unsqueeze(0).expand(batch_size, -1, -1, -1)

        # Linear projections
        q = self.q_proj(queries)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape for multi-head attention
        q = q.view(batch_size * num_items, self.num_segments, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size * num_items, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size * num_items, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope and self.rotary is not None:
            cos, sin = self.rotary(seq_len, k.device, k.dtype)
            k = apply_rotary_pos_emb(k, cos, sin)

        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, num_items, self.num_segments, hidden_size
        )
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout(attn_output)

        # Segment interaction per item (batch_first expects (B*N, S, H))
        segments = attn_output.view(batch_size * num_items, self.num_segments, hidden_size)

        residual = segments
        segments_norm = self.segment_norm1(segments)
        segments_attn, _ = self.segment_attn(segments_norm, segments_norm, segments_norm, need_weights=False)
        segments_attn = self.dropout(segments_attn)
        segments = residual + segments_attn

        residual = segments
        segments_norm = self.segment_norm2(segments)
        segments_ffn = self.segment_ffn(segments_norm)
        segments_ffn = self.dropout(segments_ffn)
        segments = residual + segments_ffn

        segments = segments.view(batch_size, num_items, self.num_segments, hidden_size)

        # Soft gating over segments to collapse time dimension
        gate_logits = self.segment_gate(segments).squeeze(-1)  # (B, N, num_segments)
        weights = torch.softmax(gate_logits, dim=-1).unsqueeze(-1)

        pooled = (segments * weights).sum(dim=2)  # (B, N, H)

        # Residual skip connection plus LayerNorm to stay close to the mean baseline
        pooled = self.output_norm(pooled + baseline)
        return pooled


class SpaceTransformerBlock(nn.Module):
    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.space_hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        assert self.hidden_size % self.num_heads == 0, "hidden_size must be divisible by num_heads"

        # Self-attention layers
        self.qkv = nn.Linear(self.hidden_size, 3 * self.hidden_size)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size)

        # Layer norms
        self.ln1 = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.ln2 = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)

        # MoE feed-forward
        self.ffn = MoEFeedForward(
            hidden_size=self.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            num_experts=config.num_moe_experts,
            dropout_prob=config.dropout_prob,
            moe_top_k=config.moe_top_k,
        )

        self.dropout = nn.Dropout(config.dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor  # (B, N, H)
    ) -> torch.Tensor:
        # Self-attention in item dimension
        residual = hidden_states
        hidden_states = self.ln1(hidden_states)

        bsz, num_items, hidden_size = hidden_states.shape

        # Self-attention
        qkv = self.qkv(hidden_states)  # (B, N, 3H)
        q, k, v = qkv.split(self.hidden_size, dim=-1)

        # Reshape for multi-head attention
        q = q.view(bsz, num_items, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)
        k = k.view(bsz, num_items, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)
        v = v.view(bsz, num_items, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)

        # Compute attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, N, N)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        context = torch.matmul(attn_probs, v)  # (B, H, N, D)
        context = context.transpose(1, 2).contiguous().view(bsz, num_items, hidden_size)  # (B, N, H)

        attn_output = self.out_proj(context)
        attn_output = self.dropout(attn_output)
        hidden_states = residual + attn_output

        # Feed-forward
        residual = hidden_states
        hidden_states = self.ln2(hidden_states)

        # Reshape for FFN: merge batch and item dimensions
        original_shape = hidden_states.shape
        ffn_input = hidden_states.view(-1, self.hidden_size)
        ffn_output = self.ffn(ffn_input)
        ffn_output = ffn_output.view(*original_shape)

        ffn_output = self.dropout(ffn_output)
        hidden_states = residual + ffn_output

        return hidden_states


class MoEFeedForward(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_experts: int, dropout_prob: float, moe_top_k: int = 2):
        super().__init__()
        self.num_experts = max(1, num_experts)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_top_k = min(moe_top_k, num_experts)
        self.dropout = nn.Dropout(dropout_prob)

        self.gate = nn.Linear(hidden_size, self.num_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, intermediate_size),
                    nn.GELU(),
                    nn.Dropout(dropout_prob),
                    nn.Linear(intermediate_size, hidden_size),
                )
                for _ in range(self.num_experts)
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_shape = hidden_states.shape
        if len(original_shape) == 2:
            # (B, H) case
            batch_size, hidden_size = original_shape
            seq_len = 1
            hidden_states = hidden_states.unsqueeze(1)  # (B, 1, H)
        else:
            # (B, S, H) case
            batch_size, seq_len, hidden_size = original_shape

        # Compute gate logits
        gate_logits = self.gate(hidden_states)  # (B, S, E)

        # Get top-k experts
        top_k_weights, top_k_indices = torch.topk(
            F.softmax(gate_logits, dim=-1),
            k=self.moe_top_k,
            dim=-1
        )

        # Normalize weights
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Initialize output
        output = torch.zeros_like(hidden_states)

        # Process each expert efficiently
        for expert_idx in range(self.num_experts):
            # Find tokens that should use this expert
            expert_mask = (top_k_indices == expert_idx)

            if expert_mask.any():
                # Get weights for this expert
                expert_weights = torch.where(
                    expert_mask,
                    top_k_weights,
                    torch.zeros_like(top_k_weights)
                )

                # Sum weights across top-k positions
                expert_weights = expert_weights.sum(dim=-1)  # (B, S)

                # Only process tokens with non-zero weights
                token_mask = expert_weights > 0

                if token_mask.any():
                    # Extract tokens for this expert
                    expert_input = hidden_states[token_mask]

                    # Compute expert output
                    expert_output = self.experts[expert_idx](expert_input)

                    # Apply weights and store
                    weights = expert_weights[token_mask]
                    output[token_mask] += expert_output * weights.unsqueeze(-1)

        # Reshape back to original format
        if len(original_shape) == 2:
            output = output.squeeze(1)  # (B, H)

        return self.dropout(output)


class MarketIndexFeatureMixer(nn.Module):
    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        self.num_indices = config.market_num_indices
        self.hidden_size = config.market_index_hidden_size
        self.embedding_dim = config.market_index_embedding_dim
        self.mlp_hidden = config.market_index_mlp_hidden_size

        self.mlp = nn.Sequential(
            nn.Linear(config.market_feature_dim, self.mlp_hidden),
            nn.GELU(),
            nn.Linear(self.mlp_hidden, self.hidden_size),
        )
        self.index_embeddings = nn.Embedding(self.num_indices, self.embedding_dim)
        self.film_gamma = nn.Linear(self.embedding_dim, self.hidden_size)
        self.film_beta = nn.Linear(self.embedding_dim, self.hidden_size)
        self.layer_norm = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.market_index_dropout)

        self.register_buffer(
            "index_ids",
            torch.arange(self.num_indices, dtype=torch.long),
            persistent=False,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Mix per-index indicators with shared parameters and FiLM conditioning."""
        # features: (B, N, F)
        if features.dim() != 3:
            raise ValueError("market index mixer expects input of shape (batch, num_indices, feature_dim)")

        batch_size, num_indices, _ = features.shape
        if num_indices != self.num_indices:
            raise ValueError(
                f"Expected {self.num_indices} market indices, got {num_indices}"
            )

        mixed = self.mlp(features)

        index_ids = self.index_ids.unsqueeze(0).expand(batch_size, -1).to(features.device)
        index_emb = self.index_embeddings(index_ids)
        gamma = torch.tanh(self.film_gamma(index_emb)) + 1.0
        beta = self.film_beta(index_emb)

        mixed = mixed * gamma + beta
        mixed = self.layer_norm(mixed)
        mixed = self.dropout(mixed)
        return mixed


class MarketIndexTransformer(nn.Module):
    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        hidden_size = config.market_index_hidden_size
        num_layers = config.market_index_num_layers
        num_heads = config.market_index_num_heads
        dropout = config.market_index_dropout
        ff_hidden = config.market_index_ffn_hidden_size

        if num_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=ff_hidden,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        else:
            self.encoder = None

        self.layer_norm = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: (B, N, H)
        if self.encoder is not None:
            hidden_states = self.encoder(hidden_states)
        return self.layer_norm(hidden_states)


class MarketIndexAggregator(nn.Module):
    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dim() != 3:
            raise ValueError("market index aggregator expects (batch, num_indices, hidden_size)")

        attn_scores = self.attn(hidden_states)  # (B, N, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)
        pooled = torch.sum(attn_weights * hidden_states, dim=1)  # (B, H)
        return self.dropout(pooled)


class FeatureProjection(nn.Module):
    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__()
        self.config = config

        # Item feature projection: (N, L, Fi) -> (N, L, H_time)
        self.item_proj = nn.Linear(config.item_feature_dim, config.time_hidden_size)

        # Market feature encoder stacks
        self.market_index_mixer = MarketIndexFeatureMixer(config)
        self.market_index_transformer = MarketIndexTransformer(config)
        self.market_index_pooler = MarketIndexAggregator(
            config.market_index_hidden_size,
            config.market_index_dropout,
        )
        self.market_out_proj = nn.Linear(
            config.market_index_hidden_size,
            config.cross_attention_dim,
        )

        self.dropout = nn.Dropout(config.dropout_prob)

    def forward(
        self,
        item_features: torch.Tensor,  # (B, N_items, L, Fi)
        market_features: torch.Tensor,  # (B, L_market, N_idx, F_idx)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Project item features first
        item_proj = self.item_proj(item_features)
        item_proj = self.dropout(item_proj)

        if market_features.dim() != 4:
            raise ValueError(
                "market_features must have shape (batch, market_length, num_indices, feature_dim)"
            )

        batch_size, market_len, num_indices, feature_dim = market_features.shape
        if num_indices != self.config.market_num_indices:
            raise ValueError(
                f"Expected market num indices {self.config.market_num_indices}, got {num_indices}"
            )
        if feature_dim != self.config.market_feature_dim:
            raise ValueError(
                f"Expected market feature dim {self.config.market_feature_dim}, got {feature_dim}"
            )

        flattened = market_features.reshape(batch_size * market_len, num_indices, feature_dim)
        mixed = self.market_index_mixer(flattened)  # (B*L, N, H_idx)
        contextualised = self.market_index_transformer(mixed)  # (B*L, N, H_idx)
        pooled = self.market_index_pooler(contextualised)  # (B*L, H_idx)

        market_proj = pooled.view(batch_size, market_len, -1)
        market_proj = self.market_out_proj(market_proj)
        market_proj = self.dropout(market_proj)

        return item_proj, market_proj


class SpatioTemporalTransformer(PreTrainedModel):
    config_class = SpatioTemporalTransformerConfig

    def __init__(self, config: SpatioTemporalTransformerConfig):
        super().__init__(config)

        self.config = config
        self.num_items = config.num_items
        self.sequence_length = config.sequence_length
        q_per_item = len(config.quantile_taus)
        self.target_dim = self.num_items * q_per_item

        # Feature projection layers
        self.feature_projection = FeatureProjection(config)
        self.short_term_enhancer: Optional[ShortTermConvEnhancer]
        has_conv_spans = bool(getattr(config, "short_term_conv_spans", None))
        if config.use_short_term_conv and has_conv_spans:
            self.short_term_enhancer = ShortTermConvEnhancer(config)
        else:
            self.short_term_enhancer = None

        self.time_lag_bias: Optional[TimeLagBias]
        if config.use_time_lag_bias:
            self.time_lag_bias = TimeLagBias(config)
        else:
            self.time_lag_bias = None

        # Time transformer layers
        self.time_transformer_layers = nn.ModuleList([
            TimeTransformerBlock(config) for _ in range(config.num_time_transformer_layers)
        ])

        # Learnable attention-based pooling over temporal dimension
        self.time_pooling = TimeAttentionPooling(config)

        # Space transformer layers
        self.space_transformer_layers = nn.ModuleList([
            SpaceTransformerBlock(config) for _ in range(config.num_space_transformer_layers)
        ])

        # Final projection to target space
        self.time_to_space_proj = nn.Linear(config.time_hidden_size, config.space_hidden_size)
        self.final_layer_norm = nn.LayerNorm(config.space_hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout_prob)
        # Shared per-item Quantile head: predict unified quantiles per item
        q_per_item = len(config.quantile_taus)
        self.per_item_quantile_head = nn.Linear(config.space_hidden_size, q_per_item)

        # Item ID embedding: injected before time transformer via FiLM-style conditioning
        self.item_id_embedding: Optional[nn.Embedding]
        if config.id_embedding_dim and config.id_embedding_dim > 0:
            self.item_id_embedding = nn.Embedding(config.num_items, config.id_embedding_dim)
            self.time_film_gamma = nn.Linear(config.id_embedding_dim, config.time_hidden_size)
            self.time_film_beta = nn.Linear(config.id_embedding_dim, config.time_hidden_size)
        else:
            self.item_id_embedding = None

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        item_features: torch.Tensor,
        market_features: torch.Tensor,
        time_lag_features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> SequenceClassifierOutput:
        # item_features: (B, N, L, F)
        # market_features: (B, L_market, N_idx, F_idx)

        bsz, num_items, seq_len, item_feat_dim = item_features.shape
        if num_items != self.num_items:
            raise ValueError(f"Expected {self.num_items} items, got {num_items}")
        if seq_len != self.sequence_length:
            raise ValueError(f"Expected sequence length {self.sequence_length}, got {seq_len}")
        if item_feat_dim != self.config.item_feature_dim:
            raise ValueError(f"Expected item feature dim {self.config.item_feature_dim}, got {item_feat_dim}")

        if market_features.dim() != 4:
            raise ValueError(
                "market_features must have shape (batch, market_length, num_indices, feature_dim)"
            )

        _, market_seq_len, market_num_indices, market_feat_dim = market_features.shape
        if market_num_indices != self.config.market_num_indices:
            raise ValueError(
                f"Expected market num indices {self.config.market_num_indices}, got {market_num_indices}"
            )
        if market_feat_dim != self.config.market_feature_dim:
            raise ValueError(
                f"Expected market feature dim {self.config.market_feature_dim}, got {market_feat_dim}"
            )

        if market_seq_len <= 0:
            raise ValueError("market sequence length must be positive")

        if self.time_lag_bias is not None and time_lag_features is None:
            raise ValueError("time_lag_features must be provided when use_time_lag_bias is enabled")

        lag_features = time_lag_features
        if lag_features is not None:
            if lag_features.dim() != 4:
                raise ValueError("time_lag_features must have shape (batch, seq_len, market_len, feature_dim)")
            if lag_features.size(0) != bsz or lag_features.size(1) != seq_len:
                raise ValueError(
                    f"time_lag_features batch/sequence mismatch: expected {(bsz, seq_len)}, got {(lag_features.size(0), lag_features.size(1))}"
                )
            if lag_features.size(-1) != self.config.time_lag_num_features:
                raise ValueError(
                    f"Expected {self.config.time_lag_num_features} lag features, got {lag_features.size(-1)}"
                )

        # Project features
        hidden_states, market_states = self.feature_projection(item_features, market_features)

        if self.item_id_embedding is not None:
            device = hidden_states.device
            item_indices = torch.arange(self.num_items, device=device).unsqueeze(0).expand(bsz, -1)  # (B, N)
            item_emb = self.item_id_embedding(item_indices)  # (B, N, He)
            gamma = torch.tanh(self.time_film_gamma(item_emb)) + 1.0  # (B, N, H_time)
            beta = self.time_film_beta(item_emb)  # (B, N, H_time)
            gamma = gamma.unsqueeze(2).expand(-1, -1, seq_len, -1)  # (B, N, L, H_time)
            beta = beta.unsqueeze(2).expand(-1, -1, seq_len, -1)
            hidden_states = hidden_states * gamma + beta

        if self.short_term_enhancer is not None:
            hidden_states = self.short_term_enhancer(hidden_states)

        attn_bias = None
        if self.time_lag_bias is not None and lag_features is not None:
            market_len = market_states.size(1)
            lag_market_len = lag_features.size(2)
            if lag_market_len != market_len:
                if market_len % lag_market_len != 0:
                    raise ValueError(
                        f"time_lag_features market length {lag_market_len} incompatible with market sequence length {market_len}"
                    )
                repeat_factor = market_len // lag_market_len
                lag_features = lag_features.repeat_interleave(repeat_factor, dim=2)
            bias_input = lag_features.to(hidden_states.dtype)
            bias = self.time_lag_bias(bias_input)
            attn_bias = bias.to(hidden_states.dtype)

        # Apply time transformer layers
        for layer in self.time_transformer_layers:
            hidden_states = layer(hidden_states, market_states, attn_bias=attn_bias)  # (B, N, L, H_time)

        # Pool over time dimension via learnable attention segments
        time_pooled = self.time_pooling(hidden_states)  # (B, N, H_time)

        # Project to space dimension
        space_input = self.time_to_space_proj(time_pooled)  # (B, N, H_space)
        space_input = self.dropout(space_input)

        # Apply space transformer layers
        for layer in self.space_transformer_layers:
            space_input = layer(space_input)  # (B, N, H_space)

        # Final layer norm
        space_output = self.final_layer_norm(space_input)  # (B, N, H_space)
        space_output = self.dropout(space_output)

        # Per-item Quantile predictions (shared head across items)
        # For each item: [q(τ1), q(τ2), ..., q(τM)] in config.quantile_taus order
        per_item_raw = self.per_item_quantile_head(space_output)  # (B, N, q_per_item)
        batch_size, num_items, q_per_item = per_item_raw.size()
        output_params = per_item_raw.reshape(batch_size, num_items * q_per_item)  # (B, target_dim)

        loss = None
        if labels is not None:
            labels = labels.to(output_params.dtype)
            if labels.dim() != 2 or labels.size(1) != self.target_dim:
                raise ValueError(f"labels must have shape (batch_size, target_dim={self.target_dim})")
            # Build per-target tau vector aligned with the output layout
            taus_item = torch.tensor(self.config.quantile_taus, device=output_params.device, dtype=output_params.dtype)
            taus = taus_item.unsqueeze(0).unsqueeze(0).expand(batch_size, num_items, -1).reshape(batch_size, -1)

            diff = labels - output_params
            use_smooth = bool(getattr(self.config, "enable_smooth_quantile_loss", False))
            alpha = abs(float(getattr(self.config, "quantile_smooth_alpha", 0.0)))
            beta = abs(float(getattr(self.config, "quantile_huber_beta", 0.0)))

            if use_smooth or alpha > 0.0 or beta > 0.0:
                per_elem = self._smooth_huber_quantile_loss(diff, taus, alpha, beta)
            else:
                # Fallback to classic pinball loss when smoothing is disabled
                per_elem = torch.maximum(taus * diff, (taus - 1.0) * diff)

            reduction = getattr(self.config, 'quantile_loss_reduction', 'mean')
            if reduction == 'sum':
                loss = per_elem.sum() / diff.numel()
            else:
                loss = per_elem.mean()

            crossing_weight = max(float(getattr(self.config, "quantile_crossing_penalty_weight", 0.0)), 0.0)
            if crossing_weight > 0.0 and q_per_item > 1:
                # Penalise adjacent quantile crossings with a smooth squared hinge.
                per_item_preds = per_item_raw
                pairwise_delta = per_item_preds[..., :-1] - per_item_preds[..., 1:]
                crossings = F.relu(pairwise_delta)
                penalty = crossings.square().mean()
                loss = loss + crossing_weight * penalty

        return SequenceClassifierOutput(loss=loss, logits=output_params)

    @staticmethod
    def _smooth_positive_part(x: torch.Tensor, alpha: float) -> torch.Tensor:
        if alpha > 0.0:
            return F.softplus(x / alpha) * alpha
        return torch.relu(x)

    @staticmethod
    def _huber_positive_part(x: torch.Tensor, beta: float) -> torch.Tensor:
        if beta > 0.0:
            beta_t = x.new_full((), beta)
            quadratic = 0.5 * (x * x) / beta_t
            linear = x - 0.5 * beta_t
            return torch.where(x <= beta_t, quadratic, linear)
        return x

    def _smooth_huber_quantile_loss(
        self,
        diff: torch.Tensor,
        taus: torch.Tensor,
        alpha: float,
        beta: float,
    ) -> torch.Tensor:
        pos = self._smooth_positive_part(diff, alpha)
        neg = self._smooth_positive_part(-diff, alpha)
        pos = self._huber_positive_part(pos, beta)
        neg = self._huber_positive_part(neg, beta)
        return taus * pos + (1.0 - taus) * neg
