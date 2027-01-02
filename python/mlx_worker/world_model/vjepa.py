"""Native MLX modules for V-JEPA 2, V-JEPA 2-AC, and V-JEPA 2.1."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
from mlx import nn

from .checkpoint import ACPredictorConfig, MaskedPredictorConfig, WorldModelConfig
from .rope import (
    apply_3d_rope,
    build_action_block_causal_mask,
    rotate_queries_or_keys,
    separate_positions,
)


def _rope_dims(head_dim: int) -> tuple[int, int, int]:
    part = 2 * ((head_dim // 3) // 2)
    return part, part, part


def _gather_tokens(tokens: mx.array, indices: mx.array) -> mx.array:
    """Gather ``(B, K, D)`` tokens from ``(B, N, D)`` at ``(B, K)`` indices."""

    batch_size = tokens.shape[0]
    batch_idx = mx.arange(batch_size)[:, None]
    return tokens[batch_idx, indices]


class PatchEmbed3D(nn.Module):
    """3D spatio-temporal patch projection using MLX ``Conv3d``."""

    def __init__(
        self,
        in_chans: int,
        embed_dim: int,
        tubelet_size: int,
        patch_size: int,
    ) -> None:
        super().__init__()
        self.tubelet_size = tubelet_size
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
            bias=True,
        )

    def __call__(self, video_ndhwc: mx.array) -> mx.array:
        out = self.proj(video_ndhwc)
        batch_size = out.shape[0]
        return out.reshape(batch_size, -1, out.shape[-1])


class GeluMLP(nn.Module):
    """Two-layer GELU feed-forward block."""

    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward block used by SiLU V-JEPA variants."""

    def __init__(
        self, in_features: int, hidden_features: int, *, wide_silu: bool = True
    ) -> None:
        super().__init__()
        swiglu_dim = hidden_features
        if wide_silu:
            swiglu_dim = int(2 * hidden_features / 3)
            swiglu_dim = (swiglu_dim + 7) // 8 * 8
        self.fc1 = nn.Linear(in_features, swiglu_dim, bias=True)
        self.fc2 = nn.Linear(in_features, swiglu_dim, bias=True)
        self.fc3 = nn.Linear(swiglu_dim, in_features, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc3(nn.silu(self.fc1(x)) * self.fc2(x))


class RopeAttention(nn.Module):
    """Multi-head 3D-RoPE self-attention with fused QKV projection."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        qkv_bias: bool,
        grid_size: int,
        interleaved_rope: bool,
        interpolate_rope: bool,
        pretrained_grid_size: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.d_dim, self.h_dim, self.w_dim = _rope_dims(self.head_dim)
        self.grid_size = grid_size
        self.interleaved_rope = interleaved_rope
        self.interpolate_rope = interpolate_rope
        self.pretrained_grid_size = pretrained_grid_size
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def __call__(
        self,
        x: mx.array,
        *,
        h_patches: int,
        w_patches: int,
        position_ids: mx.array | None = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)

        if position_ids is None:
            ids = mx.arange(seq_len)
        else:
            ids = mx.expand_dims(position_ids, axis=1)
        d_pos, h_pos, w_pos = separate_positions(ids, h_patches, w_patches)
        if self.interpolate_rope:
            h_pos = (
                h_pos
                * float(self.pretrained_grid_size - 1)
                / float(max(h_patches - 1, 1))
            )
            w_pos = (
                w_pos
                * float(self.pretrained_grid_size - 1)
                / float(max(w_patches - 1, 1))
            )

        q = apply_3d_rope(
            q,
            d_pos,
            h_pos,
            w_pos,
            self.d_dim,
            self.h_dim,
            self.w_dim,
            interleaved=self.interleaved_rope,
        )
        k = apply_3d_rope(
            k,
            d_pos,
            h_pos,
            w_pos,
            self.d_dim,
            self.h_dim,
            self.w_dim,
            interleaved=self.interleaved_rope,
        )
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.hidden_size)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm ViT transformer block with 3D-RoPE self-attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_hidden_dim: int,
        *,
        layer_norm_eps: float,
        qkv_bias: bool,
        grid_size: int,
        interleaved_rope: bool,
        interpolate_rope: bool,
        pretrained_grid_size: int,
        use_silu: bool,
        wide_silu: bool,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.attn = RopeAttention(
            hidden_size,
            num_heads,
            qkv_bias=qkv_bias,
            grid_size=grid_size,
            interleaved_rope=interleaved_rope,
            interpolate_rope=interpolate_rope,
            pretrained_grid_size=pretrained_grid_size,
        )
        self.norm2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp: nn.Module = (
            SwiGLUMLP(hidden_size, mlp_hidden_dim, wide_silu=wide_silu)
            if use_silu
            else GeluMLP(hidden_size, mlp_hidden_dim)
        )

    def __call__(
        self,
        x: mx.array,
        *,
        h_patches: int,
        w_patches: int,
        position_ids: mx.array | None = None,
    ) -> mx.array:
        x = x + self.attn(
            self.norm1(x),
            h_patches=h_patches,
            w_patches=w_patches,
            position_ids=position_ids,
        )
        return x + self.mlp(self.norm2(x))


@dataclass(frozen=True)
class EncoderResult:
    """Output of a V-JEPA encoder forward pass."""

    tokens: mx.array
    hierarchical_tokens: mx.array | None
    mode: str
    grid: tuple[int, int, int]


class VjepaEncoder(nn.Module):
    """Unified 3D-RoPE video/image encoder for V-JEPA 2, 2-AC, and 2.1."""

    def __init__(self, config: WorldModelConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed3D(
            config.in_chans,
            config.hidden_size,
            config.tubelet_size,
            config.patch_size,
        )
        self.patch_embed_img: PatchEmbed3D | None = (
            PatchEmbed3D(
                config.in_chans,
                config.hidden_size,
                1,
                config.patch_size,
            )
            if config.img_temporal_dim_size is not None
            else None
        )
        self.img_mod_embed: mx.array | None = (
            mx.zeros((1, 1, config.hidden_size)) if config.modality_embedding else None
        )
        self.video_mod_embed: mx.array | None = (
            mx.zeros((1, 1, config.hidden_size)) if config.modality_embedding else None
        )
        self.blocks = [
            TransformerBlock(
                config.hidden_size,
                config.num_attention_heads,
                config.mlp_hidden_dim,
                layer_norm_eps=config.layer_norm_eps,
                qkv_bias=config.qkv_bias,
                grid_size=config.grid_size,
                interleaved_rope=config.interleaved_rope,
                interpolate_rope=config.interpolate_rope,
                pretrained_grid_size=config.pretrained_grid_size,
                use_silu=config.use_silu,
                wide_silu=config.wide_silu,
            )
            for _ in range(config.num_hidden_layers)
        ]
        if config.hierarchical_layers:
            self.norms_block: list[nn.LayerNorm] = [
                nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
                for _ in config.hierarchical_layers
            ]
            self.layernorm: nn.LayerNorm | None = None
        else:
            self.norms_block = []
            self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def __call__(
        self,
        video_ndhwc: mx.array,
        *,
        return_hierarchical: bool = False,
        context_indices: mx.array | None = None,
    ) -> EncoderResult:
        """Encode ``(B, T, H, W, C)`` frames into patch tokens."""

        dtype = self.patch_embed.proj.weight.dtype
        video = video_ndhwc.astype(dtype)
        num_frames = video.shape[1]
        height = video.shape[2]
        width = video.shape[3]
        h_patches = height // self.config.patch_size
        w_patches = width // self.config.patch_size

        is_image = (
            self.patch_embed_img is not None
            and self.config.img_temporal_dim_size is not None
            and num_frames == self.config.img_temporal_dim_size
        )
        if is_image and self.patch_embed_img is not None:
            tokens = self.patch_embed_img(video)
            t_patches = num_frames
            mode = "image"
        else:
            if num_frames < self.config.tubelet_size:
                repeats = self.config.tubelet_size - num_frames
                pad = mx.repeat(video[:, -1:, :, :, :], repeats, axis=1)
                video = mx.concatenate([video, pad], axis=1)
                num_frames = video.shape[1]
            elif num_frames % self.config.tubelet_size != 0:
                rem = self.config.tubelet_size - (num_frames % self.config.tubelet_size)
                pad = mx.repeat(video[:, -1:, :, :, :], rem, axis=1)
                video = mx.concatenate([video, pad], axis=1)
                num_frames = video.shape[1]
            tokens = self.patch_embed(video)
            t_patches = num_frames // self.config.tubelet_size
            mode = "video"

        if self.img_mod_embed is not None and self.video_mod_embed is not None:
            mod = self.img_mod_embed if mode == "image" else self.video_mod_embed
            tokens = tokens + mod.astype(tokens.dtype)

        position_ids: mx.array | None = None
        if context_indices is not None:
            tokens = _gather_tokens(tokens, context_indices)
            position_ids = context_indices

        hier_layers = self.config.hierarchical_layers
        distill_set = set(self.config.distillation_layers)
        hier_outputs: list[mx.array] = []
        hidden = tokens
        for index, block in enumerate(self.blocks):
            hidden = block(
                hidden,
                h_patches=h_patches,
                w_patches=w_patches,
                position_ids=position_ids,
            )
            if return_hierarchical and index in distill_set:
                norm_idx = hier_layers.index(index)
                hier_outputs.append(self.norms_block[norm_idx](hidden))

        if self.norms_block:
            last = self.norms_block[-1](hidden)
        else:
            assert self.layernorm is not None
            last = self.layernorm(hidden)

        hierarchical = (
            mx.concatenate(hier_outputs, axis=-1)
            if return_hierarchical and hier_outputs
            else None
        )
        return EncoderResult(
            tokens=last,
            hierarchical_tokens=hierarchical,
            mode=mode,
            grid=(t_patches, h_patches, w_patches),
        )


class ACRoPEAttention(nn.Module):
    """Action-conditioned 3D-RoPE self-attention for V-JEPA 2-AC."""

    def __init__(self, hidden_size: int, num_heads: int, *, grid_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.d_dim, self.h_dim, self.w_dim = _rope_dims(self.head_dim)
        self.grid_size = grid_size
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def __call__(
        self,
        x: mx.array,
        *,
        attn_mask: mx.array,
        num_frames: int,
        h_patches: int,
        w_patches: int,
        cond_tokens: int,
    ) -> mx.array:
        batch_size, seq_len, channels = x.shape
        tokens_per_frame = cond_tokens + h_patches * w_patches
        grouped = x.reshape(batch_size, num_frames, tokens_per_frame, channels)

        cond = grouped[:, :, :cond_tokens, :]
        frames = grouped[:, :, cond_tokens:, :].reshape(
            batch_size, num_frames * h_patches * w_patches, channels
        )

        frame_ids = mx.arange(num_frames * h_patches * w_patches)
        d_pos, h_pos, w_pos = separate_positions(frame_ids, h_patches, w_patches)
        h_pos = h_pos * float(self.grid_size) / float(h_patches)
        w_pos = w_pos * float(self.grid_size) / float(w_patches)

        fqkv = self.qkv(frames).reshape(
            batch_size,
            num_frames * h_patches * w_patches,
            3,
            self.num_heads,
            self.head_dim,
        )
        fq = fqkv[:, :, 0].transpose(0, 2, 1, 3)
        fk = fqkv[:, :, 1].transpose(0, 2, 1, 3)
        fv = fqkv[:, :, 2].transpose(0, 2, 1, 3)
        fq = apply_3d_rope(
            fq,
            d_pos,
            h_pos,
            w_pos,
            self.d_dim,
            self.h_dim,
            self.w_dim,
            interleaved=False,
        )
        fk = apply_3d_rope(
            fk,
            d_pos,
            h_pos,
            w_pos,
            self.d_dim,
            self.h_dim,
            self.w_dim,
            interleaved=False,
        )

        cond_flat = cond.reshape(batch_size, num_frames * cond_tokens, channels)
        cqkv = self.qkv(cond_flat).reshape(
            batch_size, num_frames, cond_tokens, 3, self.num_heads, self.head_dim
        )
        cq = cqkv[:, :, :, 0].transpose(0, 3, 1, 2, 4)
        ck = cqkv[:, :, :, 1].transpose(0, 3, 1, 2, 4)
        cv = cqkv[:, :, :, 2].transpose(0, 3, 1, 2, 4)
        t_pos = mx.repeat(mx.arange(num_frames, dtype=mx.float32), cond_tokens)
        cq_flat = cq.reshape(
            batch_size, self.num_heads, num_frames * cond_tokens, self.head_dim
        )
        ck_flat = ck.reshape(
            batch_size, self.num_heads, num_frames * cond_tokens, self.head_dim
        )
        cq_rot = mx.concatenate(
            [
                rotate_queries_or_keys(
                    cq_flat[..., : self.d_dim], t_pos, interleaved=False
                ),
                cq_flat[..., self.d_dim :],
            ],
            axis=-1,
        ).reshape(batch_size, self.num_heads, num_frames, cond_tokens, self.head_dim)
        ck_rot = mx.concatenate(
            [
                rotate_queries_or_keys(
                    ck_flat[..., : self.d_dim], t_pos, interleaved=False
                ),
                ck_flat[..., self.d_dim :],
            ],
            axis=-1,
        ).reshape(batch_size, self.num_heads, num_frames, cond_tokens, self.head_dim)

        def merge(frame_t: mx.array, cond_t: mx.array) -> mx.array:
            ft = frame_t.reshape(
                batch_size,
                self.num_heads,
                num_frames,
                h_patches * w_patches,
                self.head_dim,
            )
            return mx.concatenate([cond_t, ft], axis=3).reshape(
                batch_size, self.num_heads, seq_len, self.head_dim
            )

        q = merge(fq, cq_rot)
        k = merge(fk, ck_rot)
        v = merge(fv, cv)

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=attn_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, channels)
        return self.proj(out)


class ACBlock(nn.Module):
    """Single transformer block of the action-conditioned world predictor."""

    def __init__(self, config: ACPredictorConfig) -> None:
        super().__init__()
        dim = config.predictor_embed_dim
        mlp_dim = round(dim * config.mlp_ratio)
        self.norm1 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.attn = ACRoPEAttention(dim, config.num_heads, grid_size=config.grid_size)
        self.norm2 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.mlp: nn.Module = (
            SwiGLUMLP(dim, mlp_dim, wide_silu=config.wide_silu)
            if config.use_silu
            else GeluMLP(dim, mlp_dim)
        )

    def __call__(
        self,
        x: mx.array,
        *,
        attn_mask: mx.array,
        num_frames: int,
        h_patches: int,
        w_patches: int,
        cond_tokens: int,
    ) -> mx.array:
        x = x + self.attn(
            self.norm1(x),
            attn_mask=attn_mask,
            num_frames=num_frames,
            h_patches=h_patches,
            w_patches=w_patches,
            cond_tokens=cond_tokens,
        )
        return x + self.mlp(self.norm2(x))


class VjepaACPredictor(nn.Module):
    """Frame-causal 7-DoF action-conditioned predictor (V-JEPA 2-AC)."""

    def __init__(self, config: ACPredictorConfig) -> None:
        super().__init__()
        self.config = config
        dim = config.predictor_embed_dim
        self.predictor_embed = nn.Linear(config.embed_dim, dim, bias=True)
        self.action_encoder = nn.Linear(config.action_dim, dim, bias=True)
        self.state_encoder = nn.Linear(config.state_dim, dim, bias=True)
        self.extrinsics_encoder = nn.Linear(
            max(1, config.action_dim - 1), dim, bias=True
        )
        self.predictor_blocks = [ACBlock(config) for _ in range(config.depth)]
        self.predictor_norm = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.predictor_proj = nn.Linear(dim, config.embed_dim, bias=True)

    def __call__(
        self,
        context_tokens: mx.array,
        actions: mx.array,
        states: mx.array,
        *,
        h_patches: int | None = None,
        w_patches: int | None = None,
    ) -> mx.array:
        """Predict next-step latent tokens from context tokens, actions, and states."""

        dtype = self.predictor_embed.weight.dtype
        hp = h_patches or self.config.grid_size
        wp = w_patches or self.config.grid_size
        tokens_per_frame = hp * wp
        x = self.predictor_embed(context_tokens.astype(dtype))
        batch_size, total_tokens, dim = x.shape
        num_frames = total_tokens // tokens_per_frame

        a = mx.expand_dims(self.action_encoder(actions.astype(dtype)), axis=2)
        s = mx.expand_dims(self.state_encoder(states.astype(dtype)), axis=2)
        x = x.reshape(batch_size, num_frames, tokens_per_frame, dim)
        cond_tokens = 2
        x = mx.concatenate([a, s, x], axis=2).reshape(
            batch_size, num_frames * (cond_tokens + tokens_per_frame), dim
        )

        attn_mask = build_action_block_causal_mask(
            num_frames, hp, wp, cond_tokens, dtype=dtype
        )
        for block in self.predictor_blocks:
            x = block(
                x,
                attn_mask=attn_mask,
                num_frames=num_frames,
                h_patches=hp,
                w_patches=wp,
                cond_tokens=cond_tokens,
            )

        x = x.reshape(batch_size, num_frames, cond_tokens + tokens_per_frame, dim)
        x = x[:, :, cond_tokens:, :].reshape(
            batch_size, num_frames * tokens_per_frame, dim
        )
        return self.predictor_proj(self.predictor_norm(x))


class VjepaMaskedPredictor(nn.Module):
    """Masked-token latent predictor shared by V-JEPA 2 and V-JEPA 2.1."""

    def __init__(self, config: MaskedPredictorConfig) -> None:
        super().__init__()
        self.config = config
        dim = config.predictor_embed_dim
        if config.hierarchical_input_levels <= 1:
            self.predictor_embed_0 = nn.Linear(config.input_dim, dim, bias=True)
            self.predictor_embed_1: nn.Linear | None = None
        else:
            mid = config.input_dim // config.hierarchical_input_levels
            self.predictor_embed_0 = nn.Linear(config.input_dim, mid, bias=True)
            self.predictor_embed_1 = nn.Linear(mid, dim, bias=True)

        self.mask_tokens = [
            mx.zeros((1, 1, dim)) for _ in range(config.num_mask_tokens)
        ]
        self.img_mod_embed: mx.array | None = (
            mx.zeros((1, 1, dim)) if config.modality_embedding else None
        )
        self.video_mod_embed: mx.array | None = (
            mx.zeros((1, 1, dim)) if config.modality_embedding else None
        )
        mlp_dim = round(dim * config.mlp_ratio)
        self.blocks = [
            TransformerBlock(
                dim,
                config.num_heads,
                mlp_dim,
                layer_norm_eps=config.layer_norm_eps,
                qkv_bias=True,
                grid_size=config.grid_size,
                interleaved_rope=config.interleaved_rope,
                interpolate_rope=config.interpolate_rope,
                pretrained_grid_size=config.pretrained_grid_size,
                use_silu=config.use_silu,
                wide_silu=config.wide_silu,
            )
            for _ in range(config.depth)
        ]
        self.layernorm = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.proj = nn.Linear(dim, config.output_dim, bias=True)

    def __call__(
        self,
        context_tokens: mx.array,
        context_indices: mx.array,
        target_indices: mx.array,
        *,
        h_patches: int,
        w_patches: int,
        mode: str = "video",
        mask_index: int = 0,
    ) -> mx.array:
        """Predict latent representations for ``target_indices`` from context tokens."""

        dtype = self.predictor_embed_0.weight.dtype
        ctx = self.predictor_embed_0(context_tokens.astype(dtype))
        if self.predictor_embed_1 is not None:
            ctx = nn.silu(ctx) if self.config.use_silu else nn.gelu(ctx)
            ctx = self.predictor_embed_1(ctx)

        batch_size, num_ctx, _ = ctx.shape
        num_tgt = target_indices.shape[1]
        token = self.mask_tokens[mask_index % len(self.mask_tokens)].astype(dtype)
        tgt = mx.broadcast_to(token, (batch_size, num_tgt, token.shape[-1]))

        hidden = mx.concatenate([ctx, tgt], axis=1)
        pos_ids = mx.concatenate([context_indices, target_indices], axis=1)

        order = mx.argsort(pos_ids, axis=1)
        hidden = _gather_tokens(hidden, order)
        batch_idx = mx.arange(batch_size)[:, None]
        sorted_pos = pos_ids[batch_idx, order]

        if self.img_mod_embed is not None and self.video_mod_embed is not None:
            mod = self.img_mod_embed if mode == "image" else self.video_mod_embed
            hidden = hidden + mod.astype(dtype)

        for block in self.blocks:
            hidden = block(
                hidden,
                h_patches=h_patches,
                w_patches=w_patches,
                position_ids=sorted_pos,
            )

        hidden = self.layernorm(hidden)
        reverse = mx.argsort(order, axis=1)
        hidden = _gather_tokens(hidden, reverse)
        return self.proj(hidden[:, num_ctx:, :])
