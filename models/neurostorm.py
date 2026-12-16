"""
Our code is based on the following code.
https://docs.monai.io/en/stable/_modules/monai/networks/nets/swin_unetr.html#SwinUNETR
https://github.com/Transconnectome/SwiFT/blob/main/project/module/models/swin4d_transformer_ver7.py
"""

import itertools
import os
from typing import Optional, Sequence, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch.nn import LayerNorm
import random

from monai.networks.blocks import MLPBlock as Mlp

from monai.networks.layers import DropPath, trunc_normal_
from monai.utils import ensure_tuple_rep, look_up_option, optional_import
from mamba_ssm import Mamba, Mamba2

from .patchembedding import PatchEmbed
# from .redundant_dropout import redundant_dropout

rearrange, _ = optional_import("einops", name="rearrange")

__all__ = [
    "window_partition",
    "window_reverse",
    "WindowAttention4D",
    "SwinTransformerBlock4D",
    "PatchMergingV2",
    "MERGING_MODE",
    "BasicLayer",
    "NeuroSTORM",
    "TemporalZScoreNeuroSTORM",
    "NeuroSTORMMAE",
]


def window_partition(x, window_size):
    """window partition operation based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

    Partition tokens into their respective windows

     Args:
        x: input tensor (B, D, H, W, T, C)

        window_size: local window size.


    Returns:
        windows: (B*num_windows, window_size*window_size*window_size*window_size, C)
    """
    x_shape = x.size()

    b, d, h, w, t, c = x_shape
    x = x.view(
        b,
        d // window_size[0],  # number of windows in depth dimension
        window_size[0],  # window size in depth dimension
        h // window_size[1],  # number of windows in height dimension
        window_size[1],  # window size in height dimension
        w // window_size[2],  # number of windows in width dimension
        window_size[2],  # window size in width dimension
        t // window_size[3],  # number of windows in time dimension
        window_size[3],  # window size in time dimension
        c,
    )
    windows = (
        x.permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9)
        .contiguous()
        .view(-1, window_size[0] * window_size[1] * window_size[2] * window_size[3], c)
    )
    return windows


def window_partition_with_b(x, window_size):
    x_shape = x.size()

    b, d, h, w, t, c = x_shape
    x = x.view(
        b,
        d // window_size[0],  # number of windows in depth dimension
        window_size[0],  # window size in depth dimension
        h // window_size[1],  # number of windows in height dimension
        window_size[1],  # window size in height dimension
        w // window_size[2],  # number of windows in width dimension
        window_size[2],  # window size in width dimension
        t // window_size[3],  # number of windows in time dimension
        window_size[3],  # window size in time dimension
        c,
    )
    windows = (
        x.permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9)
        .contiguous()
        .view(b, -1, window_size[0] * window_size[1] * window_size[2] * window_size[3], c)
    )
    return windows


def window_reverse(windows, window_size, dims):
    """window reverse operation based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        windows: windows tensor (B*num_windows, window_size, window_size, C)
        window_size: local window size.
        dims: dimension values.

    Returns:
        x: (B, D, H, W, T, C)
    """

    b, d, h, w, t = dims
    x = windows.view(
        b,
        torch.div(d, window_size[0], rounding_mode="floor"),
        torch.div(h, window_size[1], rounding_mode="floor"),
        torch.div(w, window_size[2], rounding_mode="floor"),
        torch.div(t, window_size[3], rounding_mode="floor"),
        window_size[0],
        window_size[1],
        window_size[2],
        window_size[3],
        -1,
    )
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4, 8, 9).contiguous().view(b, d, h, w, t, -1)

    return x


def get_window_size(x_size, window_size, shift_size=None):
    """Computing window size based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        x_size: input size.
        window_size: local window size.
        shift_size: window shifting size.
    """

    use_window_size = list(window_size)
    if shift_size is not None:
        use_shift_size = list(shift_size)
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0

    if shift_size is None:
        return tuple(use_window_size)
    else:
        return tuple(use_window_size), tuple(use_shift_size)


def _build_strd_masks(window_size, l_spat: int, l_temp: int):
    """Precompute Ω_s(i) and Ω_t(i) boolean masks for a given 4D window.

    Ω_s(i) = { j : max(|d-d_i|, |h-h_i|, |w-w_i|) <= l_spat/2  AND  t_j = t_i  AND j != i }
    Ω_t(i) = { j : (d_j, h_j, w_j) = (d_i, h_i, w_i)           AND  |t_j - t_i| <= l_temp/2  AND j != i }

    Returns (mask_s, mask_t) each of shape [N, N] bool,  N = prod(window_size).
    """
    d, h, w, t = window_size
    # coord grid in raster order that matches window_partition's flat layout:
    # window_partition reshapes via permute(0,1,5,2,6,3,7,4,8,9) which flattens
    # as (d, h, w, t) with d fastest after the head. We need the per-token
    # (d,h,w,t) index. Empirically the flat index runs d->h->w->t fastest-last.
    coords = torch.stack(torch.meshgrid(
        torch.arange(d), torch.arange(h), torch.arange(w), torch.arange(t),
        indexing='ij'
    ), dim=-1).reshape(-1, 4)                         # [N, 4]
    di = coords[:, 0].unsqueeze(1) - coords[:, 0].unsqueeze(0)   # [N, N]
    hi = coords[:, 1].unsqueeze(1) - coords[:, 1].unsqueeze(0)
    wi = coords[:, 2].unsqueeze(1) - coords[:, 2].unsqueeze(0)
    ti = coords[:, 3].unsqueeze(1) - coords[:, 3].unsqueeze(0)
    half_s = l_spat // 2
    half_t = l_temp // 2
    eye = torch.eye(coords.size(0), dtype=torch.bool)
    spat_inside = (di.abs() <= half_s) & (hi.abs() <= half_s) & (wi.abs() <= half_s)
    mask_s = spat_inside & (ti == 0) & ~eye
    mask_t = (di == 0) & (hi == 0) & (wi == 0) & (ti.abs() <= half_t) & ~eye
    return mask_s, mask_t


class WindowAttention4D(nn.Module):
    """
    Window based multi-head self attention module with relative position bias based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Sequence[int],
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            num_heads: number of attention heads.
            window_size: local window size.
            qkv_bias: add a learnable bias to query, key, value.
            attn_drop: attention dropout rate.
            proj_drop: dropout rate of output.
        """

        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        mesh_args = torch.meshgrid.__kwdefaults__

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask):
        """Forward function.
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, N, N) or None
        """
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.to(attn.dtype).unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock4D(nn.Module):
    """
    Swin Transformer block based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Sequence[int],
        shift_size: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: str = "GELU",
        norm_layer: Type[LayerNorm] = nn.LayerNorm,
        use_checkpoint: bool = False,
        prompt_len: int = 0,
        use_strd: bool = False,
        strd_l_spat: int = 5,
        strd_l_temp: int = 5,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            num_heads: number of attention heads.
            window_size: local window size.
            shift_size: window shift size.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop: dropout rate.
            attn_drop: attention dropout rate.
            drop_path: stochastic depth rate.
            act_layer: activation layer.
            norm_layer: normalization layer.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
            prompt_len: number of learnable prompt tokens prepended to each window's
                Mamba input. 0 disables prompt tuning (default).
            use_strd: enable Spatiotemporal Redundancy Dropout (training-time only).
                Computes a pseudo-attention matrix from Mamba outputs and drops tokens
                that are highly redundant in their spatial+temporal neighborhood.
            strd_l_spat: cubic neighborhood edge length for spatial redundancy (default 5).
            strd_l_temp: temporal neighborhood edge length (default 5).
        """

        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint
        self.prompt_len = int(prompt_len)
        self.use_strd = bool(use_strd)
        self.strd_l_spat = int(strd_l_spat)
        self.strd_l_temp = int(strd_l_temp)

        self.norm1 = norm_layer(dim)

        self.mamba = Mamba(
                d_model=dim, # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,    # Local convolution width
                expand=2,    # Block expansion factor
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(hidden_size=dim, mlp_dim=mlp_hidden_dim, act=act_layer, dropout_rate=drop, dropout_mode="swin")

        # Task-specific Prompt Tuning (TPT): one learnable prefix per block, prepended
        # to each window's Mamba input. Backbone params can be frozen while these
        # prompts are trained for downstream task adaptation.
        if self.prompt_len > 0:
            self.prompt = nn.Parameter(torch.zeros(1, self.prompt_len, dim))
            trunc_normal_(self.prompt, std=0.02)
        else:
            self.register_parameter('prompt', None)

        # STRD: precompute window-local Ω_s / Ω_t neighborhood masks once.
        # The window has fixed shape (d, h, w, t) = window_size, so the masks are
        # constant across forward passes. Stored as bool buffers (no grad).
        if self.use_strd:
            mask_s, mask_t = _build_strd_masks(window_size, self.strd_l_spat, self.strd_l_temp)
            self.register_buffer('strd_mask_s', mask_s, persistent=False)
            self.register_buffer('strd_mask_t', mask_t, persistent=False)
            # Cached row-sums (broadcast in forward to save flops)
            self.register_buffer('strd_card_s', mask_s.sum(dim=-1).to(torch.float32), persistent=False)
            self.register_buffer('strd_card_t', mask_t.sum(dim=-1).to(torch.float32), persistent=False)

    def forward_part1(self, x, mask_matrix):
        b, d, h, w, t, c = x.shape
        window_size, shift_size = get_window_size((d, h, w, t), self.window_size, self.shift_size)
        x = self.norm1(x)
        pad_d0 = pad_h0 = pad_w0 = pad_t0 = 0
        pad_d1 = (window_size[0] - d % window_size[0]) % window_size[0]
        pad_h1 = (window_size[1] - h % window_size[1]) % window_size[1]
        pad_w1 = (window_size[2] - w % window_size[2]) % window_size[2]
        pad_t1 = (window_size[3] - t % window_size[3]) % window_size[3]
        x = F.pad(x, (0, 0, pad_t0, pad_t1, pad_w0, pad_w1, pad_h0, pad_h1, pad_d0, pad_d1))  # last tuple first in
        _, dp, hp, wp, tp, _ = x.shape
        dims = [b, dp, hp, wp, tp]
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(
                x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2], -shift_size[3]), dims=(1, 2, 3, 4)
            )
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        x_windows = window_partition(shifted_x, window_size)
        if self.prompt_len > 0 and self.prompt is not None:
            # prepend learnable prompt tokens to each window's Mamba input,
            # then strip them from the output so spatial structure is preserved
            prompt = self.prompt.expand(x_windows.size(0), -1, -1)
            x_windows = torch.cat([prompt, x_windows], dim=1)
            attn_windows = self.mamba(x_windows)
            attn_windows = attn_windows[:, self.prompt_len:, :]
        else:
            attn_windows = self.mamba(x_windows)

        # STRD (Spatiotemporal Redundancy Dropout): build a pseudo-attention from
        # the Mamba outputs, score per-token redundancy via paper Eq. (1)-(3), and
        # randomly zero highly-redundant tokens. Active during training only.
        if self.use_strd and self.training:
            attn_windows = self._apply_strd(attn_windows)

        attn_windows = attn_windows.view(-1, *(window_size + (c,)))
        shifted_x = window_reverse(attn_windows, window_size, dims)
        if any(i > 0 for i in shift_size):
            x = torch.roll(
                shifted_x, shifts=(shift_size[0], shift_size[1], shift_size[2], shift_size[3]), dims=(1, 2, 3, 4)
            )
        else:
            x = shifted_x

        if pad_d1 > 0 or pad_h1 > 0 or pad_w1 > 0 or pad_t1 > 0:
            x = x[:, :d, :h, :w, :t, :].contiguous()

        return x

    def forward_part2(self, x):
        x = self.drop_path(self.mlp(self.norm2(x)))
        return x

    def _apply_strd(self, h):
        """Spatiotemporal Redundancy Dropout (paper Eq. 1-3, Mamba-adapted).

        Args:
            h: Mamba output tokens, shape [B*nw, N, C], N = prod(window_size)

        Returns:
            tokens with high spatiotemporal redundancy stochastically zeroed
            (same shape; gradients flow through the multiplicative gate).
        """
        # 1. pseudo attention: similarity from Mamba outputs alone (no extra params)
        scale = h.size(-1) ** -0.5
        A_hat = torch.softmax(h @ h.transpose(-2, -1) * scale, dim=-1)        # [B*nw, N, N]

        mask_s = self.strd_mask_s                                              # [N, N] bool
        mask_t = self.strd_mask_t

        # 2. f_spat / f_temp: max attention inside each neighborhood
        # use masked_fill(-inf) so empty neighborhoods stay safely small (max → -inf, clamped)
        neg_inf = torch.finfo(A_hat.dtype).min
        f_spat = A_hat.masked_fill(~mask_s, neg_inf).max(dim=-1).values        # [B*nw, N]
        f_temp = A_hat.masked_fill(~mask_t, neg_inf).max(dim=-1).values
        f_spat = f_spat.clamp(min=0.0)
        f_temp = f_temp.clamp(min=0.0)

        # 3. row-sums over neighborhoods (denominators in Eq. 3)
        eps = 1e-8
        sum_s = (A_hat * mask_s).sum(dim=-1, keepdim=True)                     # [B*nw, N, 1]
        sum_t = (A_hat * mask_t).sum(dim=-1, keepdim=True)
        # 4. element-wise dropout probability W (Eq. 3)
        # Guard: where a neighborhood is empty, sum is 0 → avoid large values from /eps
        has_s = (self.strd_card_s > 0).unsqueeze(0).unsqueeze(-1)              # [1, N, 1]
        has_t = (self.strd_card_t > 0).unsqueeze(0).unsqueeze(-1)
        term_s = torch.where(has_s, f_temp.unsqueeze(-1) * A_hat / (sum_s + eps),
                             torch.zeros_like(A_hat))
        term_t = torch.where(has_t, f_spat.unsqueeze(-1) * A_hat / (sum_t + eps),
                             torch.zeros_like(A_hat))
        W = (0.5 * (term_s + term_t)).clamp(0.0, 1.0)

        # 5. aggregate to per-token redundancy score, then Bernoulli-drop those tokens.
        # Paper drops attention elements; Mamba has no attention to drop, so we drop
        # the entire token if its summed redundancy is high. card_s+card_t is constant
        # per row so it's just a normalization.
        card = (self.strd_card_s + self.strd_card_t).clamp(min=1.0)            # [N]
        score = W.sum(dim=-1) / card.unsqueeze(0)                              # [B*nw, N]
        score = score.clamp(0.0, 1.0)
        keep = 1.0 - torch.bernoulli(score)                                    # [B*nw, N], 1 keep / 0 drop
        return h * keep.unsqueeze(-1)

    def forward(self, x, mask_matrix):
        shortcut = x
        if self.use_checkpoint:
            x = checkpoint.checkpoint(self.forward_part1, x, mask_matrix)
        else:
            x = self.forward_part1(x, mask_matrix)
        x = shortcut + self.drop_path(x)
        if self.use_checkpoint:
            x = x + checkpoint.checkpoint(self.forward_part2, x)
        else:
            x = x + self.forward_part2(x)
        return x


class PatchMergingV2(nn.Module):
    """
    Patch merging layer based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self, dim: int, norm_layer: Type[LayerNorm] = nn.LayerNorm, spatial_dims: int = 3, c_multiplier: int = 2
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            norm_layer: normalization layer.
            spatial_dims: number of spatial dims.
        """

        super().__init__()
        self.dim = dim

        # Skip dimension reduction on the temporal dimension

        self.reduction = nn.Linear(8 * dim, c_multiplier * dim, bias=False)
        self.norm = norm_layer(8 * dim)

    def forward(self, x):
        x_shape = x.size()
        b, d, h, w, t, c = x_shape
        x = torch.cat([x[:, i::2, j::2, k::2, :, :] for i, j, k in itertools.product(range(2), range(2), range(2))], -1)

        x = self.norm(x)
        x = self.reduction(x)

        return x


class PatchExpanding(nn.Module):
    def __init__(
        self, dim: int, norm_layer: Type[LayerNorm] = nn.LayerNorm, spatial_dims: int = 3, c_multiplier: int = 2
    ) -> None:
        super().__init__()
        self.dim = dim

        self.expand = nn.Linear(dim, c_multiplier * c_multiplier * dim, bias=False)
        self.norm = norm_layer(dim // c_multiplier)

    def forward(self, x):
        x = self.expand(x)
        x = rearrange(x, 'B D H W T (P1 P2 P3 C) -> B (D P1) (H P2) (W P3) T C', P1=2, P2=2, P3=2)
        x = self.norm(x)

        return x


MERGING_MODE = {"mergingv2": PatchMergingV2}


def compute_mask(dims, window_size, shift_size, device):
    """Computing region masks based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer

     Args:
        dims: dimension values.
        window_size: local window size.
        shift_size: shift size.
        device: device.
    """

    cnt = 0

    d, h, w, t = dims
    img_mask = torch.zeros((1, d, h, w, t, 1), device=device)
    for d in slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None):
        for h in slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None):
            for w in slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None):
                for t in slice(-window_size[3]), slice(-window_size[3], -shift_size[3]), slice(-shift_size[3], None):
                    img_mask[:, d, h, w, t, :] = cnt
                    cnt += 1

    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.squeeze(-1)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

    return attn_mask


class BasicLayer(nn.Module):
    """
    Basic Swin Transformer layer in one stage based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: Sequence[int],
        drop_path: list,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer: Type[LayerNorm] = nn.LayerNorm,
        c_multiplier: int = 2,
        downsample: Optional[nn.Module] = None,
        use_checkpoint: bool = False,
        prompt_len: int = 0,
        use_strd: bool = False,
        strd_l_spat: int = 5,
        strd_l_temp: int = 5,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            depth: number of layers in each stage.
            num_heads: number of attention heads.
            window_size: local window size.
            drop_path: stochastic depth rate.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop: dropout rate.
            attn_drop: attention dropout rate.
            norm_layer: normalization layer.
            downsample: an optional downsampling layer at the end of the layer.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
            prompt_len: per-block learnable prompt length (0 disables).
            use_strd: enable Spatiotemporal Redundancy Dropout in every block.
            strd_l_spat: spatial neighborhood edge length.
            strd_l_temp: temporal neighborhood edge length.
        """

        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.no_shift = tuple(0 for i in window_size)
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock4D(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=self.no_shift if (i % 2 == 0) else self.shift_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                    prompt_len=prompt_len,
                    use_strd=use_strd,
                    strd_l_spat=strd_l_spat,
                    strd_l_temp=strd_l_temp,
                )
                for i in range(depth)
            ]
        )
        self.downsample = downsample
        if callable(self.downsample):
            self.downsample = downsample(
                dim=dim, norm_layer=norm_layer, spatial_dims=len(self.window_size), c_multiplier=c_multiplier
            )

    def forward(self, x):
        b, c, d, h, w, t = x.size()
        window_size, shift_size = get_window_size((d, h, w, t), self.window_size, self.shift_size)
        x = rearrange(x, "b c d h w t -> b d h w t c")
        dp = int(np.ceil(d / window_size[0])) * window_size[0]
        hp = int(np.ceil(h / window_size[1])) * window_size[1]
        wp = int(np.ceil(w / window_size[2])) * window_size[2]
        tp = int(np.ceil(t / window_size[3])) * window_size[3]
        attn_mask = compute_mask([dp, hp, wp, tp], window_size, shift_size, x.device)
        # attn_mask = redundant_dropout(attn_mask, 0.1)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = x.view(b, d, h, w, t, -1)
        if self.downsample is not None:
            x = self.downsample(x)
        x = rearrange(x, "b d h w t c -> b c d h w t")

        return x


class BasicLayerUp(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: Sequence[int],
        drop_path: list,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer: Type[LayerNorm] = nn.LayerNorm,
        c_multiplier: int = 2,
        upsample: Optional[nn.Module] = None,
        use_checkpoint: bool = False
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.no_shift = tuple(0 for i in window_size)
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock4D(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=self.no_shift if (i % 2 == 0) else self.shift_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint
                )
                for i in range(depth)
            ]
        )
        self.upsample = upsample
        if callable(self.upsample):
            self.upsample = upsample(
                dim=dim, norm_layer=norm_layer, spatial_dims=len(self.window_size), c_multiplier=c_multiplier
            )

    def forward(self, x):
        b, c, d, h, w, t = x.size()
        window_size, shift_size = get_window_size((d, h, w, t), self.window_size, self.shift_size)
        x = rearrange(x, "b c d h w t -> b d h w t c")
        dp = int(np.ceil(d / window_size[0])) * window_size[0]
        hp = int(np.ceil(h / window_size[1])) * window_size[1]
        wp = int(np.ceil(w / window_size[2])) * window_size[2]
        tp = int(np.ceil(t / window_size[3])) * window_size[3]
        attn_mask = compute_mask([dp, hp, wp, tp], window_size, shift_size, x.device)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = x.view(b, d, h, w, t, -1)
        if self.upsample is not None:
            x = self.upsample(x)
        x = rearrange(x, "b d h w t c -> b c d h w t")

        return x


# Basic layer for full attention,
# the only difference is that there is no window shifting
class BasicLayer_FullAttention(nn.Module):
    """
    Basic Swin Transformer layer in one stage based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: Sequence[int],
        drop_path: list,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer: Type[LayerNorm] = nn.LayerNorm,
        c_multiplier: int = 2,
        downsample: Optional[nn.Module] = None,
        use_checkpoint: bool = False,
        prompt_len: int = 0,
        use_strd: bool = False,
        strd_l_spat: int = 5,
        strd_l_temp: int = 5,
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            depth: number of layers in each stage.
            num_heads: number of attention heads.
            window_size: local window size.
            drop_path: stochastic depth rate.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop: dropout rate.
            attn_drop: attention dropout rate.
            norm_layer: normalization layer.
            downsample: an optional downsampling layer at the end of the layer.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
            prompt_len: per-block learnable prompt length (0 disables).
            use_strd: enable Spatiotemporal Redundancy Dropout in every block.
            strd_l_spat: spatial neighborhood edge length.
            strd_l_temp: temporal neighborhood edge length.
        """

        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.no_shift = tuple(0 for i in window_size)
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock4D(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=self.no_shift,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                    prompt_len=prompt_len,
                    use_strd=use_strd,
                    strd_l_spat=strd_l_spat,
                    strd_l_temp=strd_l_temp,
                )
                for i in range(depth)
            ]
        )
        self.downsample = downsample
        if callable(self.downsample):
            self.downsample = downsample(
                dim=dim, norm_layer=norm_layer, spatial_dims=len(self.window_size), c_multiplier=c_multiplier
            )

    def forward(self, x):
        b, c, d, h, w, t = x.size()
        window_size, shift_size = get_window_size((d, h, w, t), self.window_size, self.shift_size)
        x = rearrange(x, "b c d h w t -> b d h w t c")
        dp = int(np.ceil(d / window_size[0])) * window_size[0]
        hp = int(np.ceil(h / window_size[1])) * window_size[1]
        wp = int(np.ceil(w / window_size[2])) * window_size[2]
        tp = int(np.ceil(t / window_size[3])) * window_size[3]
        attn_mask = None
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = x.view(b, d, h, w, t, -1)
        if self.downsample is not None:
            x = self.downsample(x)
        x = rearrange(x, "b d h w t c -> b c d h w t")

        return x


class PositionalEmbedding(nn.Module):
    """
    Absolute positional embedding module
    """

    def __init__(
        self, dim: int, patch_dim: tuple
    ) -> None:
        """
        Args:
            dim: number of feature channels.
            patch_num: total number of patches per time frame
            time_num: total number of time frames
        """

        super().__init__()
        self.dim = dim
        self.patch_dim = patch_dim
        d, h, w, t = patch_dim
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, d, h, w, 1))
        self.time_embed = nn.Parameter(torch.zeros(1, dim, 1, 1, 1, t))

        
        trunc_normal_(self.pos_embed, std=0.02)
        
        trunc_normal_(self.time_embed, std=0.02)


    def forward(self, x):
        b, c, d, h, w, t = x.shape

        x = x + self.pos_embed
        # only add time_embed up to the time frame of the input in case the input size changes
        x = x + self.time_embed[:, :, :, :, :, :t]

        return x

class NeuroSTORM(nn.Module):
    """
    Swin Transformer based on: "Liu et al.,
    Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    <https://arxiv.org/abs/2103.14030>"
    https://github.com/microsoft/Swin-Transformer
    """

    def __init__(
        self,
        img_size: Tuple,
        in_chans: int,
        embed_dim: int,
        window_size: Sequence[int],
        first_window_size: Sequence[int],
        patch_size: Sequence[int],
        depths: Sequence[int],
        num_heads: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[LayerNorm] = nn.LayerNorm,
        patch_norm: bool = False,
        use_checkpoint: bool = False,
        spatial_dims: int = 4,
        c_multiplier: int = 2,
        last_layer_full_MSA: bool = False,
        downsample="mergingv2",
        num_classes=2,
        prompt_len: int = 0,
        **kwargs,
    ) -> None:
        """
        Args:
            in_chans: dimension of input channels.
            embed_dim: number of linear projection output channels.
            window_size: local window size.
            patch_size: patch size.
            depths: number of layers in each stage.
            num_heads: number of attention heads.
            mlp_ratio: ratio of mlp hidden dim to embedding dim.
            qkv_bias: add a learnable bias to query, key, value.
            drop_rate: dropout rate.
            attn_drop_rate: attention dropout rate.
            drop_path_rate: stochastic depth rate.
            norm_layer: normalization layer.
            patch_norm: add normalization after patch embedding.
            use_checkpoint: use gradient checkpointing for reduced memory usage.
            spatial_dims: spatial dimension.
            downsample: module used for downsampling, available options are `"mergingv2"`, `"merging"` and a
                user-specified `nn.Module` following the API defined in :py:class:`monai.networks.nets.PatchMerging`.
                The default is currently `"merging"` (the original version defined in v0.9.0).


            c_multiplier: multiplier for the feature length after patch merging
        """

        super().__init__()
        img_size = ensure_tuple_rep(img_size, spatial_dims)
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.window_size = window_size
        self.first_window_size = first_window_size
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=self.patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,  # type: ignore
            flatten=False,
            spatial_dims=spatial_dims,
        )
        grid_size = self.patch_embed.grid_size
        self.grid_size = grid_size
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        #patch_num = int((img_size[0]/patch_size[0]) * (img_size[1]/patch_size[1]) * (img_size[2]/patch_size[2]))
        #time_num = int(img_size[3]/patch_size[3])
        patch_dim =  ((img_size[0]//patch_size[0]), (img_size[1]//patch_size[1]), (img_size[2]//patch_size[2]), (img_size[3]//patch_size[3]))

        #print img, patch size, patch dim
        self.pos_embeds = nn.ModuleList()
        pos_embed_dim = embed_dim
        for i in range(self.num_layers):
            self.pos_embeds.append(PositionalEmbedding(pos_embed_dim, patch_dim))
            pos_embed_dim = pos_embed_dim * c_multiplier
            patch_dim = (patch_dim[0]//2, patch_dim[1]//2, patch_dim[2]//2, patch_dim[3])

        # build layer
        self.layers = nn.ModuleList()
        down_sample_mod = look_up_option(downsample, MERGING_MODE) if isinstance(downsample, str) else downsample
    
        layer = BasicLayer(
            dim=int(embed_dim),
            depth=depths[0],
            num_heads=num_heads[0],
            window_size=self.first_window_size,
            drop_path=dpr[sum(depths[:0]) : sum(depths[: 0 + 1])],
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            norm_layer=norm_layer,
            c_multiplier=c_multiplier,
            downsample=down_sample_mod if 0 < self.num_layers - 1 else None,
            use_checkpoint=use_checkpoint,
            prompt_len=prompt_len,
        )
        self.layers.append(layer)

        # exclude last layer
        for i_layer in range(1, self.num_layers - 1):
            layer = BasicLayer(
                dim=int(embed_dim * (c_multiplier**i_layer)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=self.window_size,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                c_multiplier=c_multiplier,
                downsample=down_sample_mod if i_layer < self.num_layers - 1 else None,
                use_checkpoint=use_checkpoint,
                prompt_len=prompt_len,
            )
            self.layers.append(layer)

        if not last_layer_full_MSA:
            layer = BasicLayer(
                dim=int(embed_dim * c_multiplier ** (self.num_layers - 1)),
                depth=depths[(self.num_layers - 1)],
                num_heads=num_heads[(self.num_layers - 1)],
                window_size=self.window_size,
                drop_path=dpr[sum(depths[: (self.num_layers - 1)]) : sum(depths[: (self.num_layers - 1) + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                c_multiplier=c_multiplier,
                downsample=None,
                use_checkpoint=use_checkpoint,
                prompt_len=prompt_len,
            )
            self.layers.append(layer)

        else:
            #################Full MSA for last layer#####################

            self.last_window_size = (
                self.grid_size[0] // int(2 ** (self.num_layers - 1)),
                self.grid_size[1] // int(2 ** (self.num_layers - 1)),
                self.grid_size[2] // int(2 ** (self.num_layers - 1)),
                self.window_size[3],
            )

            layer = BasicLayer_FullAttention(
                dim=int(embed_dim * c_multiplier ** (self.num_layers - 1)),
                depth=depths[(self.num_layers - 1)],
                num_heads=num_heads[(self.num_layers - 1)],
                # change the window size to the entire grid size
                window_size=self.last_window_size,
                drop_path=dpr[sum(depths[: (self.num_layers - 1)]) : sum(depths[: (self.num_layers - 1) + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                c_multiplier=c_multiplier,
                downsample=None,
                use_checkpoint=use_checkpoint,
                prompt_len=prompt_len,
            )
            self.layers.append(layer)

    def forward(self, x):
        x = x.float()
        # torch.Size([16, 1, 96, 96, 96, 20])
        x = self.patch_embed(x)
        # torch.Size([16, 36, 16, 16, 16, 20])
        x = self.pos_drop(x)

        for i in range(self.num_layers):
            x = self.pos_embeds[i](x)
            x = self.layers[i](x.contiguous())
            # torch.Size([16, 72, 8, 8, 8, 20])
            # torch.Size([16, 144, 4, 4, 4, 20])
            # torch.Size([16, 288, 2, 2, 2, 20])
            # torch.Size([16, 288, 2, 2, 2, 20])

        return x


def temporal_zscore(clip, eps=1e-6):
    """Per-voxel temporal z-score."""
    clip = clip.float()
    centered = clip - clip.mean(dim=-1, keepdim=True)
    scale = clip.std(dim=-1, keepdim=True, unbiased=False)
    normalized = torch.where(
        scale > eps, centered / scale.clamp_min(eps), torch.zeros_like(centered)
    )
    return normalized - normalized.mean(dim=-1, keepdim=True)


class TemporalZScoreNeuroSTORM(NeuroSTORM):
    """NeuroSTORM with temporal z-score input."""

    def forward(self, x):
        return super().forward(temporal_zscore(x))


class NeuroSTORMMAE(nn.Module):
    def __init__(
        self,
        img_size: Tuple,
        in_chans: int,
        embed_dim: int,
        window_size: Sequence[int],
        first_window_size: Sequence[int],
        patch_size: Sequence[int],
        depths: Sequence[int],
        num_heads: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[LayerNorm] = nn.LayerNorm,
        patch_norm: bool = False,
        use_checkpoint: bool = False,
        spatial_dims: int = 4,
        c_multiplier: int = 2,
        last_layer_full_MSA: bool = False,
        downsample="mergingv2",
        mask_ratio: float = 0.1,
        spatial_mask="random",
        time_mask="random",
        atlas_map_path=None,
        prompt_len: int = 0,
        use_strd: bool = False,
        strd_l_spat: int = 5,
        strd_l_temp: int = 5,
        **kwargs,
    ) -> None:
        super().__init__()
        img_size = ensure_tuple_rep(img_size, spatial_dims)
        self.mask_ratio = mask_ratio
        self.spatial_mask = spatial_mask
        self.time_mask = time_mask
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.window_size = window_size
        self.tube_window_size = [1, 1, 1, window_size[-1]]
        self.first_window_size = first_window_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=self.patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,  # type: ignore
            flatten=False,
            spatial_dims=spatial_dims,
        )
        window_volume = window_size[0] * window_size[1] * window_size[2] * window_size[3]
        self.mask_token = nn.Parameter(torch.zeros(embed_dim, dtype=torch.float32))
        self.window_mask_token = nn.Parameter(torch.zeros([window_volume, embed_dim], dtype=torch.float32))
        self.atlas_mask_token = nn.Parameter(torch.zeros(embed_dim, dtype=torch.float32))
        if atlas_map_path is not None:
            atlas_data = torch.load(atlas_map_path, weights_only=True)
            self.register_buffer('atlas_map', atlas_data['atlas_map'])
        else:
            self.atlas_map = None
        grid_size = self.patch_embed.grid_size
        self.grid_size = grid_size
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        #patch_num = int((img_size[0]/patch_size[0]) * (img_size[1]/patch_size[1]) * (img_size[2]/patch_size[2]))
        #time_num = int(img_size[3]/patch_size[3])
        patch_dim = ((img_size[0]//patch_size[0]), (img_size[1]//patch_size[1]), (img_size[2]//patch_size[2]), (img_size[3]//patch_size[3]))

        #print img, patch size, patch dim
        self.pos_embeds = nn.ModuleList()
        pos_embed_dim = embed_dim
        for i in range(self.num_layers):
            self.pos_embeds.append(PositionalEmbedding(pos_embed_dim, patch_dim))
            pos_embed_dim = pos_embed_dim * c_multiplier
            patch_dim = (patch_dim[0]//2, patch_dim[1]//2, patch_dim[2]//2, patch_dim[3])

        # build layer
        self.layers = nn.ModuleList()
        down_sample_mod = look_up_option(downsample, MERGING_MODE) if isinstance(downsample, str) else downsample
    
        layer = BasicLayer(
            dim=int(embed_dim),
            depth=depths[0],
            num_heads=num_heads[0],
            window_size=self.first_window_size,
            drop_path=dpr[sum(depths[:0]) : sum(depths[: 0 + 1])],
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            norm_layer=norm_layer,
            c_multiplier=c_multiplier,
            downsample=down_sample_mod if 0 < self.num_layers - 1 else None,
            use_checkpoint=use_checkpoint,
            prompt_len=prompt_len,
            use_strd=use_strd,
            strd_l_spat=strd_l_spat,
            strd_l_temp=strd_l_temp,
        )
        self.layers.append(layer)

        # exclude last layer
        for i_layer in range(1, self.num_layers - 1):
            layer = BasicLayer(
                dim=int(embed_dim * (c_multiplier**i_layer)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=self.window_size,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                c_multiplier=c_multiplier,
                downsample=down_sample_mod if i_layer < self.num_layers - 1 else None,
                use_checkpoint=use_checkpoint,
                prompt_len=prompt_len,
                use_strd=use_strd,
                strd_l_spat=strd_l_spat,
                strd_l_temp=strd_l_temp,
            )
            self.layers.append(layer)

        if not last_layer_full_MSA:
            layer = BasicLayer(
                dim=int(embed_dim * c_multiplier ** (self.num_layers - 1)),
                depth=depths[(self.num_layers - 1)],
                num_heads=num_heads[(self.num_layers - 1)],
                window_size=self.window_size,
                drop_path=dpr[sum(depths[: (self.num_layers - 1)]) : sum(depths[: (self.num_layers - 1) + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                c_multiplier=c_multiplier,
                downsample=None,
                use_checkpoint=use_checkpoint,
                prompt_len=prompt_len,
                use_strd=use_strd,
                strd_l_spat=strd_l_spat,
                strd_l_temp=strd_l_temp,
            )
            self.layers.append(layer)
        else:
            #################Full MSA for last layer#####################

            self.last_window_size = (
                self.grid_size[0] // int(2 ** (self.num_layers - 1)),
                self.grid_size[1] // int(2 ** (self.num_layers - 1)),
                self.grid_size[2] // int(2 ** (self.num_layers - 1)),
                self.window_size[3],
            )

            layer = BasicLayer_FullAttention(
                dim=int(embed_dim * c_multiplier ** (self.num_layers - 1)),
                depth=depths[(self.num_layers - 1)],
                num_heads=num_heads[(self.num_layers - 1)],
                # change the window size to the entire grid size
                window_size=self.last_window_size,
                drop_path=dpr[sum(depths[: (self.num_layers - 1)]) : sum(depths[: (self.num_layers - 1) + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                c_multiplier=c_multiplier,
                downsample=None,
                use_checkpoint=use_checkpoint,
                prompt_len=prompt_len,
                use_strd=use_strd,
                strd_l_spat=strd_l_spat,
                strd_l_temp=strd_l_temp,
            )
            self.layers.append(layer)
        
        self.first_patch_expanding = PatchExpanding(dim=embed_dim * 2 ** (len(depths) - 1), norm_layer=norm_layer)
        # build up layer
        self.layers_up = nn.ModuleList()
        
        for i_layer in range(self.num_layers-1):
            i_layer = len(depths) - i_layer - 2
            layer = BasicLayerUp(
                dim=int(embed_dim * (c_multiplier**i_layer)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=self.window_size,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                c_multiplier=c_multiplier,
                upsample=PatchExpanding if i_layer > 0 else None,
                use_checkpoint=use_checkpoint
            )
            self.layers_up.append(layer)
        self.norm_up = norm_layer(embed_dim)
        self.decoder_pred = nn.Linear(embed_dim * 2 ** (len(depths) - 1) // 8, patch_size[0] ** 3 * in_chans, bias=True)

    def random_masking(self, sequence):
        """
        Apply masking to the input sequence.

        Args:
            sequence: Input tensor of shape (B, C, D, H, W, T)
                     where D, H, W are spatial dimensions and T is time dimension

        Returns:
            new_sequence: Masked sequence
            overall_mask: Binary mask indicating masked positions

        Masking strategies:
            - spatial_mask: 'random', 'window', or 'atlas'
            - time_mask: 'random' or 'tube'
        """
        input_device = sequence.device
        if self.spatial_mask == 'random' and self.time_mask == 'random':
            # Fully random masking: flatten all spatial and temporal tokens, then randomly mask
            sequence = rearrange(sequence, 'B C D H W T -> B D H W T C')
            B, D, H, W, T, C = sequence.shape
            sequence = rearrange(sequence, 'B D H W T C -> B (D H W T) C')
            B, N, C = sequence.shape

            overall_mask = np.zeros([B, N])
            for i in range(B):
                num_mask = int(N * self.mask_ratio)
                num_unmask = N - num_mask
                mask = np.hstack([
                    np.zeros(num_unmask),
                    np.ones(num_mask),
                ])
                np.random.shuffle(mask)
                overall_mask[i, :] = mask

            overall_mask = torch.from_numpy(overall_mask).to(torch.bool).to(sequence.device)
            sequence = rearrange(sequence, 'B N C -> (B N) C')
            overall_mask_flat = rearrange(overall_mask, 'B N -> (B N)')
            mask_token = self.mask_token.to(sequence.device, sequence.dtype)
            sequence = sequence.clone()
            sequence[overall_mask_flat] = mask_token
            sequence = rearrange(sequence, '(B N) C -> B N C', B=B)
            overall_mask = rearrange(overall_mask, 'B N -> B N')
            sequence = rearrange(sequence, 'B (D H W T) C -> B D H W T C', D=D, H=H, W=W, T=T)
            new_sequence = rearrange(sequence, 'B D H W T C -> B C D H W T')

        elif self.spatial_mask == 'atlas' and self.time_mask == 'random':
            assert self.atlas_map is not None, "atlas_map must be loaded for atlas masking"
            sequence = rearrange(sequence, 'B C D H W T -> B D H W T C')
            B, D, H, W, T, C = sequence.shape

            unique_regions = torch.unique(self.atlas_map)
            unique_regions = unique_regions[unique_regions > 0]
            num_regions = len(unique_regions)
            num_mask = max(1, int(num_regions * self.mask_ratio))

            sequence = rearrange(sequence, 'B D H W T C -> B (D H W T) C')
            N = D * H * W * T
            overall_mask = np.zeros([B, N])

            for i in range(B):
                perm = torch.randperm(num_regions)[:num_mask]
                selected = unique_regions[perm]
                spatial = torch.zeros(D, H, W, dtype=torch.bool)
                for r in selected:
                    spatial |= (self.atlas_map == r)
                full_mask = spatial.unsqueeze(-1).expand(D, H, W, T).reshape(-1)
                overall_mask[i] = full_mask.numpy()

            overall_mask = torch.from_numpy(overall_mask).to(torch.bool).to(sequence.device)
            sequence = rearrange(sequence, 'B N C -> (B N) C')
            overall_mask_flat = rearrange(overall_mask, 'B N -> (B N)')
            atlas_mask_token = self.atlas_mask_token.to(sequence.device, sequence.dtype)
            sequence = sequence.clone()
            sequence[overall_mask_flat] = atlas_mask_token
            overall_mask = rearrange(overall_mask, 'B N -> B N')
            new_sequence = rearrange(sequence, '(B D H W T) C -> B C D H W T', B=B, D=D, H=H, W=W, T=T)

        elif self.spatial_mask == 'window' and self.time_mask == 'random':
            # Window-level masking: partition into windows, then randomly mask entire windows
            sequence = rearrange(sequence, 'B C D H W T -> B D H W T C')
            B, D, H, W, T, C = sequence.shape
            dims = (B, D, H, W, T)
            windows = window_partition_with_b(sequence, self.window_size)
            B, N, window_volume, D = windows.shape

            overall_mask = np.zeros([B, N])
            for i in range(B):
                num_mask = int(N * self.mask_ratio)
                num_unmask = N - num_mask
                mask = np.hstack([
                    np.zeros(num_unmask),
                    np.ones(num_mask),
                ])
                np.random.shuffle(mask)
                overall_mask[i, :] = mask

            overall_mask = torch.from_numpy(overall_mask).to(torch.bool).to(windows.device)
            windows = rearrange(windows, 'B N W C -> (B N) W C')
            overall_mask_flat = rearrange(overall_mask, 'B N -> (B N)')
            window_mask_token = self.window_mask_token.to(windows.device, windows.dtype)
            windows = windows.clone()
            windows[overall_mask_flat] = window_mask_token
            overall_mask = rearrange(overall_mask, 'B N -> B N')
            new_sequence = window_reverse(windows, self.window_size, dims)
            new_sequence = rearrange(new_sequence, 'B D H W T C -> B C D H W T')

        elif self.spatial_mask == 'random' and self.time_mask == 'tube':
            # Tube masking: mask along temporal dimension (spatial location fixed, all time steps masked)
            sequence = rearrange(sequence, 'B C D H W T -> B D H W T C')
            B, D, H, W, T, C = sequence.shape
            dims = (B, D, H, W, T)
            windows = window_partition_with_b(sequence, self.tube_window_size)
            B, N, window_volume, _ = windows.shape

            overall_mask = np.zeros([B, N])
            for i in range(B):
                num_mask = int(N * self.mask_ratio)
                num_unmask = N - num_mask
                mask = np.hstack([
                    np.zeros(num_unmask),
                    np.ones(num_mask),
                ])
                np.random.shuffle(mask)
                overall_mask[i, :] = mask

            overall_mask = torch.from_numpy(overall_mask).to(torch.bool).to(windows.device)
            windows = rearrange(windows, 'B N W C -> (B N) W C')
            overall_mask_flat = rearrange(overall_mask, 'B N -> (B N)')
            mask_token = self.mask_token.to(windows.device, windows.dtype)
            windows = windows.clone()
            windows[overall_mask_flat] = mask_token
            new_sequence = window_reverse(windows, self.tube_window_size, dims)
            new_sequence = rearrange(new_sequence, 'B D H W T C -> B C D H W T')

        elif self.spatial_mask == 'atlas' and self.time_mask == 'tube':
            assert self.atlas_map is not None, "atlas_map must be loaded for atlas masking"
            sequence = rearrange(sequence, 'B C D H W T -> B D H W T C')
            B, D, H, W, T, C = sequence.shape

            unique_regions = torch.unique(self.atlas_map)
            unique_regions = unique_regions[unique_regions > 0]
            num_regions = len(unique_regions)
            num_mask = max(1, int(num_regions * self.mask_ratio))

            sequence = rearrange(sequence, 'B D H W T C -> B (D H W T) C')
            N = D * H * W * T
            overall_mask = np.zeros([B, N])

            for i in range(B):
                perm = torch.randperm(num_regions)[:num_mask]
                selected = unique_regions[perm]
                spatial = torch.zeros(D, H, W, dtype=torch.bool)
                for r in selected:
                    spatial |= (self.atlas_map == r)
                full_mask = spatial.unsqueeze(-1).expand(D, H, W, T).reshape(-1)
                overall_mask[i] = full_mask.numpy()

            overall_mask = torch.from_numpy(overall_mask).to(torch.bool).to(sequence.device)
            sequence = rearrange(sequence, 'B N C -> (B N) C')
            overall_mask_flat = rearrange(overall_mask, 'B N -> (B N)')
            atlas_mask_token = self.atlas_mask_token.to(sequence.device, sequence.dtype)
            sequence = sequence.clone()
            sequence[overall_mask_flat] = atlas_mask_token
            overall_mask = rearrange(overall_mask, 'B N -> B N')
            new_sequence = rearrange(sequence, '(B D H W T) C -> B C D H W T', B=B, D=D, H=H, W=W, T=T)

        elif self.spatial_mask == 'window' and self.time_mask == 'tube':
            # Spatial window + tube along time: mask 3D spatial windows for ALL time steps.
            sequence = rearrange(sequence, 'B C D H W T -> B D H W T C')
            B, D, H, W, T, C = sequence.shape
            dims = (B, D, H, W, T)
            win_size = [self.window_size[0], self.window_size[1], self.window_size[2], T]
            windows = window_partition_with_b(sequence, win_size)
            B, N, window_volume, _ = windows.shape

            overall_mask = np.zeros([B, N])
            for i in range(B):
                num_mask = int(N * self.mask_ratio)
                num_unmask = N - num_mask
                mask = np.hstack([
                    np.zeros(num_unmask),
                    np.ones(num_mask),
                ])
                np.random.shuffle(mask)
                overall_mask[i, :] = mask

            overall_mask = torch.from_numpy(overall_mask).to(torch.bool).to(windows.device)
            windows = rearrange(windows, 'B N W C -> (B N) W C')
            overall_mask_flat = rearrange(overall_mask, 'B N -> (B N)')
            mask_token = self.mask_token.to(windows.device, windows.dtype)
            windows = windows.clone()
            windows[overall_mask_flat] = mask_token
            new_sequence = window_reverse(windows, win_size, dims)
            new_sequence = rearrange(new_sequence, 'B D H W T C -> B C D H W T')

        else:
            raise ValueError(f"Invalid mask type: spatial_mask={self.spatial_mask}, time_mask={self.time_mask}")

        # Ensure output is on the same device as input
        new_sequence = new_sequence.to(input_device)
        overall_mask = overall_mask.to(input_device)

        return new_sequence, overall_mask

    def forward_encoder(self, x):
        x = self.patch_embed(x)
        # x = self.pos_drop(x)
        x, mask = self.random_masking(x)

        for i in range(self.num_layers):
            x = self.pos_embeds[i](x)
            x = self.layers[i](x.contiguous())
            # torch.Size([16, 72, 8, 8, 8, 20])
            # torch.Size([16, 144, 4, 4, 4, 20])
            # torch.Size([16, 288, 2, 2, 2, 20])
            # torch.Size([16, 288, 2, 2, 2, 20])

        return x, mask

    def forward_decoder(self, x):
        # torch.Size([16, 288, 2, 2, 2, 20])
        x = rearrange(x, 'B C D H W T -> B D H W T C')
        x = self.first_patch_expanding(x)
        x = rearrange(x, 'B D H W T C -> B C D H W T')
        # torch.Size([16, 144, 4, 4, 4, 20])

        for layer in self.layers_up:
            x = layer(x)

        x = rearrange(x, 'B C D H W T -> B D H W T C')
        x = self.norm_up(x)
        x = self.decoder_pred(x)
        x = rearrange(x, 'B D H W T (P1 P2 P3 C) -> B C (D P1) (H P2) (W P3) T', C=self.in_chans, P1=self.patch_size[0], P2=self.patch_size[1], P3=self.patch_size[2])

        return x
    
    def patchify(self, x):
        B, C, H, W, D, T = x.shape
        pH, pW, pD = self.grid_size
        sH, sW, sD, sT = self.patch_size
        embed_dim = self.patch_size[0] * self.patch_size[1] * self.patch_size[2] * self.patch_size[3]

        x = x.view(B, C, pH, sH, pW, sW, pD, sD, -1, sT)
        x = x.permute(0, 2, 4, 6, 8, 3, 5, 7, 9, 1).contiguous().view(-1, sH * sW * sD * sT * C)
        x = x.view(B, pH, pW, pD, -1, embed_dim).contiguous()

        return x
    
    def forward_loss(self, x, pred, mask):
        """
        Compute reconstruction loss for masked autoencoder.

        Args:
            x: Original input
            pred: Reconstructed output
            mask: Binary mask indicating masked positions

        Returns:
            loss: Mean squared error loss on masked positions
        """
        if self.spatial_mask == 'random' and self.time_mask == 'random':
            # For fully random masking, compute loss on flattened patches
            x_patch = self.patchify(x)
            pred_patch = self.patchify(pred)
            loss = (x_patch - pred_patch) ** 2
            loss = loss.mean(dim=-1)  # (B, pH, pW, pD, T)
            loss = rearrange(loss, 'B D H W T -> B (D H W T)')  # (B, N)
            loss = (loss * mask).sum() / mask.sum()
        elif self.spatial_mask == 'atlas':
            x_patch = self.patchify(x)
            pred_patch = self.patchify(pred)
            loss = (x_patch - pred_patch) ** 2
            loss = loss.mean(dim=-1)
            loss = rearrange(loss, 'B D H W T -> B (D H W T)')
            loss = (loss * mask.float()).sum() / mask.float().sum()
        elif self.spatial_mask == 'window' and self.time_mask == 'random':
            # For window masking, compute loss on window-partitioned patches
            x_patch = self.patchify(x)
            pred_patch = self.patchify(pred)
            x_windows = window_partition_with_b(x_patch, self.window_size)
            pred_windows = window_partition_with_b(pred_patch, self.window_size)
            loss = (x_windows - pred_windows) ** 2
            loss = loss.mean(dim=-1)
            loss = loss.mean(dim=-1)
            loss = (loss * mask).sum() / mask.sum()
        else:
            # Default loss computation for other masking strategies
            x_patch = self.patchify(x)
            pred_patch = self.patchify(pred)
            loss = (x_patch - pred_patch) ** 2
            loss = loss.mean(dim=-1)
            loss = loss.mean(dim=-1)
            loss = (loss * mask).sum() / mask.sum()

        return loss

    def forward(self, x):
        if type(x) == list:
            x = x[0]

        x = x.float()

        latent, mask = self.forward_encoder(x)
        pred = self.forward_decoder(latent)
        loss = self.forward_loss(x, pred, mask)

        return [pred, mask], loss
