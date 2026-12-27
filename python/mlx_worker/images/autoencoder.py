"""Convolutional autoencoder between images and latents.

FLUX.2 and Z-Image use the same network with 32 and 16 latent channels. All
arrays are channels-last.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx import nn

from .kernels import group_statistics
from .weights import load_component, read_component, renamer

CHANNELS = (128, 256, 512, 512)
NORM_GROUPS = 32
NORM_EPS = 1e-6
SPATIAL_SCALE = 8

BAND_ROWS = 128
"""Rows a convolution handles at a time."""


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(NORM_GROUPS, channels, eps=NORM_EPS, pytorch_compatible=True)


def _normalize(norm: nn.GroupNorm, x: mx.array) -> mx.array:
    return norm(x.astype(mx.float32)).astype(x.dtype)


def _normalize_silu(norm: nn.GroupNorm, x: mx.array) -> mx.array:
    """Return ``silu(norm(x))`` computed in float32 without a float32 copy."""

    mean, variance = group_statistics(x)
    channels = x.shape[-1] // NORM_GROUPS
    scale = mx.repeat(mx.rsqrt(variance + NORM_EPS), channels) * norm.weight
    shift = norm.bias - mx.repeat(mean, channels) * scale
    return _affine_silu(x, scale, shift)


@mx.compile
def _affine_silu(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    y = x.astype(mx.float32) * scale + shift
    return (mx.sigmoid(y) * y).astype(x.dtype)


class _Convolution(nn.Conv2d):
    """3x3 convolution that keeps the size of the image.

    MLX's Winograd convolution holds a transformed copy of its whole input,
    2.3 GiB for 256 channels at 1024x1024. Bands of rows bound that copy.
    """

    def __init__(self, channels_in: int, channels_out: int) -> None:
        super().__init__(channels_in, channels_out, 3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        rows = x.shape[1]
        if rows <= BAND_ROWS:
            return super().__call__(x)
        bands = []
        for start in range(0, rows, BAND_ROWS):
            end = min(rows, start + BAND_ROWS)
            band = x[:, max(0, start - 1) : end + 1]
            edges = (int(start == 0), int(end == rows))
            band = mx.pad(band, ((0, 0), edges, (0, 0), (0, 0)))
            bands.append(mx.conv2d(band, self.weight, padding=(0, 1)) + self.bias)
            mx.eval(bands[-1])
        return mx.concatenate(bands, axis=1)


class _Residual(nn.Module):
    def __init__(self, channels_in: int, channels_out: int) -> None:
        super().__init__()
        self.norm1 = _norm(channels_in)
        self.conv1 = _Convolution(channels_in, channels_out)
        self.norm2 = _norm(channels_out)
        self.conv2 = _Convolution(channels_out, channels_out)
        if channels_in != channels_out:
            self.conv_shortcut = nn.Conv2d(channels_in, channels_out, 1)

    def __call__(self, x: mx.array) -> mx.array:
        hidden = self.conv1(_normalize_silu(self.norm1, x))
        hidden = self.conv2(_normalize_silu(self.norm2, hidden))
        output = hidden + (self.conv_shortcut(x) if "conv_shortcut" in self else x)
        mx.eval(output)
        return output


class _Attention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.group_norm = _norm(channels)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.Linear(channels, channels)

    def __call__(self, x: mx.array) -> mx.array:
        batch, height, width, channels = x.shape
        normed = _normalize(self.group_norm, x).reshape(batch, 1, -1, channels)
        output = mx.fast.scaled_dot_product_attention(
            self.to_q(normed),
            self.to_k(normed),
            self.to_v(normed),
            scale=channels**-0.5,
        )
        return x + self.to_out(output).reshape(batch, height, width, channels)


class _Middle(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.resnets = [_Residual(channels, channels), _Residual(channels, channels)]
        self.attentions = [_Attention(channels)]

    def __call__(self, x: mx.array) -> mx.array:
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class _Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = _Convolution(channels, channels)

    def __call__(self, x: mx.array) -> mx.array:
        output = self.conv(mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2))
        mx.eval(output)
        return output


class _Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(mx.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0))))


class _Stage(nn.Module):
    def __init__(
        self, channels_in: int, channels_out: int, layers: int, resample: str | None
    ) -> None:
        super().__init__()
        self.resnets = [
            _Residual(channels_in if index == 0 else channels_out, channels_out)
            for index in range(layers)
        ]
        if resample == "up":
            self.upsamplers = [_Upsample(channels_out)]
        elif resample == "down":
            self.downsamplers = [_Downsample(channels_out)]

    def __call__(self, x: mx.array) -> mx.array:
        for block in (
            *self.resnets,
            *self.get("upsamplers", ()),
            *self.get("downsamplers", ()),
        ):
            x = block(x)
        return x


class Decoder(nn.Module):
    """Turns latents into images with values around ``[-1, 1]``."""

    def __init__(self, latent_channels: int) -> None:
        super().__init__()
        widths = CHANNELS[::-1]
        self.conv_in = _Convolution(latent_channels, widths[0])
        self.mid_block = _Middle(widths[0])
        self.up_blocks = [
            _Stage(
                widths[max(0, index - 1)],
                width,
                layers=3,
                resample="up" if index < len(widths) - 1 else None,
            )
            for index, width in enumerate(widths)
        ]
        self.conv_norm_out = _norm(widths[-1])
        self.conv_out = _Convolution(widths[-1], 3)

    def __call__(self, latents: mx.array) -> mx.array:
        x = self.mid_block(self.conv_in(latents))
        for block in self.up_blocks:
            x = block(x)
        return self.conv_out(_normalize_silu(self.conv_norm_out, x))


class Encoder(nn.Module):
    """Turns images into the mean and log-variance of their latents."""

    def __init__(self, latent_channels: int) -> None:
        super().__init__()
        self.conv_in = _Convolution(3, CHANNELS[0])
        self.down_blocks = [
            _Stage(
                CHANNELS[max(0, index - 1)],
                width,
                layers=2,
                resample="down" if index < len(CHANNELS) - 1 else None,
            )
            for index, width in enumerate(CHANNELS)
        ]
        self.mid_block = _Middle(CHANNELS[-1])
        self.conv_norm_out = _norm(CHANNELS[-1])
        self.conv_out = _Convolution(CHANNELS[-1], 2 * latent_channels)

    def __call__(self, images: mx.array) -> mx.array:
        x = self.conv_in(images)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        return self.conv_out(_normalize_silu(self.conv_norm_out, x))


class _LatentStatistics(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.running_mean = mx.zeros((channels,))
        self.running_var = mx.ones((channels,))


class Autoencoder(nn.Module):
    """Image autoencoder of one checkpoint.

    Attributes:
        projects_latents: Whether 1x1 convolutions and channel statistics sit
            between the autoencoder and the transformer, as in FLUX.2.
    """

    def __init__(
        self, latent_channels: int, *, projects_latents: bool, encodes: bool
    ) -> None:
        super().__init__()
        self.projects_latents = projects_latents
        self.decoder = Decoder(latent_channels)
        if encodes:
            self.encoder = Encoder(latent_channels)
        if projects_latents:
            self.post_quant_conv = nn.Conv2d(latent_channels, latent_channels, 1)
            self.bn = _LatentStatistics(4 * latent_channels)
            if encodes:
                self.quant_conv = nn.Conv2d(2 * latent_channels, 2 * latent_channels, 1)

    def encode(self, images: mx.array) -> mx.array:
        """Return the latent means of ``(batch, height, width, 3)`` images."""

        moments = self.encoder(images)
        if self.projects_latents:
            moments = self.quant_conv(moments)
        return mx.split(moments, 2, axis=-1)[0]

    def decode(self, latents: mx.array) -> mx.array:
        """Return images for ``(batch, height, width, channels)`` latents."""

        if self.projects_latents:
            latents = self.post_quant_conv(latents)
        return self.decoder(latents)


def load_autoencoder(
    folder: Path,
    latent_channels: int,
    *,
    projects_latents: bool,
    encodes: bool,
    dtype: mx.Dtype = mx.bfloat16,
) -> Autoencoder:
    """Load a checkpoint's autoencoder, with its encoder only when needed."""

    rename = renamer(
        (
            (r"\.to_out\.0\.", ".to_out."),
            (r"\.(conv_in|conv_out)\.conv(2d)?\.", r".\1."),
            (r"\.conv_norm_out\.norm\.", ".conv_norm_out."),
        ),
        drop=r"num_batches_tracked" if encodes else r"^encoder\.|^quant_conv\.|tracked",
    )
    model = Autoencoder(
        latent_channels, projects_latents=projects_latents, encodes=encodes
    )
    load_component(model, read_component(folder, rename, dtype))
    return model
