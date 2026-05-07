from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import nn

from lerobot_policy_lam_plain.core_attention import ContinuousPositionBias, Transformer
from lerobot_policy_lam_plain.core_bottleneck import ContinuousLatentBottleneck


def pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return (value, value) if not isinstance(value, tuple) else value


@dataclass
class LatentStats:
    latent_std: float
    latent_abs_mean: float


class PlainLAMModel(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        quant_dim: int,
        image_size: int | tuple[int, int],
        patch_size: int | tuple[int, int],
        spatial_depth: int,
        temporal_depth: int,
        dim_head: int,
        heads: int,
        channels: int,
        attn_dropout: float,
        ff_dropout: float,
        code_seq_len: int,
        latent_ablation: str,
    ):
        super().__init__()
        if latent_ablation not in {"none", "permute_batch"}:
            raise ValueError(f"Unsupported latent_ablation={latent_ablation!r}.")

        self.image_size = pair(image_size)
        self.patch_size = pair(patch_size)
        self.code_seq_len = code_seq_len
        self.quant_dim = quant_dim
        self.latent_ablation = latent_ablation

        image_height, image_width = self.image_size
        patch_height, patch_width = self.patch_size
        if image_height % patch_height != 0 or image_width % patch_width != 0:
            raise ValueError(
                f"image_size={self.image_size} must be divisible by patch_size={self.patch_size}."
            )

        self.grid_h = image_height // patch_height
        self.grid_w = image_width // patch_width
        self.spatial_rel_pos_bias = ContinuousPositionBias(dim=dim, heads=heads)

        self.pixel_projection = nn.Sequential(
            Rearrange("b c 1 (h p1) (w p2) -> b 1 h w (c p1 p2)", p1=patch_height, p2=patch_width),
            nn.LayerNorm(channels * patch_height * patch_width),
            nn.Linear(channels * patch_height * patch_width, dim),
            nn.LayerNorm(dim),
        )
        self.enc_spatial_transformer = Transformer(
            depth=spatial_depth,
            dim=dim,
            dim_head=dim_head,
            heads=heads,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            peg=True,
            peg_causal=True,
        )
        self.enc_temporal_transformer = Transformer(
            depth=temporal_depth,
            dim=dim,
            dim_head=dim_head,
            heads=heads,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            peg=True,
            peg_causal=True,
        )
        self.bottleneck = ContinuousLatentBottleneck(
            dim=dim,
            latent_dim=quant_dim,
            code_seq_len=code_seq_len,
            grid_size=(self.grid_h, self.grid_w),
        )
        self.pixel_decoder = Transformer(
            depth=spatial_depth,
            dim=dim,
            dim_context=dim,
            dim_head=dim_head,
            heads=heads,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            peg=True,
            peg_causal=True,
            has_cross_attn=True,
        )
        self.pixel_to_pixels = nn.Sequential(
            nn.Linear(dim, channels * patch_height * patch_width),
            Rearrange("b 1 h w (c p1 p2) -> b c 1 (h p1) (w p2)", p1=patch_height, p2=patch_width),
        )

    @property
    def action_shape(self) -> tuple[int, int]:
        if self.code_seq_len == 2:
            return (2, 1)
        side = int(self.code_seq_len**0.5)
        if side * side != self.code_seq_len:
            raise ValueError("code_seq_len must be a square number or 2.")
        return (side, side)

    def _normalize_video_input(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim == 4:
            video = rearrange(video, "b c h w -> b c 1 h w")
        if video.ndim != 5:
            raise ValueError(f"Expected 5D video input [B,C,T,H,W], got {tuple(video.shape)}.")
        if video.shape[2] != 2:
            raise ValueError(f"Expected exactly 2 frames, got T={int(video.shape[2])}.")
        if tuple(video.shape[-2:]) != self.image_size:
            raise ValueError(f"Expected image size {self.image_size}, got {tuple(video.shape[-2:])}.")
        return video

    def _encode_frames(self, first_frame: torch.Tensor, last_frame: torch.Tensor) -> tuple[torch.Tensor, ...]:
        first_tokens = self.pixel_projection(first_frame)
        last_tokens = self.pixel_projection(last_frame)
        tokens = torch.cat((first_tokens, last_tokens), dim=1)
        batch_size = tokens.shape[0]
        video_shape = tuple(tokens.shape[:-1])

        tokens = rearrange(tokens, "b t h w d -> (b t) (h w) d")
        attn_bias = self.spatial_rel_pos_bias(self.grid_h, self.grid_w, device=tokens.device)
        tokens = self.enc_spatial_transformer(tokens, video_shape=video_shape, attn_bias=attn_bias)
        tokens = rearrange(tokens, "(b t) (h w) d -> b t h w d", b=batch_size, h=self.grid_h, w=self.grid_w)

        tokens = rearrange(tokens, "b t h w d -> (b h w) t d")
        tokens = self.enc_temporal_transformer(tokens, video_shape=video_shape)
        tokens = rearrange(tokens, "(b h w) t d -> b t h w d", b=batch_size, h=self.grid_h, w=self.grid_w)

        first_tokens = tokens[:, :1]
        last_tokens = tokens[:, 1:]
        first_tokens_flat = rearrange(first_tokens, "b t h w d -> b (t h w) d")
        last_tokens_flat = rearrange(last_tokens, "b t h w d -> b (t h w) d")
        return first_tokens, last_tokens, first_tokens_flat, last_tokens_flat

    def _prepare_action_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        action_h, action_w = self.action_shape
        action_tokens = rearrange(tokens, "b (t h w) d -> b t h w d", h=action_h, w=action_w)
        if self.latent_ablation == "permute_batch" and action_tokens.shape[0] > 1:
            perm = torch.randperm(action_tokens.shape[0], device=action_tokens.device)
            action_tokens = action_tokens[perm]
        return action_tokens

    def _extract_continuous_latents(self, first_tokens_flat: torch.Tensor, last_tokens_flat: torch.Tensor) -> torch.Tensor:
        first_latents = self.bottleneck.encode(first_tokens_flat.contiguous())
        last_latents = self.bottleneck.encode(last_tokens_flat.contiguous())
        return last_latents - first_latents

    def _build_metrics(self, per_sample_loss: torch.Tensor, continuous_latents: torch.Tensor) -> dict[str, float]:
        latent_stats = LatentStats(
            latent_std=float(continuous_latents.flatten(0, 1).std(dim=0, unbiased=False).mean().detach().item()),
            latent_abs_mean=float(continuous_latents.abs().mean().detach().item()),
        )
        return {
            "loss": float(per_sample_loss.mean().detach().item()),
            "pixel_loss": float(per_sample_loss.mean().detach().item()),
            "latent_std": latent_stats.latent_std,
            "latent_abs_mean": latent_stats.latent_abs_mean,
        }

    def forward(
        self,
        video: torch.Tensor,
        *,
        step: int = 0,
        reduction: str = "mean",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        del step
        video = self._normalize_video_input(video)
        first_frame = video[:, :, :1]
        last_frame = video[:, :, 1:]
        _, _, first_tokens_flat, last_tokens_flat = self._encode_frames(first_frame, last_frame)

        continuous_latents = self._extract_continuous_latents(first_tokens_flat, last_tokens_flat)
        decoded_tokens = self.bottleneck.decode(continuous_latents)
        action_tokens = self._prepare_action_tokens(decoded_tokens)

        attn_bias = self.spatial_rel_pos_bias(self.grid_h, self.grid_w, device=video.device)
        decoder_context = self.pixel_projection(first_frame).detach()
        video_shape = tuple(decoder_context.shape[:-1])
        pixel_context = rearrange(decoder_context, "b t h w d -> (b t) (h w) d")
        action_context = rearrange(action_tokens, "b t h w d -> (b t) (h w) d")
        decoded = self.pixel_decoder(pixel_context, video_shape=video_shape, attn_bias=attn_bias, context=action_context)
        decoded = rearrange(decoded, "(b t) (h w) d -> b t h w d", b=video.shape[0], h=self.grid_h, w=self.grid_w)
        recon = self.pixel_to_pixels(decoded)

        per_sample_loss = F.mse_loss(recon, last_frame, reduction="none").mean(dim=(1, 2, 3, 4))
        metrics = self._build_metrics(per_sample_loss=per_sample_loss, continuous_latents=continuous_latents)
        if reduction == "none":
            return per_sample_loss, metrics
        if reduction != "mean":
            raise ValueError(f"Unsupported reduction={reduction!r}.")
        return per_sample_loss.mean(), metrics
