from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
import torchvision.transforms.functional as VF
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn

from lerobot_policy_lam_plain.core_attention import (
    AxialRoPE1D,
    AxialRoPE2D,
    ContinuousPositionBias,
    Transformer,
    make_axial_pos_1d,
    make_axial_pos_2d,
)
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
        attention_backend: str,
        code_seq_len: int,
        latent_ablation: str,
        num_cameras: int = 1,
        dino_model_name: str | None = None,
        dino_freeze: bool = True,
        dual_view_augmentation: bool = False,
        dual_view_aug_probability: float = 1.0,
        dual_view_aug_brightness: tuple[float, float] = (0.9, 1.1),
        dual_view_aug_contrast: tuple[float, float] = (0.9, 1.1),
        dual_view_aug_saturation: tuple[float, float] = (1.0, 1.0),
        dual_view_aug_gamma: tuple[float, float] = (1.0, 1.0),
        dual_view_aug_hue: tuple[float, float] = (0.0, 0.0),
        dual_view_aug_sharpness: tuple[float, float] = (1.0, 1.0),
        dual_view_aug_noise_std: tuple[float, float] = (0.0, 0.0),
        dual_view_aug_blur_sigma: tuple[float, float] = (0.0, 0.0),
        dual_view_aug_max_translate_px: int = 0,
        dual_view_aug_debug_prints: int = 0,
    ):
        super().__init__()
        if latent_ablation not in {"none", "permute_batch"}:
            raise ValueError(f"Unsupported latent_ablation={latent_ablation!r}.")
        if num_cameras < 1:
            raise ValueError(f"num_cameras must be >= 1, got {num_cameras}.")

        self.image_size = pair(image_size)
        self.patch_size = pair(patch_size)
        self.code_seq_len = code_seq_len
        self.quant_dim = quant_dim
        self.latent_ablation = latent_ablation
        self.num_cameras = num_cameras
        self.dual_view_augmentation = dual_view_augmentation
        self.dual_view_aug_probability = dual_view_aug_probability
        self.dual_view_aug_brightness = dual_view_aug_brightness
        self.dual_view_aug_contrast = dual_view_aug_contrast
        self.dual_view_aug_saturation = dual_view_aug_saturation
        self.dual_view_aug_gamma = dual_view_aug_gamma
        self.dual_view_aug_hue = dual_view_aug_hue
        self.dual_view_aug_sharpness = dual_view_aug_sharpness
        self.dual_view_aug_noise_std = dual_view_aug_noise_std
        self.dual_view_aug_blur_sigma = dual_view_aug_blur_sigma
        self.dual_view_aug_max_translate_px = dual_view_aug_max_translate_px
        self.dual_view_aug_debug_prints = dual_view_aug_debug_prints
        self._dual_view_aug_debug_count = 0

        image_height, image_width = self.image_size
        patch_height, patch_width = self.patch_size
        if image_height % patch_height != 0 or image_width % patch_width != 0:
            raise ValueError(
                f"image_size={self.image_size} must be divisible by patch_size={self.patch_size}."
            )

        self.grid_h = image_height // patch_height
        self.grid_w = image_width // patch_width

        # Visual tokenizer selector.
        # dino_model_name is None -> learned pixel_projection tokenizer, i.e. the UNMODIFIED
        #   package: no extra sub-module, no extra params/buffers, byte-identical state_dict/forward.
        # dino_model_name set     -> frozen DINOv3 features + learned downsampler as the ENCODER
        #   tokenizer (ported verbatim from the old package's core_dino.DinoTokenEncoder). It emits
        #   the SAME (b, 1, h, w, d) token grid the learned tokenizer would, so the downstream RoPE
        #   positions, spatial/temporal transformers, bottleneck and decoder geometry are unchanged.
        #   The learned pixel_projection below is still built and used for the (detached) decoder
        #   pixel context in BOTH modes, exactly as the old DINO package did.
        self.dino_model_name = dino_model_name
        self.dino_tokenizer = None
        if dino_model_name is not None:
            # Lazy import: keeps learned mode free of the transformers dependency, so the control
            # arm imports/constructs identically to the unmodified package.
            from lerobot_policy_lam_plain.core_dino import DinoTokenEncoder

            self.dino_tokenizer = DinoTokenEncoder(
                model_name=dino_model_name,
                image_size=self.image_size,
                output_dim=dim,
                freeze=dino_freeze,
            )
            dino_grid = tuple(self.dino_tokenizer.output_grid_size)
            if dino_grid != (self.grid_h, self.grid_w):
                raise ValueError(
                    f"DINO tokenizer output grid {dino_grid} does not match the model patch grid "
                    f"({self.grid_h}, {self.grid_w}) implied by image_size={self.image_size} / "
                    f"patch_size={self.patch_size}. DINOv3-S/16 at 256x256 downsamples to (8, 8); "
                    f"use image_size=(256, 256) and patch_size=(32, 32) for the DINO tokenizer."
                )

        self.spatial_rel_pos_bias = ContinuousPositionBias(dim=dim, heads=heads)
        self.spatial_rope = AxialRoPE2D(dim_head=dim_head, heads=heads)
        self.temporal_rope = AxialRoPE1D(dim_head=dim_head, heads=heads)
        self.camera_embedding = nn.Parameter(torch.zeros(num_cameras, dim)) if num_cameras > 1 else None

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
            attention_backend=attention_backend,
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
            attention_backend=attention_backend,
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
            attention_backend=attention_backend,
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
        if video.ndim not in {5, 6}:
            raise ValueError(
                f"Expected 5D video input [B,C,T,H,W] or 6D multi-view input [B,V,C,T,H,W], "
                f"got {tuple(video.shape)}."
            )
        time_dim = 2 if video.ndim == 5 else 3
        if video.shape[time_dim] < 2:
            raise ValueError(f"Expected at least 2 frames, got T={int(video.shape[time_dim])}.")
        if video.ndim == 6 and video.shape[1] > self.num_cameras:
            raise ValueError(f"Got {video.shape[1]} camera views, but model was configured for {self.num_cameras}.")
        if tuple(video.shape[-2:]) != self.image_size:
            raise ValueError(f"Expected image size {self.image_size}, got {tuple(video.shape[-2:])}.")
        return video

    def _split_first_last_frames(self, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if video.ndim == 5:
            return video[:, :, :1], video[:, :, 1:]
        return video[:, :, :, :1], video[:, :, :, 1:]

    def _augment_video_sequence(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim == 6:
            batch_size, view_count = video.shape[:2]
            flattened = rearrange(video, "b v c t h w -> (b v) c t h w")
            augmented = self._augment_video_sequence(flattened)
            return rearrange(augmented, "(b v) c t h w -> b v c t h w", b=batch_size, v=view_count)

        if self.dual_view_aug_probability <= 0.0:
            return video
        if video.detach().amin() < -0.05 or video.detach().amax() > 1.05:
            raise ValueError("Dual-view augmentation expects unnormalized image values in [0, 1].")

        batch_size = video.shape[0]
        apply_mask = torch.rand(batch_size, device=video.device) < self.dual_view_aug_probability
        if not bool(apply_mask.any().item()):
            return video

        augmented = video.clone()
        view = augmented[apply_mask]

        brightness = torch.empty((view.shape[0], 1, 1, 1, 1), device=video.device, dtype=video.dtype)
        brightness.uniform_(float(self.dual_view_aug_brightness[0]), float(self.dual_view_aug_brightness[1]))
        contrast = torch.empty((view.shape[0], 1, 1, 1, 1), device=video.device, dtype=video.dtype)
        contrast.uniform_(float(self.dual_view_aug_contrast[0]), float(self.dual_view_aug_contrast[1]))
        saturation = torch.empty((view.shape[0],), device=video.device, dtype=video.dtype)
        saturation.uniform_(float(self.dual_view_aug_saturation[0]), float(self.dual_view_aug_saturation[1]))
        gamma = torch.empty((view.shape[0], 1, 1, 1, 1), device=video.device, dtype=video.dtype)
        gamma.uniform_(float(self.dual_view_aug_gamma[0]), float(self.dual_view_aug_gamma[1]))
        hue = torch.empty((view.shape[0],), device=video.device, dtype=video.dtype)
        hue.uniform_(float(self.dual_view_aug_hue[0]), float(self.dual_view_aug_hue[1]))
        sharpness = torch.empty((view.shape[0],), device=video.device, dtype=video.dtype)
        sharpness.uniform_(float(self.dual_view_aug_sharpness[0]), float(self.dual_view_aug_sharpness[1]))
        noise_std = torch.empty((view.shape[0], 1, 1, 1, 1), device=video.device, dtype=video.dtype)
        noise_std.uniform_(float(self.dual_view_aug_noise_std[0]), float(self.dual_view_aug_noise_std[1]))
        blur_sigma = torch.empty((view.shape[0],), device=video.device, dtype=video.dtype)
        blur_sigma.uniform_(float(self.dual_view_aug_blur_sigma[0]), float(self.dual_view_aug_blur_sigma[1]))

        view = view * brightness
        mean = view.mean(dim=(1, 2, 3, 4), keepdim=True)
        view = (view - mean) * contrast + mean
        view = view.clamp(0.0, 1.0)
        view = self._adjust_framewise_color(
            view,
            saturation=saturation,
            hue=hue,
            sharpness=sharpness,
            blur_sigma=blur_sigma,
        )
        view = view.clamp(1e-6, 1.0).pow(gamma).clamp(0.0, 1.0)
        view = (view + torch.randn_like(view) * noise_std).clamp(0.0, 1.0)
        view = self._translate_video_sequence(view)
        augmented[apply_mask] = view
        return augmented

    @staticmethod
    def _adjust_framewise_color(
        video: torch.Tensor,
        *,
        saturation: torch.Tensor,
        hue: torch.Tensor,
        sharpness: torch.Tensor,
        blur_sigma: torch.Tensor,
    ) -> torch.Tensor:
        frames = rearrange(video, "b c t h w -> (b t) c h w")
        saturation = saturation.repeat_interleave(video.shape[2])
        hue = hue.repeat_interleave(video.shape[2])
        sharpness = sharpness.repeat_interleave(video.shape[2])
        blur_sigma = blur_sigma.repeat_interleave(video.shape[2])
        adjusted = [
            PlainLAMModel._adjust_single_frame(
                frame,
                saturation=float(sat.item()),
                hue=float(hue_factor.item()),
                sharpness=float(sharp.item()),
                blur_sigma=float(sigma.item()),
            )
            for frame, sat, hue_factor, sharp, sigma in zip(
                frames,
                saturation,
                hue,
                sharpness,
                blur_sigma,
                strict=True,
            )
        ]
        return rearrange(torch.stack(adjusted, dim=0), "(b t) c h w -> b c t h w", b=video.shape[0], t=video.shape[2])

    @staticmethod
    def _adjust_single_frame(
        frame: torch.Tensor,
        *,
        saturation: float,
        hue: float,
        sharpness: float,
        blur_sigma: float,
    ) -> torch.Tensor:
        frame = VF.adjust_saturation(frame, saturation)
        frame = VF.adjust_hue(frame, hue)
        frame = VF.adjust_sharpness(frame, sharpness)
        if blur_sigma > 0.0:
            frame = VF.gaussian_blur(frame, kernel_size=[3, 3], sigma=[blur_sigma, blur_sigma])
        return frame

    def _translate_video_sequence(self, video: torch.Tensor) -> torch.Tensor:
        max_shift = int(self.dual_view_aug_max_translate_px)
        if max_shift <= 0:
            return video

        shifted = torch.empty_like(video)
        _, _, _, height, width = video.shape
        for idx in range(video.shape[0]):
            dx = int(torch.randint(-max_shift, max_shift + 1, (), device=video.device).item())
            dy = int(torch.randint(-max_shift, max_shift + 1, (), device=video.device).item())
            padded = F.pad(video[idx], (max_shift, max_shift, max_shift, max_shift), mode="replicate")
            y0 = max_shift - dy
            x0 = max_shift - dx
            shifted[idx] = padded[..., y0 : y0 + height, x0 : x0 + width]
        return shifted

    def _debug_print_augmented_views(
        self,
        original: torch.Tensor,
        idm_video: torch.Tensor,
        decoder_video: torch.Tensor,
    ) -> None:
        if self._dual_view_aug_debug_count >= self.dual_view_aug_debug_prints:
            return
        self._dual_view_aug_debug_count += 1
        if original.ndim == 6:
            original = rearrange(original[:, :1], "b v c t h w -> (b v) c t h w")
            idm_video = rearrange(idm_video[:, :1], "b v c t h w -> (b v) c t h w")
            decoder_video = rearrange(decoder_video[:, :1], "b v c t h w -> (b v) c t h w")

        def summarize(name: str, tensor: torch.Tensor) -> str:
            sample = tensor[0, :, :, :2, :2].detach().flatten().cpu().tolist()
            pixels = ", ".join(f"{value:.3f}" for value in sample[:12])
            mean_abs_delta = (tensor.detach() - original.detach()).abs().mean().item()
            return (
                f"{name}: min={tensor.detach().amin().item():.3f} "
                f"mean={tensor.detach().mean().item():.3f} "
                f"max={tensor.detach().amax().item():.3f} "
                f"mean_abs_delta={mean_abs_delta:.3f} "
                f"pixels=[{pixels}]"
            )

        print("[dual_view_aug_debug]")
        print(summarize("original", original))
        print(summarize("idm", idm_video))
        print(summarize("decoder", decoder_video))

    def _make_training_views(self, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not (self.training and self.dual_view_augmentation):
            return video, video
        idm_video = self._augment_video_sequence(video)
        decoder_video = self._augment_video_sequence(video)
        if self.dual_view_aug_debug_prints > 0:
            self._debug_print_augmented_views(video, idm_video, decoder_video)
        return idm_video, decoder_video

    def _encode_sequence(self, video: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Jointly encode all frames (current + k futures) across all views.

        Args:
            video: [B, C, T_total, H, W] for single-cam
                   [B, V, C, T_total, H, W] for multi-cam
        Returns:
            first_tokens:       (b, 1, h, w, d)
            future_tokens:      (b, k, h, w, d)   k = T_total - 1
            first_tokens_flat:  (b, N, d)          N = grid_h × grid_w
            future_tokens_flat: (b, k, N, d)
        """
        # Encoder tokenizer: frozen DINOv3 (-> 8x8 grid) when configured, else the learned
        # pixel_projection. Both take (bt) c 1 h w frames and emit (bt) 1 h w d tokens, so the
        # per-view / multi-frame rearranges below are identical for both tokenizers.
        tokenizer = self.dino_tokenizer if self.dino_model_name is not None else self.pixel_projection
        batch_size = video.shape[0]
        if video.ndim == 5:
            num_frames = video.shape[2]
            view_count = 1
            frames = rearrange(video, "b c t h w -> (b t) c 1 h w")
            tokens = tokenizer(frames)
            tokens = rearrange(tokens, "(b t) 1 h w d -> b t 1 h w d", b=batch_size, t=num_frames)
        else:
            num_frames = video.shape[3]
            view_count = video.shape[1]
            frames = rearrange(video, "b v c t h w -> (b v t) c 1 h w")
            tokens = tokenizer(frames)
            tokens = rearrange(tokens, "(b v t) 1 h w d -> b t v h w d", b=batch_size, v=view_count, t=num_frames)

        if view_count > 1:
            if self.camera_embedding is None:
                raise ValueError("Multi-view input requires a model configured with num_cameras > 1.")
            camera_embedding = self.camera_embedding[:view_count].view(1, 1, view_count, 1, 1, -1)
            tokens = tokens + camera_embedding

        # Spatial attention: per timestep, across (V × H × W) patches
        spatial_positions = make_axial_pos_2d(self.grid_h, self.grid_w, dtype=tokens.dtype, device=tokens.device)
        if view_count == 1:
            spatial_video_shape = (batch_size * num_frames, 1, self.grid_h, self.grid_w)
            temporal_video_shape = (batch_size, num_frames, self.grid_h, self.grid_w)
            tokens = rearrange(tokens, "b t 1 h w d -> (b t) (h w) d")
        else:
            spatial_video_shape = (batch_size * num_frames, view_count, self.grid_h, self.grid_w)
            temporal_video_shape = (batch_size * view_count, num_frames, self.grid_h, self.grid_w)
            spatial_positions = repeat(spatial_positions, "n c -> (v n) c", v=view_count)
            tokens = rearrange(tokens, "b t v h w d -> (b t) (v h w) d")

        spatial_rope = rearrange(self.spatial_rope(spatial_positions), "n h d -> 1 h n d")
        tokens = self.enc_spatial_transformer(tokens, video_shape=spatial_video_shape, rotary_emb=spatial_rope)
        if view_count == 1:
            tokens = rearrange(tokens, "(b t) (h w) d -> b t 1 h w d", b=batch_size, t=num_frames, h=self.grid_h, w=self.grid_w)
        else:
            tokens = rearrange(
                tokens, "(b t) (v h w) d -> b t v h w d",
                b=batch_size, t=num_frames, v=view_count, h=self.grid_h, w=self.grid_w,
            )

        # Temporal attention: per (V × H × W) position, across T_total timesteps
        tokens = rearrange(tokens, "b t v h w d -> (b v h w) t d")
        temporal_positions = make_axial_pos_1d(num_frames, dtype=tokens.dtype, device=tokens.device)
        temporal_rope = rearrange(self.temporal_rope(temporal_positions), "n h d -> 1 h n d")
        tokens = self.enc_temporal_transformer(tokens, video_shape=temporal_video_shape, rotary_emb=temporal_rope)
        tokens = rearrange(
            tokens, "(b v h w) t d -> b t v h w d",
            b=batch_size, v=view_count, h=self.grid_h, w=self.grid_w,
        )

        # Average over views → (b, t, h, w, d)
        tokens = tokens.mean(dim=2)

        first_tokens = tokens[:, :1]
        future_tokens = tokens[:, 1:]
        first_tokens_flat = rearrange(first_tokens, "b 1 h w d -> b (h w) d")
        future_tokens_flat = rearrange(future_tokens, "b k h w d -> b k (h w) d")
        return first_tokens, future_tokens, first_tokens_flat, future_tokens_flat

    def _encode_frames(self, first_frame: torch.Tensor, last_frame: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if first_frame.ndim == 5:
            video = torch.cat((first_frame, last_frame), dim=2)
        else:
            video = torch.cat((first_frame, last_frame), dim=3)
        first_tokens, future_tokens, first_tokens_flat, future_tokens_flat = self._encode_sequence(video)
        last_tokens_flat = rearrange(future_tokens_flat, "b k n d -> b (k n) d")
        return first_tokens, future_tokens, first_tokens_flat, last_tokens_flat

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
        idm_video, decoder_video = self._make_training_views(video)
        batch_size = video.shape[0]
        is_multiview = video.ndim == 6
        view_count = video.shape[1] if is_multiview else 1
        num_frames = video.shape[3] if is_multiview else video.shape[2]
        num_futures = num_frames - 1

        # Jointly encode all frames across all views
        _, _, first_tokens_flat, future_tokens_flat = self._encode_sequence(idm_video)
        # first_tokens_flat:  (b, N, d)
        # future_tokens_flat: (b, k, N, d)

        # Compute k latents: one per (batch, future) pair
        first_exp = repeat(first_tokens_flat, "b n d -> (b k) n d", k=num_futures)
        last_exp = rearrange(future_tokens_flat, "b k n d -> (b k) n d")
        continuous_latents = self._extract_continuous_latents(first_exp, last_exp)
        decoded_tokens = self.bottleneck.decode(continuous_latents)
        action_tokens = self._prepare_action_tokens(decoded_tokens)
        # action_tokens: (b*k, t_action, h_action, w_action, d)

        attn_bias = self.spatial_rel_pos_bias(self.grid_h, self.grid_w, device=video.device)

        # Gather first and future frames for reconstruction
        if is_multiview:
            # first_frames: (b, v, c, 1, h, w) → expand to (b*k*v, c, 1, h, w)
            first_frames = decoder_video[:, :, :, :1]
            future_frames = decoder_video[:, :, :, 1:]  # (b, v, c, k, h, w)
            first_bkv = repeat(rearrange(first_frames, "b v c t h w -> (b v) c t h w"), "(b v) c t h w -> (b k v) c t h w", k=num_futures, b=batch_size, v=view_count)
            future_bkv = rearrange(
                rearrange(future_frames, "b v c k h w -> b k v c h w"),
                "b k v c h w -> (b k v) c 1 h w",
            )
        else:
            first_frames = decoder_video[:, :, :1]
            future_frames = decoder_video[:, :, 1:]  # (b, c, k, h, w)
            first_bkv = repeat(first_frames, "b c t h w -> (b k) c t h w", k=num_futures)
            future_bkv = rearrange(future_frames, "b c k h w -> (b k) c 1 h w")

        decoder_context = self.pixel_projection(first_bkv).detach()
        video_shape = tuple(decoder_context.shape[:-1])
        pixel_context = rearrange(decoder_context, "b t h w d -> (b t) (h w) d")
        action_context = rearrange(action_tokens, "b t h w d -> (b t) (h w) d")
        if is_multiview:
            # action_context: (b*k, N) → repeat_interleave V for each (b,k)
            action_context = action_context.repeat_interleave(view_count, dim=0)
        decoded = self.pixel_decoder(pixel_context, video_shape=video_shape, attn_bias=attn_bias, context=action_context)
        decoded = rearrange(decoded, "(b t) (h w) d -> b t h w d", b=first_bkv.shape[0], h=self.grid_h, w=self.grid_w)
        recon = self.pixel_to_pixels(decoded)

        # Huber/smooth-L1 recon loss instead of MSE: robust to large per-pixel outliers,
        # which may yield smoother, more linearly-probeable latents (same absolute-future target).
        per_pair_loss = F.smooth_l1_loss(recon, future_bkv, reduction="none", beta=0.1).mean(dim=(1, 2, 3, 4))
        if is_multiview:
            per_sample_loss = rearrange(per_pair_loss, "(b k v) -> b k v", b=batch_size, k=num_futures, v=view_count).mean(dim=(1, 2))
        else:
            per_sample_loss = rearrange(per_pair_loss, "(b k) -> b k", b=batch_size, k=num_futures).mean(dim=1)

        metrics = self._build_metrics(per_sample_loss=per_sample_loss, continuous_latents=continuous_latents)
        if reduction == "none":
            return per_sample_loss, metrics
        if reduction != "mean":
            raise ValueError(f"Unsupported reduction={reduction!r}.")
        return per_sample_loss.mean(), metrics
