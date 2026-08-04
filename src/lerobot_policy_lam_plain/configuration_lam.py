from dataclasses import dataclass, field
from typing import Any

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig


@PreTrainedConfig.register_subclass("lam_plain")
@dataclass
class LAMConfig(PreTrainedConfig):
    """Continuous LAM policy with the same LAPA-style pairwise reconstruction setup.

    This keeps the pairwise `(t, t + delta)` training flow, decoder, and bottleneck
    geometry from `lam_lapa`, but removes vector quantization. The latent stays
    continuous in the bottleneck space.
    """

    n_obs_steps: int = 1
    future_frames: int = 10
    future_frame_offsets: tuple[int, ...] | list[int] | str | None = None
    future_seconds: float | None = None
    camera_key: str | None = None
    camera_keys: tuple[str, ...] | list[str] | str | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
            "ENV": NormalizationMode.IDENTITY,
        }
    )

    dim: int = 1024
    quant_dim: int = 32
    code_seq_len: int = 4
    image_size: tuple[int, int] = (256, 256)
    patch_size: tuple[int, int] = (32, 32)
    spatial_depth: int = 8
    temporal_depth: int = 8
    dim_head: int = 64
    heads: int = 16
    channels: int = 3
    attention_backend: str = "sdpa"
    compile_model: bool = False
    compile_mode: str = "reduce-overhead"
    attn_dropout: float = 0.0
    ff_dropout: float = 0.0
    latent_ablation: str = "none"

    # Visual tokenizer selector. None (default) -> learned patch-projection tokenizer
    # (identical to the unmodified package). When set to a HF model id (e.g.
    # "facebook/dinov3-vits16-pretrain-lvd1689m") the encoder tokenizer is replaced by
    # frozen DINOv3 features + a learned downsampler (see core_dino.DinoTokenEncoder).
    dino_model_name: str | None = None
    dino_freeze: bool = True

    dual_view_augmentation: bool = False
    dual_view_aug_probability: float = 1.0
    dual_view_aug_brightness: tuple[float, float] = (0.9, 1.1)
    dual_view_aug_contrast: tuple[float, float] = (0.9, 1.1)
    dual_view_aug_saturation: tuple[float, float] = (1.0, 1.0)
    dual_view_aug_gamma: tuple[float, float] = (1.0, 1.0)
    dual_view_aug_hue: tuple[float, float] = (0.0, 0.0)
    dual_view_aug_sharpness: tuple[float, float] = (1.0, 1.0)
    dual_view_aug_noise_std: tuple[float, float] = (0.0, 0.0)
    dual_view_aug_blur_sigma: tuple[float, float] = (0.0, 0.0)
    dual_view_aug_max_translate_px: int = 0
    dual_view_aug_debug_prints: int = 0

    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 200_000
    scheduler_decay_lr: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.future_frames < 1:
            raise ValueError(f"future_frames must be >= 1, got {self.future_frames}.")
        if self.future_seconds is not None and self.future_seconds <= 0:
            raise ValueError(
                f"future_seconds must be > 0 when set, got {self.future_seconds}."
            )
        self._selected_future_offsets()
        if self.quant_dim < 1:
            raise ValueError(f"quant_dim must be >= 1, got {self.quant_dim}.")
        if self.code_seq_len < 1:
            raise ValueError(f"code_seq_len must be >= 1, got {self.code_seq_len}.")
        if self.attention_backend not in {"eager", "sdpa"}:
            raise ValueError(
                f"attention_backend must be 'eager' or 'sdpa', got {self.attention_backend!r}."
            )
        if not 0.0 <= self.dual_view_aug_probability <= 1.0:
            raise ValueError(
                "dual_view_aug_probability must be in [0, 1], "
                f"got {self.dual_view_aug_probability}."
            )
        self._validate_range("dual_view_aug_brightness", self.dual_view_aug_brightness)
        self._validate_range("dual_view_aug_contrast", self.dual_view_aug_contrast)
        self._validate_range("dual_view_aug_saturation", self.dual_view_aug_saturation)
        self._validate_range("dual_view_aug_gamma", self.dual_view_aug_gamma)
        self._validate_hue_range("dual_view_aug_hue", self.dual_view_aug_hue)
        self._validate_range("dual_view_aug_sharpness", self.dual_view_aug_sharpness)
        self._validate_range("dual_view_aug_noise_std", self.dual_view_aug_noise_std)
        self._validate_range("dual_view_aug_blur_sigma", self.dual_view_aug_blur_sigma)
        if self.dual_view_aug_max_translate_px < 0:
            raise ValueError(
                "dual_view_aug_max_translate_px must be >= 0, "
                f"got {self.dual_view_aug_max_translate_px}."
            )
        if self.dual_view_aug_debug_prints < 0:
            raise ValueError(
                "dual_view_aug_debug_prints must be >= 0, "
                f"got {self.dual_view_aug_debug_prints}."
            )

    @staticmethod
    def _validate_range(name: str, value: tuple[float, float]) -> None:
        if len(value) != 2:
            raise ValueError(f"{name} must contain exactly two values, got {value}.")
        low, high = float(value[0]), float(value[1])
        if low < 0.0 or high < low:
            raise ValueError(f"{name} must satisfy 0 <= low <= high, got {value}.")

    @staticmethod
    def _validate_hue_range(name: str, value: tuple[float, float]) -> None:
        if len(value) != 2:
            raise ValueError(f"{name} must contain exactly two values, got {value}.")
        low, high = float(value[0]), float(value[1])
        if low < -0.5 or high > 0.5 or high < low:
            raise ValueError(f"{name} must satisfy -0.5 <= low <= high <= 0.5, got {value}.")

    def selected_camera_keys(self) -> tuple[str, ...]:
        if self.camera_keys is None:
            if self.camera_key is None:
                return (next(iter(self.image_features)),)
            return (self.camera_key,)

        if isinstance(self.camera_keys, str):
            if self.camera_keys == "all":
                return tuple(self.image_features)
            keys = tuple(key.strip() for key in self.camera_keys.split(",") if key.strip())
        else:
            keys = tuple(self.camera_keys)

        if len(keys) == 0:
            raise ValueError("camera_keys must contain at least one camera key when set.")
        return keys

    def validate_features(self) -> None:
        if len(self.image_features) == 0:
            raise ValueError("LAM requires at least one visual input feature.")

        camera_keys = self.selected_camera_keys()
        missing = [key for key in camera_keys if key not in self.image_features]
        if missing:
            raise ValueError(
                f"camera_keys contains unavailable image features {tuple(missing)}. "
                f"Available image features: {tuple(self.image_features.keys())}."
            )

        self.camera_keys = camera_keys
        self.camera_key = camera_keys[0]

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    def _selected_future_offsets(self) -> tuple[int, ...]:
        offsets: Any = self.future_frame_offsets
        if offsets is None:
            offsets = (self.future_frames,)
        elif isinstance(offsets, str):
            stripped = offsets.strip()
            if stripped.startswith("[") or stripped.startswith("("):
                stripped = stripped[1:-1]
            offsets = tuple(int(part.strip()) for part in stripped.split(",") if part.strip())
        else:
            offsets = tuple(int(offset) for offset in offsets)

        if len(offsets) == 0:
            raise ValueError("future_frame_offsets must contain at least one offset when set.")
        if any(offset < 1 for offset in offsets):
            raise ValueError(f"future frame offsets must be >= 1, got {offsets}.")
        return tuple(offsets)

    @property
    def observation_delta_indices(self) -> list[int]:
        return [0, *self._selected_future_offsets()]

    def get_observation_delta_indices_for_fps(self, fps: float | int) -> list[int]:
        if self.future_frame_offsets is not None:
            return self.observation_delta_indices
        if self.future_seconds is None:
            return [0, self.future_frames]
        return [0, max(1, round(float(fps) * float(self.future_seconds)))]

    def num_future_offsets(self, fps: float | int | None = None) -> int:
        if fps is not None and self.future_frame_offsets is None and self.future_seconds is not None:
            return 1
        return len(self._selected_future_offsets())

    @property
    def action_delta_indices(self) -> None:
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None
