from __future__ import annotations

import torch
from torch import nn


class ContinuousLatentBottleneck(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        latent_dim: int,
        code_seq_len: int,
        grid_size: tuple[int, int],
    ):
        super().__init__()
        self.dim = dim
        self.latent_dim = latent_dim
        self.code_seq_len = code_seq_len
        self.grid_h, self.grid_w = grid_size

        self.project_in = nn.Linear(dim, latent_dim)
        self.project_out = nn.Linear(latent_dim, dim)
        self.cnn_encoder = self._build_cnn_encoder(code_seq_len=code_seq_len)

    def _build_cnn_encoder(self, code_seq_len: int) -> nn.Sequential:
        input_size = self.grid_h
        if input_size == 8:
            if code_seq_len == 1:
                return nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=4, stride=1, padding=0),
                )
            if code_seq_len == 2:
                return nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=(3, 4), stride=1, padding=0),
                )
            if code_seq_len == 4:
                return nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=1, padding=0),
                )
            raise ValueError(f"code_seq_len={code_seq_len} not supported for 8x8 grid")
        if input_size == 16:
            if code_seq_len == 1:
                return nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=4, stride=1, padding=0),
                )
            if code_seq_len == 4:
                return nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=1, padding=0),
                )
            if code_seq_len == 16:
                return nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                )
            if code_seq_len == 64:
                return nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.latent_dim, kernel_size=3, stride=2, padding=1),
                )
            raise ValueError(f"code_seq_len={code_seq_len} not supported for 16x16 grid")
        raise ValueError(f"Grid size {input_size}x{input_size} not supported. Use 8 or 16.")

    def encode(self, input_data: torch.Tensor) -> torch.Tensor:
        batch_size = input_data.shape[0]
        encoded = self.project_in(input_data)
        encoded = encoded.permute(0, 2, 1).contiguous()
        encoded = encoded.reshape(batch_size, self.latent_dim, self.grid_h, self.grid_w)
        encoded = self.cnn_encoder(encoded)
        encoded = encoded.reshape(batch_size, self.latent_dim, -1)
        encoded = encoded.permute(0, 2, 1).contiguous()
        if encoded.shape[1] != self.code_seq_len:
            raise ValueError(
                f"Bottleneck produced {encoded.shape[1]} latent tokens, expected {self.code_seq_len}."
            )
        return encoded

    def decode(self, latent_tokens: torch.Tensor) -> torch.Tensor:
        if latent_tokens.ndim != 3:
            raise ValueError(f"Expected latent_tokens with shape [B,L,D], got {tuple(latent_tokens.shape)}.")
        if latent_tokens.shape[1] != self.code_seq_len or latent_tokens.shape[2] != self.latent_dim:
            raise ValueError(
                "Unexpected latent token shape. "
                f"Expected [B,{self.code_seq_len},{self.latent_dim}], got {tuple(latent_tokens.shape)}."
            )
        return self.project_out(latent_tokens)
