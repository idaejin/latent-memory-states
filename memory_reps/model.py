"""Small Transformer encoder for longitudinal memory embeddings."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class MemoryTransformer(nn.Module):
    """
    Maps a (batch, T, n_input) window to a latent memory state m (code symbol z)
    and optional class logits.

    Scientific object: latent memory state / latent memory representation m_{i,t}.
    Deep learning stops at the encoder; inference on m remains statistical.
    """

    def __init__(
        self,
        n_input: int,
        n_classes: int,
        embed_dim: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 64,
        dropout: float = 0.1,
        max_len: int = 64,
    ):
        super().__init__()
        if embed_dim % n_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})")

        self.input_proj = nn.Linear(n_input, embed_dim)
        self.pos = PositionalEncoding(embed_dim, max_len=max_len, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.cls_head = nn.Linear(embed_dim, n_classes)
        self.embed_dim = embed_dim

    def encode(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        x: (B, T, F)
        key_padding_mask: (B, T) True where positions should be ignored (optional)
        returns m: (B, embed_dim) mean-pooled latent memory state
        """
        h = self.input_proj(x)
        h = self.pos(h)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        h = self.norm(h)
        if key_padding_mask is None:
            return h.mean(dim=1)
        # masked mean pool
        keep = (~key_padding_mask).float().unsqueeze(-1)  # (B, T, 1)
        denom = keep.sum(dim=1).clamp_min(1.0)
        return (h * keep).sum(dim=1) / denom

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.encode(x, key_padding_mask=key_padding_mask)
        logits = self.cls_head(m)
        return m, logits


class MemoryLSTM(nn.Module):
    """LSTM encoder with the same encode/forward interface as MemoryTransformer."""

    def __init__(
        self,
        n_input: int,
        n_classes: int,
        embed_dim: int = 32,
        n_layers: int = 2,
        dropout: float = 0.1,
        **_kwargs,
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_input, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.cls_head = nn.Linear(embed_dim, n_classes)
        self.embed_dim = embed_dim

    def encode(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.input_proj(x)
        if key_padding_mask is not None:
            lengths = (~key_padding_mask).sum(dim=1).clamp_min(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths, batch_first=True, enforce_sorted=False
            )
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.size(1))
            keep = (~key_padding_mask).float().unsqueeze(-1)
            denom = keep.sum(dim=1).clamp_min(1.0)
            m = (out * keep).sum(dim=1) / denom
        else:
            out, _ = self.lstm(h)
            m = out.mean(dim=1)
        return self.norm(m)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.encode(x, key_padding_mask=key_padding_mask)
        return m, self.cls_head(m)


class LinearWindowEncoder(nn.Module):
    """Flattened-window linear map to a d-dimensional state (no temporal inductive bias)."""

    def __init__(
        self,
        n_input: int,
        n_classes: int,
        embed_dim: int = 32,
        max_len: int = 64,
        **_kwargs,
    ):
        super().__init__()
        self.W = max_len
        self.fc = nn.Linear(n_input * max_len, embed_dim)
        self.cls_head = nn.Linear(embed_dim, n_classes)
        self.embed_dim = embed_dim

    def encode(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, F = x.shape
        if T != self.W:
            # pad or crop to the configured window length
            if T < self.W:
                pad = x.new_zeros(B, self.W - T, F)
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, : self.W]
        return self.fc(x.reshape(B, -1))

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.encode(x, key_padding_mask=key_padding_mask)
        return m, self.cls_head(m)


def build_encoder(encoder_type: str, *, n_input: int, n_classes: int, cfg) -> nn.Module:
    et = encoder_type.lower().strip()
    if et in {"transformer", "tf", "memorytransformer"}:
        return MemoryTransformer(
            n_input=n_input,
            n_classes=n_classes,
            embed_dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            ff_dim=cfg.ff_dim,
            dropout=cfg.dropout,
            max_len=cfg.window_days + 8,
        )
    if et in {"lstm", "memorylstm"}:
        return MemoryLSTM(
            n_input=n_input,
            n_classes=n_classes,
            embed_dim=cfg.embed_dim,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
        )
    if et in {"linear", "linear_torch", "mlp"}:
        return LinearWindowEncoder(
            n_input=n_input,
            n_classes=n_classes,
            embed_dim=cfg.embed_dim,
            max_len=cfg.window_days,
        )
    raise ValueError(f"Unknown encoder_type={encoder_type!r}")


def day_padding_mask_from_channels(x: torch.Tensor, n_value_channels: int) -> torch.Tensor:
    """
    Build key_padding_mask from concatenated [values | masks].
    A day is padded/ignored if all mask channels are 0.
    Returns True for positions to ignore (PyTorch convention).
    """
    masks = x[..., n_value_channels:]
    observed = masks.max(dim=-1).values > 0.5  # (B, T)
    return ~observed
