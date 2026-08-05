"""Self-supervised memory encoder: masked reconstruction + contrastive views."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import MemoryTransformer, PositionalEncoding, day_padding_mask_from_channels


class SSLMemoryEncoder(nn.Module):
    """
    Encoder of latent memory states m_{i,t} + reconstruction head + projection head.

    Classification head is optional (probing only; not the primary scientific loss).
    """

    def __init__(
        self,
        n_input: int,
        n_value_channels: int,
        n_classes: int = 4,
        embed_dim: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 64,
        dropout: float = 0.1,
        max_len: int = 64,
        proj_dim: int = 32,
    ):
        super().__init__()
        self.n_value_channels = n_value_channels
        self.backbone = MemoryTransformer(
            n_input=n_input,
            n_classes=n_classes,
            embed_dim=embed_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            ff_dim=ff_dim,
            dropout=dropout,
            max_len=max_len,
        )
        self.recon_head = nn.Linear(embed_dim, n_value_channels)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )
        self.embed_dim = embed_dim

    def encode_tokens(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.backbone.input_proj(x)
        h = self.backbone.pos(h)
        h = self.backbone.encoder(h, src_key_padding_mask=key_padding_mask)
        return self.backbone.norm(h)

    def encode(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.backbone.encode(x, key_padding_mask=key_padding_mask)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(z), dim=-1)

    def reconstruct(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        tokens = self.encode_tokens(x, key_padding_mask=key_padding_mask)
        return self.recon_head(tokens)  # (B, T, C_values)


def augment_window(
    x: torch.Tensor,
    n_value_channels: int,
    day_mask_rate: float = 0.25,
    channel_drop_rate: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create an augmented view.
    Returns (x_aug, recon_target_mask) where recon_target_mask marks
    value positions that were observed before augmentation and then masked
    (these are reconstruction targets).
    """
    B, T, F = x.shape
    device = x.device
    x_aug = x.clone()

    value = x_aug[..., :n_value_channels]
    avail = x_aug[..., n_value_channels:]

    # Days currently observed
    day_obs = avail.max(dim=-1).values > 0.5  # (B, T)

    # Extra day masking for SSL
    drop_day = (torch.rand(B, T, device=device) < day_mask_rate) & day_obs
    # Keep at least one observed day per sample when possible
    for b in range(B):
        if day_obs[b].any() and drop_day[b].all():
            keep = day_obs[b].nonzero(as_tuple=False)[0, 0]
            drop_day[b, keep] = False

    recon_day = drop_day  # reconstruct values on days we hide
    # Channel dropout on remaining days
    drop_ch = torch.rand(B, T, n_value_channels, device=device) < channel_drop_rate
    drop_ch = drop_ch & day_obs.unsqueeze(-1) & (~drop_day.unsqueeze(-1))

    recon_mask = recon_day.unsqueeze(-1).expand(-1, -1, n_value_channels) | drop_ch
    # Only reconstruct where originally available
    recon_mask = recon_mask & (avail > 0.5)

    value = value.clone()
    avail = avail.clone()
    value[recon_mask] = 0.0
    avail[recon_mask] = 0.0
    # Zero entire day if dropped
    value[drop_day] = 0.0
    avail[drop_day] = 0.0

    x_aug = torch.cat([value, avail], dim=-1)
    return x_aug, recon_mask.float()


def reconstruction_loss(
    pred: torch.Tensor,
    target_values: torch.Tensor,
    recon_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE over masked originally-observed value positions."""
    if recon_mask.sum() < 1:
        return pred.new_zeros(())
    diff = (pred - target_values) * recon_mask
    return (diff.pow(2).sum() / recon_mask.sum().clamp_min(1.0))


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """
    Standard SimCLR NT-Xent for two views of the same batch items.
    z1, z2: (B, D) L2-normalized.
    """
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = z @ z.T / temperature
    # mask self-similarity
    mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)
    # positives: i <-> i+B
    pos = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)], dim=0).to(z.device)
    loss = F.cross_entropy(sim, pos)
    return loss


def player_supervised_contrastive(
    z: torch.Tensor, player_ids: torch.Tensor, temperature: float = 0.2
) -> torch.Tensor:
    """
    Supervised contrastive: positives = other windows from same player in batch.
    Falls back to 0 if no positives exist.
    """
    z = F.normalize(z, dim=-1)
    B = z.size(0)
    sim = z @ z.T / temperature
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    same = player_ids.unsqueeze(0) == player_ids.unsqueeze(1)
    pos_mask = same & ~eye
    if pos_mask.sum() == 0:
        return z.new_zeros(())

    # For numerical stability
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp = sim.exp().masked_fill(eye, 0.0)
    denom = exp.sum(dim=1).clamp_min(1e-8)
    log_prob = sim - denom.log().unsqueeze(1)
    # mean log-prob over positives per anchor
    pos_counts = pos_mask.sum(dim=1).clamp_min(1)
    mean_log = (log_prob * pos_mask.float()).sum(dim=1) / pos_counts.float()
    # only anchors with >=1 positive
    has_pos = pos_mask.any(dim=1)
    return -mean_log[has_pos].mean()
