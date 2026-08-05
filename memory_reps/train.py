"""Train encoder with Team×Season supervision; export embeddings."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from .config import PoCConfig
from .model import build_encoder, day_padding_mask_from_channels
from .windows import apply_channel_stats_to_windows, fit_channel_stats_from_windows


class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def player_grouped_split(
    meta: list[dict], test_fraction: float = 0.25, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out players, not random windows, to reduce leakage."""
    rng = np.random.default_rng(seed)
    players = np.array(sorted({m["player_key"] for m in meta}))
    rng.shuffle(players)
    n_test = max(1, int(round(len(players) * test_fraction)))
    test_players = set(players[:n_test].tolist())
    train_idx = [i for i, m in enumerate(meta) if m["player_key"] not in test_players]
    test_idx = [i for i, m in enumerate(meta) if m["player_key"] in test_players]
    return np.asarray(train_idx), np.asarray(test_idx)


def train_encoder(bundle: dict, cfg: PoCConfig, encoder_type: str = "transformer") -> dict:
    set_seed(cfg.seed)
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    X_raw, y, meta = bundle["X"], bundle["y"], bundle["meta"]
    train_idx, test_idx = player_grouped_split(meta, seed=cfg.seed)

    # Train-player-only channel standardization (no leakage from test athletes).
    channel_stats = fit_channel_stats_from_windows(X_raw, train_idx, cfg.n_value_channels)
    X = apply_channel_stats_to_windows(X_raw, channel_stats, cfg.n_value_channels)
    bundle["channel_stats"] = channel_stats
    bundle["standardized"] = True
    (out_dir / "channel_stats_train.json").write_text(
        json.dumps(channel_stats, indent=2), encoding="utf-8"
    )

    ds = WindowDataset(X, y)
    train_loader = DataLoader(Subset(ds, train_idx.tolist()), batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(Subset(ds, test_idx.tolist()), batch_size=cfg.batch_size, shuffle=False)

    device = torch.device(cfg.device)
    model = build_encoder(
        encoder_type,
        n_input=cfg.n_input_channels,
        n_classes=cfg.n_classes,
        cfg=cfg,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # class weights for unbalanced Team×Season window counts
    counts = np.bincount(y[train_idx], minlength=cfg.n_classes).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    history = []
    best_acc = -1.0
    best_path = out_dir / "encoder_best.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pad = day_padding_mask_from_channels(xb, cfg.n_value_channels)
            opt.zero_grad(set_to_none=True)
            _, logits = model(xb, key_padding_mask=pad)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * len(yb)
            n += len(yb)

        metrics = evaluate(model, test_loader, device, cfg.n_value_channels, cfg.n_classes)
        row = {"epoch": epoch, "train_loss": total_loss / max(n, 1), **metrics}
        history.append(row)
        print(
            f"epoch {epoch:02d}  loss={row['train_loss']:.4f}  "
            f"test_acc={row['accuracy']:.3f}  macro_f1={row['macro_f1']:.3f}"
        )
        if row["accuracy"] > best_acc:
            best_acc = row["accuracy"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "encoder_type": encoder_type,
                    "cfg": {
                        "n_input": cfg.n_input_channels,
                        "n_classes": cfg.n_classes,
                        "embed_dim": cfg.embed_dim,
                        "n_heads": cfg.n_heads,
                        "n_layers": cfg.n_layers,
                        "ff_dim": cfg.ff_dim,
                        "dropout": cfg.dropout,
                        "window_days": cfg.window_days,
                        "n_value_channels": cfg.n_value_channels,
                        "encoder_type": encoder_type,
                    },
                    "train_idx": train_idx.tolist(),
                    "test_idx": test_idx.tolist(),
                    "class_weights": weights.tolist(),
                },
                best_path,
            )

    # reload best and export all embeddings
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    embeddings, logits_all, preds = encode_all(model, ds, device, cfg.n_value_channels, cfg.batch_size)

    np.savez_compressed(
        out_dir / "embeddings.npz",
        z=embeddings,
        logits=logits_all,
        pred=preds,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
    )
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    split_info = {
        "n_train_windows": int(len(train_idx)),
        "n_test_windows": int(len(test_idx)),
        "n_train_players": len({meta[i]["player_key"] for i in train_idx}),
        "n_test_players": len({meta[i]["player_key"] for i in test_idx}),
        "best_test_accuracy": best_acc,
        "standardization": "train_players_only",
        "encoder_type": encoder_type,
    }
    (out_dir / "split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    return {"history": history, "split_info": split_info, "embeddings": embeddings, "pred": preds}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_value_channels: int,
    n_classes: int,
) -> dict:
    model.eval()
    ys = []
    preds = []
    for xb, yb in loader:
        xb = xb.to(device)
        pad = day_padding_mask_from_channels(xb, n_value_channels)
        _, logits = model(xb, key_padding_mask=pad)
        pred = logits.argmax(dim=-1).cpu().numpy()
        preds.append(pred)
        ys.append(yb.numpy())
    y = np.concatenate(ys)
    p = np.concatenate(preds)
    acc = float((y == p).mean()) if len(y) else 0.0
    f1s = []
    for c in range(n_classes):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec))
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s))}


@torch.no_grad()
def encode_all(
    model: nn.Module,
    ds: WindowDataset,
    device: torch.device,
    n_value_channels: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    zs, logits_l, preds = [], [], []
    for xb, _ in loader:
        xb = xb.to(device)
        pad = day_padding_mask_from_channels(xb, n_value_channels)
        z, logits = model(xb, key_padding_mask=pad)
        zs.append(z.cpu().numpy())
        logits_l.append(logits.cpu().numpy())
        preds.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(zs), np.concatenate(logits_l), np.concatenate(preds)
