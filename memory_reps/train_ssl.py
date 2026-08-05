"""Train SSL memory encoder (reconstruction + contrastive); export embeddings."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import PoCConfig
from .model import day_padding_mask_from_channels
from .ssl_model import (
    SSLMemoryEncoder,
    augment_window,
    nt_xent_loss,
    player_supervised_contrastive,
    reconstruction_loss,
)
from .train import encode_all, player_grouped_split, set_seed


class SSLWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, player_ids: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.player_ids = torch.from_numpy(player_ids.astype(np.int64))

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx], self.player_ids[idx]


def train_ssl_encoder(bundle: dict, cfg: PoCConfig, out_subdir: str = "ssl") -> dict:
    set_seed(cfg.seed)
    out_dir = cfg.out_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, meta = bundle["X"], bundle["y"], bundle["meta"]
    # Reuse same player split as supervised baseline when available
    split_path = cfg.out_dir / "split_info.json"
    ckpt_path = cfg.out_dir / "encoder_best.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        train_idx = np.asarray(ckpt["train_idx"])
        test_idx = np.asarray(ckpt["test_idx"])
    else:
        train_idx, test_idx = player_grouped_split(meta, seed=cfg.seed)

    le = LabelEncoder()
    player_ids = le.fit_transform([m["player_key"] for m in meta])

    ds = SSLWindowDataset(X, y, player_ids)
    train_loader = DataLoader(
        Subset(ds, train_idx.tolist()),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
    )

    device = torch.device(cfg.device)
    model = SSLMemoryEncoder(
        n_input=cfg.n_input_channels,
        n_value_channels=cfg.n_value_channels,
        n_classes=cfg.n_classes,
        embed_dim=cfg.embed_dim,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        ff_dim=cfg.ff_dim,
        dropout=cfg.dropout,
        max_len=cfg.window_days + 8,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history = []
    best_score = -1.0
    best_path = out_dir / "encoder_ssl_best.pt"
    # Selection criterion: player-ID linear probe on train embeddings held-out by time is expensive;
    # use epoch contrastive+recon loss + periodic player probe on frozen z for train players.
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "rec": 0.0, "view": 0.0, "player": 0.0}
        n = 0
        for xb, yb, pb in train_loader:
            xb = xb.to(device)
            pb = pb.to(device)
            target_values = xb[..., : cfg.n_value_channels]

            x1, mask1 = augment_window(xb, cfg.n_value_channels)
            x2, mask2 = augment_window(xb, cfg.n_value_channels)
            pad1 = day_padding_mask_from_channels(x1, cfg.n_value_channels)
            pad2 = day_padding_mask_from_channels(x2, cfg.n_value_channels)

            pred1 = model.reconstruct(x1, key_padding_mask=pad1)
            pred2 = model.reconstruct(x2, key_padding_mask=pad2)
            rec = 0.5 * (
                reconstruction_loss(pred1, target_values, mask1)
                + reconstruction_loss(pred2, target_values, mask2)
            )

            z1 = model.encode(x1, key_padding_mask=pad1)
            z2 = model.encode(x2, key_padding_mask=pad2)
            p1 = model.project(z1)
            p2 = model.project(z2)
            view_loss = nt_xent_loss(p1, p2, temperature=0.2)

            # player contrastive on mean of two views
            z_mean = 0.5 * (z1 + z2)
            player_loss = player_supervised_contrastive(z_mean, pb, temperature=0.2)

            loss = rec + view_loss + 0.5 * player_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = xb.size(0)
            totals["loss"] += float(loss.item()) * bs
            totals["rec"] += float(rec.item()) * bs
            totals["view"] += float(view_loss.item()) * bs
            totals["player"] += float(player_loss.item()) * bs
            n += bs

        # Probe metrics on held-out players using frozen embeddings
        probes = _probe_metrics(model, ds, train_idx, test_idx, device, cfg)
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / max(n, 1),
            "rec_loss": totals["rec"] / max(n, 1),
            "view_loss": totals["view"] / max(n, 1),
            "player_loss": totals["player"] / max(n, 1),
            **probes,
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}  loss={row['train_loss']:.4f}  "
            f"rec={row['rec_loss']:.4f}  view={row['view_loss']:.4f}  "
            f"player={row['player_loss']:.4f}  "
            f"ts_acc={row['ts_probe_acc']:.3f}  player_acc={row['player_probe_acc']:.3f}"
        )

        # Prefer player probe; break ties with ts probe
        score = row["player_probe_acc"] + 0.15 * row["ts_probe_acc"]
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "train_idx": train_idx.tolist(),
                    "test_idx": test_idx.tolist(),
                    "player_classes": le.classes_.tolist(),
                    "cfg": {
                        "n_input": cfg.n_input_channels,
                        "n_value_channels": cfg.n_value_channels,
                        "n_classes": cfg.n_classes,
                        "embed_dim": cfg.embed_dim,
                        "n_heads": cfg.n_heads,
                        "n_layers": cfg.n_layers,
                        "ff_dim": cfg.ff_dim,
                        "dropout": cfg.dropout,
                        "window_days": cfg.window_days,
                    },
                },
                best_path,
            )

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    # Export embeddings via backbone encode
    class _Wrap(Dataset):
        def __init__(self, X):
            self.X = torch.from_numpy(X.astype(np.float32))

        def __len__(self):
            return len(self.X)

        def __getitem__(self, i):
            return self.X[i], 0

    wrap = _Wrap(X)
    embeddings, _, _ = _encode_ssl(model, wrap, device, cfg.n_value_channels, cfg.batch_size)

    # logits for Team×Season via linear probe fit on train
    ts_clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    sc = StandardScaler()
    ts_clf.fit(sc.fit_transform(embeddings[train_idx]), y[train_idx])
    logits = ts_clf.predict_proba(sc.transform(embeddings))
    preds = logits.argmax(axis=1)

    np.savez_compressed(
        out_dir / "embeddings.npz",
        z=embeddings,
        logits=logits.astype(np.float32),
        pred=preds.astype(np.int64),
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
    )
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    split_info = {
        "backend": "ssl_reconstruction_contrastive",
        "n_train_windows": int(len(train_idx)),
        "n_test_windows": int(len(test_idx)),
        "n_train_players": len({meta[i]["player_key"] for i in train_idx}),
        "n_test_players": len({meta[i]["player_key"] for i in test_idx}),
        "best_score": best_score,
        "best_player_probe_acc": max(h["player_probe_acc"] for h in history),
        "best_ts_probe_acc": max(h["ts_probe_acc"] for h in history),
    }
    (out_dir / "split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    return {"history": history, "split_info": split_info, "embeddings": embeddings, "out_dir": out_dir}


@torch.no_grad()
def _encode_ssl(model, ds, device, n_value_channels, batch_size):
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    zs = []
    for xb, _ in loader:
        xb = xb.to(device)
        pad = day_padding_mask_from_channels(xb, n_value_channels)
        z = model.encode(xb, key_padding_mask=pad)
        zs.append(z.cpu().numpy())
    z = np.concatenate(zs)
    return z, None, None


@torch.no_grad()
def _probe_metrics(model, ds, train_idx, test_idx, device, cfg) -> dict:
    model.eval()
    # encode train+test subsets
    idx_all = np.concatenate([train_idx, test_idx])
    xs = ds.X[idx_all].to(device)
    pad = day_padding_mask_from_channels(xs, cfg.n_value_channels)
    # encode in chunks
    zs = []
    for start in range(0, len(xs), cfg.batch_size):
        xb = xs[start : start + cfg.batch_size]
        pb = pad[start : start + cfg.batch_size]
        zs.append(model.encode(xb, key_padding_mask=pb).cpu().numpy())
    z = np.concatenate(zs)
    y = ds.y[idx_all].numpy()
    p = ds.player_ids[idx_all].numpy()
    n_tr = len(train_idx)
    z_tr, z_te = z[:n_tr], z[n_tr:]
    y_tr, y_te = y[:n_tr], y[n_tr:]
    p_tr, p_te = p[:n_tr], p[n_tr:]

    sc = StandardScaler()
    clf_ts = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf_ts.fit(sc.fit_transform(z_tr), y_tr)
    ts_acc = float(accuracy_score(y_te, clf_ts.predict(sc.transform(z_te)))) if len(z_te) else 0.0

    # player probe: only players seen in train (intersection)
    train_players = set(p_tr.tolist())
    te_mask = np.array([pi in train_players for pi in p_te])
    if te_mask.sum() >= 5 and len(np.unique(p_tr)) >= 2:
        # For held-out *players*, player-ID probe is undefined for unseen IDs.
        # Use temporal split within train players instead for monitoring.
        scp = StandardScaler()
        clf_p = LogisticRegression(max_iter=1000, solver="lbfgs")
        # random window holdout within train
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(z_tr))
        cut = int(0.7 * len(perm))
        trp, vlp = perm[:cut], perm[cut:]
        clf_p.fit(scp.fit_transform(z_tr[trp]), p_tr[trp])
        player_acc = float(accuracy_score(p_tr[vlp], clf_p.predict(scp.transform(z_tr[vlp]))))
    else:
        player_acc = 0.0

    return {"ts_probe_acc": ts_acc, "player_probe_acc": player_acc}
