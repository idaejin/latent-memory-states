"""Estimators of the memory operator for simulations."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, TensorDataset

# Allow importing parent package model
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

from memory_reps.model import (  # noqa: E402
    LinearWindowEncoder as _LinearWindowEncoder,
    MemoryLSTM,
    MemoryTransformer,
    day_padding_mask_from_channels,
)


def classical_summaries(X_vals: np.ndarray) -> np.ndarray:
    """
    X_vals: (n, W, p) observed values (zeros for missing).
    Returns concatenated hand-crafted summaries (n, p*4):
      last day, mean_7, mean_W, ewma.
    """
    n, W, p = X_vals.shape
    last = X_vals[:, -1, :]
    mean_w = X_vals.mean(axis=1)
    w7 = min(7, W)
    mean_7 = X_vals[:, -w7:, :].mean(axis=1)
    alpha = 2 / (7 + 1)
    ewma = np.zeros((n, p))
    for t in range(W):
        ewma = alpha * X_vals[:, t, :] + (1 - alpha) * ewma
    return np.concatenate([last, mean_7, mean_w, ewma], axis=1).astype(np.float32)


def pca_lagged(X_vals: np.ndarray, d: int = 8) -> tuple[np.ndarray, PCA]:
    flat = X_vals.reshape(X_vals.shape[0], -1)
    k = min(d, flat.shape[0] - 1, flat.shape[1])
    pca = PCA(n_components=k, random_state=0)
    Z = pca.fit_transform(flat)
    return Z.astype(np.float32), pca


def linear_encoder_fit(
    X: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    d: int = 8,
) -> np.ndarray:
    """Flatten window → PCA + Ridge multiclass scores as a linear state."""
    flat = X.reshape(X.shape[0], -1)
    pca = PCA(n_components=min(d, flat.shape[1], flat.shape[0] - 1), random_state=0)
    Z = pca.fit_transform(flat)
    Y = np.eye(len(np.unique(y)))[y]
    reg = Ridge(alpha=1.0)
    reg.fit(flat[train], Y[train])
    scores = reg.predict(flat)
    return np.concatenate([Z, scores], axis=1).astype(np.float32)


def _train_torch_encoder(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    n_value_channels: int,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
) -> np.ndarray:
    import gc

    device_t = torch.device(device)
    model = model.to(device_t)
    Xt = torch.from_numpy(X[train_idx])
    yt = torch.from_numpy(y[train_idx])
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)
    classes, counts = np.unique(y[train_idx], return_counts=True)
    w = np.ones(int(y.max()) + 1, dtype=np.float32)
    for c, cnt in zip(classes, counts):
        w[int(c)] = 1.0 / max(cnt, 1)
    w = w * (len(w) / w.sum())
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, device=device_t))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device_t)
            yb = yb.to(device_t)
            pad = day_padding_mask_from_channels(xb, n_value_channels)
            opt.zero_grad()
            _, logits = model(xb, key_padding_mask=pad)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        all_m = []
        for start in range(0, len(X), 256):
            xb = torch.from_numpy(X[start : start + 256]).to(device_t)
            pad = day_padding_mask_from_channels(xb, n_value_channels)
            m, _ = model(xb, key_padding_mask=pad)
            all_m.append(m.cpu().numpy())
    states = np.concatenate(all_m, axis=0).astype(np.float32)
    # Drop trained weights immediately; keep only the extracted table.
    del model, opt, crit, loader, Xt, yt
    if device_t.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return states


def fit_transformer_states(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    n_value_channels: int,
    d: int = 8,
    epochs: int = 15,
    device: str = "cpu",
) -> np.ndarray:
    n_classes = int(y.max()) + 1
    model = MemoryTransformer(
        n_input=X.shape[-1],
        n_classes=n_classes,
        embed_dim=d,
        n_heads=4 if d % 4 == 0 else 2,
        n_layers=2,
        ff_dim=max(32, 2 * d),
        dropout=0.1,
        max_len=X.shape[1] + 2,
    )
    return _train_torch_encoder(
        model, X, y, train_idx, n_value_channels, epochs=epochs, device=device
    )


def fit_lstm_states(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    n_value_channels: int,
    d: int = 8,
    epochs: int = 15,
    device: str = "cpu",
) -> np.ndarray:
    n_classes = int(y.max()) + 1
    model = MemoryLSTM(
        n_input=X.shape[-1],
        n_classes=n_classes,
        embed_dim=d,
        n_layers=2,
        dropout=0.1,
    )
    return _train_torch_encoder(
        model, X, y, train_idx, n_value_channels, epochs=epochs, device=device
    )


def fit_linear_torch_states(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    n_value_channels: int,
    d: int = 8,
    epochs: int = 15,
    device: str = "cpu",
) -> np.ndarray:
    n_classes = int(y.max()) + 1
    model = _LinearWindowEncoder(
        n_input=X.shape[-1],
        n_classes=n_classes,
        embed_dim=d,
        max_len=X.shape[1],
    )
    return _train_torch_encoder(
        model, X, y, train_idx, n_value_channels, epochs=epochs, device=device
    )


DEFAULT_ESTIMATORS = (
    "oracle",
    "classical",
    "pca_lagged",
    "linear_sklearn",
    "transformer",
    "linear_torch",
)


def fit_all_estimators(
    X: np.ndarray,
    y: np.ndarray,
    m0: np.ndarray,
    train_idx: np.ndarray,
    n_value_channels: int,
    d: int = 8,
    epochs: int = 15,
    device: str = "cpu",
    estimators: list[str] | tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Fit selected estimators; torch models are discarded after state extraction."""
    import gc

    wanted = list(estimators) if estimators is not None else list(DEFAULT_ESTIMATORS)
    X_vals = X[..., :n_value_channels]
    out: dict[str, np.ndarray] = {}
    if "oracle" in wanted:
        out["oracle"] = m0.astype(np.float32)
    if "classical" in wanted:
        out["classical"] = classical_summaries(X_vals)
    if "pca_lagged" in wanted:
        Z_pca, _ = pca_lagged(X_vals, d=d)
        out["pca_lagged"] = Z_pca
    if "linear_sklearn" in wanted:
        out["linear_sklearn"] = linear_encoder_fit(X, y, train_idx, d=d)
    if "transformer" in wanted:
        out["transformer"] = fit_transformer_states(
            X, y, train_idx, n_value_channels, d=d, epochs=epochs, device=device
        )
        gc.collect()
    if "lstm" in wanted:
        out["lstm"] = fit_lstm_states(
            X, y, train_idx, n_value_channels, d=d, epochs=epochs, device=device
        )
        gc.collect()
    if "linear_torch" in wanted:
        out["linear_torch"] = fit_linear_torch_states(
            X, y, train_idx, n_value_channels, d=d, epochs=epochs, device=device
        )
        gc.collect()
    return out
