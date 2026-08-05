"""Sklearn fallback encoder when PyTorch is unavailable."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import PoCConfig
from .train import player_grouped_split


def _flatten_windows(X: np.ndarray) -> np.ndarray:
    """(N, T, F) -> (N, T*F) with finite fill."""
    flat = X.reshape(X.shape[0], -1).astype(np.float64)
    return np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)


def train_encoder_sklearn(bundle: dict, cfg: PoCConfig) -> dict:
    """
    Fallback PoC: MLP (or logistic) on flattened masked windows.
    Still exports embeddings via a PCA bottleneck for diagnostics.
    """
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, meta = bundle["X"], bundle["y"], bundle["meta"]
    train_idx, test_idx = player_grouped_split(meta, seed=cfg.seed)
    X_flat = _flatten_windows(X)

    # Embedding: PCA of standardized flattened windows (representation, not the classifier itself)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_flat[train_idx])
    pca = PCA(n_components=cfg.embed_dim, random_state=cfg.seed)
    z_train = pca.fit_transform(X_train_s)
    z_all = pca.transform(scaler.transform(X_flat))

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    max_iter=max(50, cfg.epochs * 20),
                    random_state=cfg.seed,
                    early_stopping=True,
                    validation_fraction=0.15,
                ),
            ),
        ]
    )
    # Prefer classifying from the embedding to keep DL/fallback philosophy aligned
    clf.fit(z_train, y[train_idx])
    pred_all = clf.predict(z_all)
    logits = clf.predict_proba(z_all)

    test_acc = float(accuracy_score(y[test_idx], pred_all[test_idx]))
    test_f1 = float(f1_score(y[test_idx], pred_all[test_idx], average="macro"))

    # Also report logistic on embeddings as a linear probe
    lin = LogisticRegression(max_iter=1000, multi_class="multinomial")
    lin.fit(z_train, y[train_idx])
    lin_acc = float(accuracy_score(y[test_idx], lin.predict(z_all[test_idx])))

    history = [
        {
            "epoch": 1,
            "train_loss": None,
            "accuracy": test_acc,
            "macro_f1": test_f1,
            "linear_probe_accuracy": lin_acc,
            "backend": "sklearn_mlp_on_pca",
        }
    ]
    print(
        f"sklearn fallback  test_acc={test_acc:.3f}  macro_f1={test_f1:.3f}  "
        f"linear_probe={lin_acc:.3f}"
    )

    np.savez_compressed(
        out_dir / "embeddings.npz",
        z=z_all.astype(np.float32),
        logits=logits.astype(np.float32),
        pred=pred_all.astype(np.int64),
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
        "best_test_accuracy": test_acc,
        "backend": "sklearn_mlp_on_pca",
        "linear_probe_accuracy": lin_acc,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }
    (out_dir / "split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    (out_dir / "encoder_backend.txt").write_text("sklearn_mlp_on_pca\n", encoding="utf-8")
    return {"history": history, "split_info": split_info, "embeddings": z_all.astype(np.float32), "pred": pred_all}
