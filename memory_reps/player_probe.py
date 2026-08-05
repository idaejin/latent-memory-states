#!/usr/bin/env python3
"""Ladder step 2: player-identity and temporal continuity probes on frozen embeddings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.windows import load_windows


def main(out_dir: Path | None = None) -> dict:
    out = out_dir or (Path(__file__).resolve().parent / "outputs")
    bundle = load_windows(out)
    emb = np.load(out / "embeddings.npz")
    z = emb["z"].astype(np.float64)
    y_ts = emb["y"]
    meta = pd.DataFrame(bundle["meta"])

    le = LabelEncoder()
    player_y = le.fit_transform(meta["player_key"])
    counts = pd.Series(player_y).value_counts()
    keep = set(counts[counts >= 8].index)
    mask = np.isin(player_y, list(keep))
    z_k, y_k = z[mask], player_y[mask]
    meta_k = meta.loc[mask].reset_index(drop=True)

    train_idx, test_idx = [], []
    for _, idx in meta_k.groupby("player_key").indices.items():
        idx = np.asarray(list(idx))
        order = np.argsort(meta_k.loc[idx, "end_date"].to_numpy())
        idx = idx[order]
        cut = max(1, int(0.7 * len(idx)))
        if len(idx) - cut < 1:
            continue
        train_idx.extend(idx[:cut].tolist())
        test_idx.extend(idx[cut:].tolist())
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)

    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=3000, C=1.0, solver="lbfgs")
    clf.fit(scaler.fit_transform(z_k[train_idx]), y_k[train_idx])
    pred = clf.predict(scaler.transform(z_k[test_idx]))
    player_acc = float(accuracy_score(y_k[test_idx], pred))
    player_f1 = float(f1_score(y_k[test_idx], pred, average="macro"))
    chance = 1.0 / len(np.unique(y_k[train_idx]))

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr, te = next(gss.split(z, y_ts, groups=meta["player_key"]))
    sc2 = StandardScaler()
    clf2 = LogisticRegression(max_iter=3000, solver="lbfgs")
    clf2.fit(sc2.fit_transform(z[tr]), y_ts[tr])
    ts_acc = float(accuracy_score(y_ts[te], clf2.predict(sc2.transform(z[te]))))

    cont_rows = []
    for p, idx in meta.groupby("player_key").indices.items():
        idx = np.asarray(list(idx))
        if len(idx) < 3:
            continue
        order = np.argsort(meta.loc[idx, "end_date"].to_numpy())
        idx = idx[order]
        zn = z[idx] / np.clip(np.linalg.norm(z[idx], axis=1, keepdims=True), 1e-8, None)
        adj = float((zn[:-1] * zn[1:]).sum(axis=1).mean())
        far = float((zn[:-3] * zn[3:]).sum(axis=1).mean()) if len(idx) >= 6 else None
        cont_rows.append(
            {"player_key": p, "adjacent_cosine": adj, "lag3_cosine": far, "n": len(idx)}
        )
    cont = pd.DataFrame(cont_rows)
    cont.to_csv(out / "player_temporal_continuity.csv", index=False)

    diag = json.loads((out / "diagnostics_report.json").read_text())
    split = json.loads((out / "split_info.json").read_text())
    step2 = {
        "n_players_in_probe": int(len(np.unique(y_k[train_idx]))),
        "n_train_windows": int(len(train_idx)),
        "n_test_windows": int(len(test_idx)),
        "player_id_linear_probe_accuracy": player_acc,
        "player_id_linear_probe_macro_f1": player_f1,
        "player_id_chance": chance,
        "team_season_linear_probe_accuracy": ts_acc,
        "team_season_chance": 0.25,
        "temporal_adjacent_cosine_median": float(cont["adjacent_cosine"].median()),
        "temporal_lag3_cosine_median": float(cont["lag3_cosine"].dropna().median()),
        "within_player_mean_cosine_median": diag.get("player_mean_cosine_median"),
        "between_player_mean_cosine": diag.get("between_player_mean_cosine"),
        "knn_player_purity": diag.get("knn_player_purity"),
        "knn_team_season_purity": diag.get("knn_team_season_purity"),
        "transformer_best_test_accuracy": split.get("best_test_accuracy"),
    }
    (out / "player_identity_probe.json").write_text(json.dumps(step2, indent=2), encoding="utf-8")
    print(json.dumps(step2, indent=2))
    return step2


if __name__ == "__main__":
    main()
