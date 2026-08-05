"""Rotation-aware evaluation metrics for latent memory recovery."""

from __future__ import annotations

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _center(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def procrustes_correlation(M_hat: np.ndarray, M_true: np.ndarray) -> float:
    """After centering and orthogonal Procrustes, correlation of vectorized aligned states."""
    A = _center(M_hat)
    B = _center(M_true)
    # Match dimensions via PCA if needed
    d = min(A.shape[1], B.shape[1])
    if A.shape[1] > d:
        A = PCA(d, random_state=0).fit_transform(A)
    if B.shape[1] > d:
        B = PCA(d, random_state=0).fit_transform(B)
    R, _ = orthogonal_procrustes(A, B)
    A_al = A @ R
    num = np.sum(A_al * B)
    den = np.sqrt(np.sum(A_al**2) * np.sum(B**2)) + 1e-12
    return float(num / den)


def mean_canonical_correlation(M_hat: np.ndarray, M_true: np.ndarray, n_comp: int | None = None) -> float:
    A = StandardScaler().fit_transform(M_hat)
    B = StandardScaler().fit_transform(M_true)
    k = n_comp or min(A.shape[1], B.shape[1], 3)
    k = max(1, min(k, A.shape[0] - 1))
    cca = CCA(n_components=k, max_iter=500)
    try:
        U, V = cca.fit_transform(A, B)
    except Exception:
        return float("nan")
    cors = [np.corrcoef(U[:, i], V[:, i])[0, 1] for i in range(k)]
    return float(np.nanmean(cors))


def pairwise_distance_correlation(M_hat: np.ndarray, M_true: np.ndarray, max_pairs: int = 5000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    n = M_hat.shape[0]
    if n < 3:
        return float("nan")
    # subsample pairs
    i = rng.integers(0, n, size=max_pairs)
    j = rng.integers(0, n, size=max_pairs)
    ok = i != j
    i, j = i[ok], j[ok]
    d_hat = np.linalg.norm(M_hat[i] - M_hat[j], axis=1)
    d_true = np.linalg.norm(M_true[i] - M_true[j], axis=1)
    if d_hat.std() < 1e-12 or d_true.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(d_hat, d_true)[0, 1])


def within_between_cosine(M: np.ndarray, subjects: np.ndarray) -> dict:
    # subsample for speed
    M_n = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    uniq = np.unique(subjects)
    within = []
    for s in uniq:
        idx = np.where(subjects == s)[0]
        if len(idx) < 2:
            continue
        S = M_n[idx] @ M_n[idx].T
        iu = np.triu_indices(len(idx), k=1)
        within.append(float(S[iu].mean()))
    # between: sample pairs of different subjects
    rng = np.random.default_rng(0)
    between = []
    for _ in range(min(2000, max(100, len(subjects)))):
        a, b = rng.integers(0, len(subjects), size=2)
        if subjects[a] == subjects[b]:
            continue
        between.append(float(M_n[a] @ M_n[b]))
    w = float(np.median(within)) if within else float("nan")
    b = float(np.median(between)) if between else float("nan")
    ratio = w / (abs(b) + 1e-12) if np.isfinite(w) and np.isfinite(b) else float("nan")
    return {"within_cos": w, "between_cos": b, "wb_ratio": ratio}


def persistence_curve(M: np.ndarray, subjects: np.ndarray, t_end: np.ndarray, lags: list[int]) -> dict:
    M_n = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    out = {}
    for h in lags:
        vals = []
        for s in np.unique(subjects):
            idx = np.where(subjects == s)[0]
            order = np.argsort(t_end[idx])
            idx = idx[order]
            te = t_end[idx]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    # approximate lag in window steps
                    step = b - a
                    if step == h:
                        vals.append(float(M_n[idx[a]] @ M_n[idx[b]]))
                        break
        out[f"rho_lag{h}"] = float(np.median(vals)) if vals else float("nan")
    return out


def regime_probe_accuracy(M: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> float:
    if len(np.unique(y[train])) < 2:
        return float("nan")
    clf = LogisticRegression(max_iter=500)
    clf.fit(M[train], y[train])
    return float(accuracy_score(y[test], clf.predict(M[test])))


def downstream_reusability(
    M: np.ndarray,
    m0: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
) -> dict:
    """Two outcomes from different true components; freeze representation."""
    y1 = m0[:, 0] + 0.1 * np.random.default_rng(0).normal(size=m0.shape[0])
    logits = m0[:, min(1, m0.shape[1] - 1)]
    p = 1 / (1 + np.exp(-logits))
    y2 = (np.random.default_rng(1).random(len(p)) < p).astype(int)

    reg = Ridge(alpha=1.0)
    reg.fit(M[train], y1[train])
    r2 = float(r2_score(y1[test], reg.predict(M[test])))

    if len(np.unique(y2[train])) < 2:
        acc = float("nan")
    else:
        clf = LogisticRegression(max_iter=400)
        clf.fit(M[train], y2[train])
        acc = float(accuracy_score(y2[test], clf.predict(M[test])))
    return {"down_r2": r2, "down_acc": acc}


def evaluate_representation(
    M_hat: np.ndarray,
    m0: np.ndarray,
    subjects: np.ndarray,
    t_end: np.ndarray,
    y_regime: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
) -> dict:
    out = {
        "procrustes_corr": procrustes_correlation(M_hat[test], m0[test]),
        "mean_cca": mean_canonical_correlation(M_hat[test], m0[test]),
        "dist_corr": pairwise_distance_correlation(M_hat[test], m0[test]),
        "regime_acc": regime_probe_accuracy(M_hat, y_regime, train, test),
    }
    out.update(within_between_cosine(M_hat[test], subjects[test]))
    out.update(persistence_curve(M_hat[test], subjects[test], t_end[test], lags=[1, 2, 3]))
    out.update(downstream_reusability(M_hat, m0, train, test))
    # true personalization reference
    true_wb = within_between_cosine(m0[test], subjects[test])
    out["oracle_wb_ratio"] = true_wb["wb_ratio"]
    out["oracle_procrustes"] = 1.0
    return out
