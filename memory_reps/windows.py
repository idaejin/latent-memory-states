"""Build 28-day masked multivariate windows from analysis_player_day."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import TEAM_SEASON_LABELS, PoCConfig


def _load_player_day(db_path: Path) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    try:
        day = pd.read_sql_query(
            """
            SELECT
              team,
              player_key,
              player_uuid,
              date,
              internal_daily_load,
              internal_fatigue,
              internal_soreness,
              internal_sleep_quality,
              internal_sleep_duration,
              internal_stress,
              internal_readiness,
              internal_acwr,
              internal_atl,
              internal_ctl28,
              external_speed_sum,
              external_inst_acc_impulse_sum,
              external_heart_rate_mean,
              external_objective_duration_seconds
            FROM analysis_player_day
            """,
            con,
        )
        games = pd.read_sql_query(
            """
            SELECT DISTINCT player_key, date, 1 AS match_exposure
            FROM game_performance
            """,
            con,
        )
    finally:
        con.close()

    day["date"] = pd.to_datetime(day["date"])
    games["date"] = pd.to_datetime(games["date"])
    day = day.merge(games, on=["player_key", "date"], how="left")
    day["match_exposure"] = day["match_exposure"].fillna(0.0)
    day["season"] = day["date"].dt.year.astype(int)
    # calendar year is a coarse season proxy; SoccerMon folders are year-labeled
    day["team_season_label"] = [
        TEAM_SEASON_LABELS.get((t, int(s)), -1) for t, s in zip(day["team"], day["season"])
    ]
    day = day[day["team_season_label"] >= 0].copy()
    day = day.sort_values(["player_key", "date"]).reset_index(drop=True)
    return day


def _channel_matrix(player_df: pd.DataFrame, channels: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((len(player_df), len(channels)), dtype=np.float32)
    masks = np.zeros((len(player_df), len(channels)), dtype=np.float32)
    for j, col in enumerate(channels):
        series = player_df[col].to_numpy(dtype=np.float64)
        observed = np.isfinite(series)
        # treat exact zeros on sparse external channels as missing if never observed nonzero —
        # keep simple: NaN/None missing only; zeros are valid (rest days / no match)
        values[observed, j] = series[observed].astype(np.float32)
        masks[observed, j] = 1.0
    return values, masks


def _standardize_fit(values: np.ndarray, masks: np.ndarray) -> dict[str, list[float]]:
    """Per-channel mean/std over observed entries only."""
    means: list[float] = []
    stds: list[float] = []
    for j in range(values.shape[1]):
        obs = masks[:, j] > 0.5
        if obs.sum() == 0:
            means.append(0.0)
            stds.append(1.0)
            continue
        m = float(values[obs, j].mean())
        s = float(values[obs, j].std())
        if not np.isfinite(s) or s < 1e-6:
            s = 1.0
        means.append(m)
        stds.append(s)
    return {"mean": means, "std": stds}


def _apply_standardize(values: np.ndarray, masks: np.ndarray, stats: dict[str, list[float]]) -> np.ndarray:
    out = values.copy()
    means = np.asarray(stats["mean"], dtype=np.float32)
    stds = np.asarray(stats["std"], dtype=np.float32)
    for j in range(out.shape[1]):
        obs = masks[:, j] > 0.5
        out[obs, j] = (out[obs, j] - means[j]) / stds[j]
        out[~obs, j] = 0.0
    return out


def build_windows(cfg: PoCConfig) -> dict[str, np.ndarray | list | dict]:
    """
    Returns a dict with:
      X: (N, T, 2C) float32 — values then masks interleaved as [v0,m0,v1,m1,...] or stacked
      y: (N,) int64 team×season
      meta: list of dicts (player_key, end_date, team, season, ...)
      interpret: (N, K) window-level summaries for post-hoc correlation
      channel_stats: standardization used on values
    """
    day = _load_player_day(cfg.db_path)
    channels = cfg.value_channels
    T = cfg.window_days

    # Store raw (unstandardized) values; train-only standardization is applied in train.py.
    Xs: list[np.ndarray] = []
    ys: list[int] = []
    metas: list[dict] = []
    interprets: list[np.ndarray] = []

    # Shuffle players so --max-windows smoke tests cover all teams/seasons.
    player_keys = day["player_key"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(player_keys)

    for player_key in player_keys:
        pdf = day[day["player_key"] == player_key].sort_values("date").reset_index(drop=True)
        if len(pdf) < cfg.min_observed_days:
            continue

        # Prefer true calendar alignment when dates are daily; fill gaps as missing days.
        date_min = pdf["date"].iloc[0]
        date_max = pdf["date"].iloc[-1]
        full_idx = pd.date_range(date_min, date_max, freq="D")
        aligned = pdf.set_index("date").reindex(full_idx)
        cal = aligned.reset_index().rename(columns={"index": "date"})
        for col in ("team", "player_key", "player_uuid", "season", "team_season_label"):
            if col in cal.columns:
                cal[col] = cal[col].ffill().bfill()
        if "match_exposure" in cal.columns:
            cal["match_exposure"] = cal["match_exposure"].fillna(0.0)
        for col in channels:
            if col not in cal.columns:
                cal[col] = np.nan

        values, masks = _channel_matrix(cal, channels)
        # Zero-fill missing values; keep masks. Scaling happens after the player split.
        values_filled = values.copy()
        values_filled[masks < 0.5] = 0.0
        n = len(cal)
        if n < T:
            continue

        for end in range(T - 1, n, cfg.stride_days):
            start = end - T + 1
            v = values_filled[start : end + 1]  # (T, C) raw scale
            m = masks[start : end + 1]
            observed_days = float((m.max(axis=1) > 0.5).sum())
            if observed_days < cfg.min_observed_days:
                continue

            # input: concatenate value and mask channels -> (T, 2C)
            x = np.concatenate([v, m], axis=1).astype(np.float32)

            end_row = cal.iloc[end]
            label = int(end_row["team_season_label"])
            if label < 0:
                continue

            # interpretation summaries: mean of raw observed values in window
            raw_v, raw_m = _channel_matrix(cal.iloc[start : end + 1], cfg.interpret_channels)
            interp = np.zeros(len(cfg.interpret_channels), dtype=np.float32)
            for j in range(len(cfg.interpret_channels)):
                obs = raw_m[:, j] > 0.5
                interp[j] = float(raw_v[obs, j].mean()) if obs.any() else np.nan

            Xs.append(x)
            ys.append(label)
            metas.append(
                {
                    "player_key": str(end_row["player_key"]),
                    "team": str(end_row["team"]),
                    "season": int(end_row["season"]),
                    "end_date": str(pd.Timestamp(end_row["date"]).date()),
                    "start_date": str(pd.Timestamp(cal.iloc[start]["date"]).date()),
                    "observed_days": observed_days,
                    "team_season_label": label,
                }
            )
            interprets.append(interp)

            if cfg.max_windows is not None and len(Xs) >= cfg.max_windows:
                break
        if cfg.max_windows is not None and len(Xs) >= cfg.max_windows:
            break

    if not Xs:
        raise RuntimeError("No windows constructed; check DB path and coverage.")

    return {
        "X": np.stack(Xs, axis=0),
        "y": np.asarray(ys, dtype=np.int64),
        "meta": metas,
        "interpret": np.stack(interprets, axis=0),
        "interpret_names": list(cfg.interpret_channels),
        "channel_stats": None,  # filled after train-player fit in train.py
        "value_channels": list(channels),
        "window_days": T,
        "standardized": False,
    }


def save_windows(bundle: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "windows.npz",
        X=bundle["X"],
        y=bundle["y"],
        interpret=bundle["interpret"],
    )
    meta_path = out_dir / "windows_meta.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for row in bundle["meta"]:
            f.write(json.dumps(row) + "\n")
    side = {
        "interpret_names": bundle["interpret_names"],
        "channel_stats": bundle.get("channel_stats"),
        "value_channels": bundle["value_channels"],
        "window_days": bundle["window_days"],
        "n_windows": int(bundle["X"].shape[0]),
        "X_shape": list(bundle["X"].shape),
        "standardized": bool(bundle.get("standardized", False)),
    }
    (out_dir / "windows_side.json").write_text(json.dumps(side, indent=2), encoding="utf-8")


def load_windows(out_dir: Path) -> dict:
    data = np.load(out_dir / "windows.npz")
    meta = [json.loads(line) for line in (out_dir / "windows_meta.jsonl").read_text().splitlines() if line]
    side = json.loads((out_dir / "windows_side.json").read_text())
    return {
        "X": data["X"],
        "y": data["y"],
        "interpret": data["interpret"],
        "meta": meta,
        **side,
    }


def fit_channel_stats_from_windows(
    X: np.ndarray, train_idx: np.ndarray, n_value_channels: int
) -> dict[str, list[float]]:
    """Fit per-channel mean/std using only training windows and observed days."""
    values = X[train_idx, :, :n_value_channels]
    masks = X[train_idx, :, n_value_channels : 2 * n_value_channels]
    flat_v = values.reshape(-1, n_value_channels)
    flat_m = masks.reshape(-1, n_value_channels)
    return _standardize_fit(flat_v, flat_m)


def apply_channel_stats_to_windows(
    X: np.ndarray, stats: dict[str, list[float]], n_value_channels: int
) -> np.ndarray:
    """Return a copy of X with value channels standardized; masks unchanged."""
    out = X.copy()
    values = out[:, :, :n_value_channels]
    masks = out[:, :, n_value_channels : 2 * n_value_channels]
    N, T, C = values.shape
    flat_v = values.reshape(-1, C)
    flat_m = masks.reshape(-1, C)
    flat_z = _apply_standardize(flat_v, flat_m, stats)
    out[:, :, :n_value_channels] = flat_z.reshape(N, T, C)
    return out


def windows_summary(bundle: dict) -> pd.DataFrame:
    meta = pd.DataFrame(bundle["meta"])
    y = bundle["y"]
    summary = (
        meta.groupby(["team", "season"], as_index=False)
        .agg(n_windows=("player_key", "size"), n_players=("player_key", "nunique"), mean_obs=("observed_days", "mean"))
        .sort_values(["team", "season"])
    )
    summary["label_check"] = [
        TEAM_SEASON_LABELS[(t, int(s))] for t, s in zip(summary["team"], summary["season"])
    ]
    # class counts
    counts = pd.Series(y).value_counts().sort_index()
    summary["class_count"] = summary["label_check"].map(counts)
    return summary
