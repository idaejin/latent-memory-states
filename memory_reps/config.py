"""Configuration for the 28-day memory representation PoC."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root
DEFAULT_OUT = Path(__file__).resolve().parent / "outputs"


def _default_db() -> Path:
    env = os.environ.get("SOCCERMON_DB")
    if env:
        return Path(env).expanduser()
    for cand in (ROOT / "data" / "soccermon.sqlite", ROOT / "soccermon.sqlite"):
        if cand.exists():
            return cand
    return ROOT / "data" / "soccermon.sqlite"


DEFAULT_DB = _default_db()


# Daily channels used as encoder inputs.
# Values are filled with 0 when missing; companion mask channels flag availability.
VALUE_CHANNELS: tuple[str, ...] = (
    "internal_daily_load",  # session RPE / load proxy
    "internal_fatigue",
    "internal_soreness",
    "internal_sleep_quality",
    "internal_sleep_duration",
    "internal_stress",
    "internal_readiness",
    "external_speed_sum",  # GPS proxy
    "external_inst_acc_impulse_sum",
    "external_heart_rate_mean",
    "external_objective_duration_seconds",
    "match_exposure",  # 1 if game_performance row exists that day
)

# Hand-crafted summaries correlated with embeddings for interpretation (not training targets).
INTERPRET_CHANNELS: tuple[str, ...] = (
    "internal_daily_load",
    "internal_fatigue",
    "internal_soreness",
    "internal_sleep_quality",
    "internal_stress",
    "internal_readiness",
    "internal_acwr",
    "internal_atl",
    "internal_ctl28",
    "external_speed_sum",
    "external_heart_rate_mean",
    "match_exposure",
)

TEAM_SEASON_LABELS: dict[tuple[str, int], int] = {
    ("TeamA", 2020): 0,
    ("TeamA", 2021): 1,
    ("TeamB", 2020): 2,
    ("TeamB", 2021): 3,
}


@dataclass
class PoCConfig:
    db_path: Path = DEFAULT_DB
    out_dir: Path = DEFAULT_OUT
    window_days: int = 28
    stride_days: int = 7
    min_observed_days: int = 7
    embed_dim: int = 32
    n_heads: int = 4
    n_layers: int = 2
    ff_dim: int = 64
    dropout: float = 0.1
    batch_size: int = 64
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "cpu"
    max_windows: int | None = None  # set for smoke tests
    value_channels: tuple[str, ...] = field(default_factory=lambda: VALUE_CHANNELS)
    interpret_channels: tuple[str, ...] = field(default_factory=lambda: INTERPRET_CHANNELS)

    @property
    def n_value_channels(self) -> int:
        return len(self.value_channels)

    @property
    def n_input_channels(self) -> int:
        # value + availability mask for each channel
        return 2 * self.n_value_channels

    @property
    def n_classes(self) -> int:
        return len(TEAM_SEASON_LABELS)
