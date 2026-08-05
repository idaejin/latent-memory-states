# Data (not distributed)

Raw SoccerMon files and local database builds are **excluded** from this repository
(size and data-use agreements).

## Public SoccerMon release

- Midoglu, C., Kjæreng Winther, A., Boeker, M. et al. (2024).
  A large-scale multivariate soccer athlete health, performance, and position monitoring dataset.
  *Scientific Data*, 11, 553.
  https://doi.org/10.1038/s41597-024-03386-x
- Zenodo archive: https://doi.org/10.5281/zenodo.10033832

## Local path expected by this code

Place a SQLite database (or set an absolute path) so that:

```bash
export SOCCERMON_DB=/absolute/path/to/soccermon.sqlite
```

Alternatively copy/symlink to:

```text
data/soccermon.sqlite
```

The Python pipeline expects a player-day table with the monitoring channels listed in
`memory_reps/config.py` (`VALUE_CHANNELS`, `INTERPRET_CHANNELS`).
If you start from the Zenodo release, build an analogous daily panel first
(see `docs/REPRODUCIBILITY.md`).
