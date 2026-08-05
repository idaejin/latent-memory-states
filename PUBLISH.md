# Publishing to GitHub (one-time)

The local companion tree is ready at:

```text
/Volumes/WD_Elements/SoccerMon/latent-memory-states-repo
```

Git history currently lives in a bare repo (sandbox limitation on this external volume):

```text
/tmp/latent-memory-states.git
```

## Push (requires a valid `gh` login)

In a normal terminal (outside Cursor sandbox if needed):

```bash
gh auth login -h github.com
# choose GitHub.com → HTTPS → login with browser / token

cd /Volumes/WD_Elements/SoccerMon/latent-memory-states-repo
bash scripts/publish_to_github.sh
```

This creates **https://github.com/idaejin/latent-memory-states** (public) and pushes `main`.

## What is included

- `memory_reps/` Python package + `sim/`
- `R/fit_gamm_mgcv.R`
- `paper/` manuscript + figures
- `docs/REPRODUCIBILITY.md`, `README.md`, `LICENSE`, `.gitignore`
- **No** `soccermon.sqlite`, raw zips, or `outputs/`

## Manuscript

The draft already cites:

`https://github.com/idaejin/latent-memory-states`
