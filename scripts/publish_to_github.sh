#!/usr/bin/env bash
# Publish this repository to GitHub (run locally after authenticating).
set -euo pipefail

REPO_NAME="${REPO_NAME:-latent-memory-states}"
VISIBILITY="${VISIBILITY:-public}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
GITDIR="${GITDIR:-/tmp/latent-memory-states.git}"

echo "==> Re-authenticate if needed:"
echo "    gh auth login -h github.com"
gh auth status

if [[ ! -d "$GITDIR" ]]; then
  echo "==> Creating local git history in $GITDIR"
  rm -rf "$GITDIR"
  git init --bare "$GITDIR"
  git --git-dir="$GITDIR" --work-tree="$ROOT" add -A
  git --git-dir="$GITDIR" --work-tree="$ROOT" \
    -c user.email="Dae-Jin.Lee@ie.edu" -c user.name="Dae-Jin Lee" \
    commit -m "Initial public release: latent memory table code and manuscript."
fi

WORK=/tmp/lms-publish-$$
rm -rf "$WORK"
git clone "$GITDIR" "$WORK"
cd "$WORK"

if gh repo view "idaejin/${REPO_NAME}" >/dev/null 2>&1; then
  echo "==> Remote exists; pushing main"
  git remote remove origin 2>/dev/null || true
  git remote add origin "https://github.com/idaejin/${REPO_NAME}.git"
  git push -u origin HEAD:main
else
  echo "==> Creating github.com/idaejin/${REPO_NAME} (${VISIBILITY})"
  gh repo create "idaejin/${REPO_NAME}" --"${VISIBILITY}" --source=. --remote=origin --push \
    --description "Latent memory tables for longitudinal athlete monitoring (CSDA manuscript companion)"
fi

echo "==> Done: https://github.com/idaejin/${REPO_NAME}"
