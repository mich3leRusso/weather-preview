#!/bin/bash
# Put the repository path into the yaml configs (data, graph, checkpoint and output paths).
# The configs ship with the placeholder /path/to/anemoi-o48-mlwp; after a move or copy of the repository
# they still hold the old path, recorded in configs/anemoi312/.repo_root. Both are replaced.
# Called by run.sh; safe to run any number of times.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$REPO" in *" "*) echo "The repository path contains spaces, which Hydra overrides do not accept: $REPO" >&2; exit 1 ;; esac
cd "$REPO"

esc() { printf '%s' "$1" | sed 's/[][\\.*^$|&#+?(){}/]/\\&/g'; }   # escape a path for a sed/grep regex
for OLD in /path/to/anemoi-o48-mlwp $(cat configs/anemoi312/.repo_root 2>/dev/null || true); do
  [ "$OLD" = "$REPO" ] && continue
  # whole paths only: OLD followed by /, a quote, a space or the end of the line (a/repo must not match a/repo2)
  pat="$(esc "$OLD")([/\"' ]|$)"
  { grep -rlE --include='*.yaml' "$pat" configs || true; } | while read -r f; do
    sed -E -i "s#$pat#$(esc "$REPO")\\1#g" "$f"
    echo "configs: $f now points to $REPO"
  done
done
echo "$REPO" > configs/anemoi312/.repo_root
