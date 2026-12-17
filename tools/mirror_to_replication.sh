#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# mirror_to_replication.sh -- keep the package copy in the replication repo
# identical to this repository.
#
#   tools/mirror_to_replication.sh <replication-repo>          # write the mirror
#   tools/mirror_to_replication.sh <replication-repo> --check  # verify only (exit 1 if stale)
#
# ddnests (this repository) is the ONE source of the package code. The
# replication repo (github.com/m-almagro/DataDrivenNests_Replication) carries a
# copy under Package/DataDrivenNests, named DataDrivenNests for the paper. This
# script generates that copy: src/, test/, examples/, README.md, Project.toml,
# LICENSE and .gitignore, with the module renamed ddnests -> DataDrivenNests (URLs
# of this repository are left alone). Nothing else changes, so the two copies
# run identical code. Edit the package HERE, then re-run this script.
# ---------------------------------------------------------------------------
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${1:?usage: $0 <replication-repo> [--check]}"
MODE="${2:-write}"
DEST="$REPO/Package/DataDrivenNests"
[ -e "$REPO/.git" ] || { echo "not a git repository: $REPO"; exit 1; }

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
OUT="$TMP/DataDrivenNests"; mkdir -p "$OUT"
rename () {   # module name only; keep github.com/m-almagro/ddnests URLs
  perl -pe 's{(?<!m-almagro/)\bddnests\b}{DataDrivenNests}g' "$1" > "$2"
}
for d in src test examples; do
  (cd "$SRC" && find "$d" -type f \( -name '*.jl' -o -name '*.md' -o -name '*.toml' -o -name '*.csv' \)) |
  while read -r f; do
    t="$OUT/${f/src\/ddnests.jl/src/DataDrivenNests.jl}"
    mkdir -p "$(dirname "$t")"; rename "$SRC/$f" "$t"
  done
done
rename "$SRC/README.md"    "$OUT/README.md"
rename "$SRC/Project.toml" "$OUT/Project.toml"
cp "$SRC/LICENSE" "$OUT/LICENSE"
cp "$SRC/.gitignore" "$OUT/.gitignore"
REV="$(git -C "$SRC" rev-parse --short HEAD)$([ -z "$(git -C "$SRC" status --porcelain -- src test examples README.md Project.toml LICENSE .gitignore)" ] || echo '+local changes')"
cat > "$OUT/MIRROR.md" <<EOF
# Generated copy -- do not edit here

This folder is generated from the package repository
[github.com/m-almagro/ddnests](https://github.com/m-almagro/ddnests) by
\`tools/mirror_to_replication.sh\` (source revision: \`$REV\`). The code is
identical; only the module name differs (\`ddnests\` -> \`DataDrivenNests\`).

To change the package, edit ddnests and re-run, from the ddnests folder:

    tools/mirror_to_replication.sh <path to DataDrivenNests_Replication>

\`--check\` verifies that this copy is up to date.
EOF

if [ "$MODE" = "--check" ]; then
  if diff -rq -x MIRROR.md -x .DS_Store "$OUT" "$DEST" >/dev/null 2>&1; then
    echo "OK: $DEST is identical to ddnests ($REV)"; exit 0
  else
    echo "STALE: $DEST differs from ddnests ($REV):"; diff -rq -x MIRROR.md -x .DS_Store "$OUT" "$DEST" | head -40; exit 1
  fi
fi
mkdir -p "$DEST"
rsync -a --delete --exclude '.DS_Store' "$OUT/" "$DEST/"
echo "wrote $DEST from ddnests ($REV)"
