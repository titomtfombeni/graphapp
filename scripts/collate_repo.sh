#!/usr/bin/env bash
# Collate repository source files (.py, .toml, .yml, .txt, .gitignore)
# into a single indexed text file for review, archiving, or sharing.
#
# Usage:
#   ./scripts/collate_repo.sh                       # writes ./repo_snapshot.txt
#   ./scripts/collate_repo.sh my_snapshot.txt       # custom output path
#   ./scripts/collate_repo.sh --include-docs        # also include .md and .tex

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_FILE="repo_snapshot.txt"
INCLUDE_DOCS="false"

for arg in "$@"; do
    case "$arg" in
        --include-docs)
            INCLUDE_DOCS="true"
            ;;
        -h|--help)
            sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            OUT_FILE="$arg"
            ;;
    esac
done

cd "$REPO_ROOT"

python3 - "$OUT_FILE" "$INCLUDE_DOCS" <<'PY'
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
include_docs = sys.argv[2] == "true"

exts = {".py", ".toml", ".yml", ".txt"}
if include_docs:
    exts |= {".md", ".tex"}

names = {".gitignore"}
skip_dirs = {
    ".git",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "graphapp.egg-info",
}
skip_files = {out_path.name, "repo_snapshot.txt", "graphapp_modules.txt"}

files = sorted(
    p
    for p in Path(".").rglob("*")
    if p.is_file()
    and p.name not in skip_files
    and not (skip_dirs & set(p.parts))
    and (p.suffix in exts or p.name in names)
)

out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as out:
    out.write(f"Repository snapshot: {len(files)} files\n")
    out.write("Files included:\n")
    for p in files:
        out.write(f"  - {p.as_posix()}\n")
    for p in files:
        out.write(f"\n{'=' * 80}\nFILE: {p.as_posix()}\n{'=' * 80}\n")
        out.write(p.read_text(encoding="utf-8", errors="replace").rstrip() + "\n")

print(f"Wrote {len(files)} files to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
PY
