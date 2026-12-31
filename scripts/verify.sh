#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/6] Running zero-leakage and core/cli purity checks..."
python3 - <<'PY'
from pathlib import Path
import re
import sys
import subprocess

root = Path(".")
forbidden_hex = [
    "2f55736572732f",          # home root
    "2f566f6c756d65732f",      # external vol
    "64756c616c6d34",          # host 1
    "64756c616c6d35",          # host 2
    "6d61636d696e69",          # host 3
    "6167656e74626f78",        # host 4
    "7261746e61",              # user 1
    "6d6464656c75616972",      # user 2
    "40676d61696c2e636f6d",    # personal email domain
]
forbidden = [bytes.fromhex(h).decode("ascii") for h in forbidden_hex]
junk = re.compile(r"(^|/)(?:\.(?:status|prompt\.txt|runner\.sh|run\.log|events\.jsonl|last\.md)|.*\.(?:DONE|log|dta)|target/.*|__pycache__/.*)$")
tracked = subprocess.check_output(["git","ls-files","-z"]).decode().split("\0")
bad = [f for f in tracked if junk.search(f) or f.startswith(".github/workflows/")]
if bad:
    sys.exit(f"Forbidden tracked files {bad}")
files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"]).decode()
leaks = []
for name in files.split("\0"):
    p = root/name
    if not p.is_file():
        continue
    if p.stat().st_size > 3_000_000:
        sys.exit(f"File exceeds 3 MB {p}")
    try:
        txt = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for pat in forbidden:
        if pat.lower() in txt.lower():
            leaks.append(f"{p}: matched forbidden literal")
if leaks:
    print("ERROR: Leakage check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

bad_tokens = [
    ".unwrap" + "(",
    ".expect" + "(",
    "panic" + "!",
    "todo" + "!",
    "unimplemented" + "!",
]
purity_hits = []
for src_dir in [Path("crates/survey-core/src"), Path("crates/survey-cli/src")]:
    for rs in src_dir.rglob("*.rs"):
        txt = rs.read_text(encoding="utf-8")
        for tok in bad_tokens:
            if tok in txt:
                purity_hits.append(f"{rs}: contains {tok}")
        if re.search(r"\bunsafe\s*[\{\(]", txt) or re.search(r"\bunsafe\s+fn\b", txt):
            purity_hits.append(f"{rs}: contains unsafe block/fn")
if purity_hits:
    print("ERROR: Purity check failed:\n" + "\n".join(purity_hits), file=sys.stderr)
    sys.exit(1)
print("Zero-leakage and survey-core/survey-cli purity verified.")
PY

echo "[3/6] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[4/6] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running release tests, ruff lint, and R/Python parity suite..."
cargo test --workspace --release
uvx ruff check benchmarks/ tests/
uv run --with pytest,numpy,scipy pytest -q tests/test_parity.py

echo "[6/6] Checking empirical inputs, five engines, parity and committed medians..."
TMP_BENCH_JSON="$(mktemp)"
trap 'rm -f "$TMP_BENCH_JSON"' EXIT
PYTHON_BIN="${SURVEY_PYTHON:-/tmp/sota-venv/bin/python}"
"$PYTHON_BIN" benchmarks/run_benchmarks.py --check --out "$TMP_BENCH_JSON"
echo "All local verification checks passed cleanly."
