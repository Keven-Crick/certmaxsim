#!/usr/bin/env bash
# ONE-COMMAND offline build, isolated install, and NC1-NC4 + exactness verification for certmaxsim.
# Zero network calls at build or runtime.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
VENV_DIR="${CERTMAXSIM_VENV:-$ROOT/.venv}"
WHEELHOUSE="${CERTMAXSIM_WHEELHOUSE:-}"

export PIP_NO_INDEX=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "[1/4] Checking toolchain (zero network)..."
command -v "$PYTHON" >/dev/null
CXX_BIN="${CXX:-$(command -v g++ || command -v clang++)}"
test -n "$CXX_BIN"
echo "  python: $($PYTHON --version)"
echo "  cxx:    $($CXX_BIN --version | head -n 1)"

echo "[2/4] Compiling libcertmaxsim shared library (-O3 -std=c++17 -ffp-contract=off -fno-fast-math)..."
"$PYTHON" -B - "$ROOT" <<'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import setup as cm_setup
import platform
ext = ".dylib" if platform.system() == "Darwin" else ".so"
out_so = Path(sys.argv[1]) / "python" / "certmaxsim" / f"libcertmaxsim{ext}"
cm_setup.compile_shared_lib(out_so)
print(f"  built:  {out_so} ({out_so.stat().st_size} bytes)")
PYEOF

if [[ -n "$WHEELHOUSE" && -d "$WHEELHOUSE" ]]; then
  echo "[3/4] Offline pip install from wheelhouse=$WHEELHOUSE into $VENV_DIR..."
  "$PYTHON" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --no-index --find-links "$WHEELHOUSE" --no-build-isolation "$ROOT"
  RUN_PY="$VENV_DIR/bin/python3"
else
  echo "[3/4] Using in-place offline PYTHONPATH=$ROOT/python (pass CERTMAXSIM_WHEELHOUSE=/path for venv wheel install)..."
  RUN_PY="$PYTHON"
  export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
fi

echo "[4/4] Running unittest suite + NC1-NC4 synthetic exactness verifier..."
"$RUN_PY" -B -m unittest discover -s "$ROOT/tests" -v
"$RUN_PY" -B -m certmaxsim.verify --n-queries 16 --k 10
echo "PASS: certmaxsim built & verified cleanly (0 exactness diffs, NC1-NC4 PASS)."
