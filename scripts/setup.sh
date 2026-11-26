#!/usr/bin/env bash
# Prepare an isolated CPU environment without changing system Python.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: bash scripts/setup.sh [--skip-opsin]"
  echo "Creates .venv, installs the pipeline, prepares OPSIN and creates .env if absent."
  echo "Set PYTHON_BIN to select Python 3.10–3.12 (3.11 recommended)."
  exit 0
fi
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--skip-opsin" ) ]]; then
  echo "Unknown option. Run bash scripts/setup.sh --help" >&2
  exit 2
fi

PYTHON_COMMAND="${PYTHON_BIN:-python3}"
"$PYTHON_COMMAND" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,13) else "Use Python 3.10–3.12; Python 3.11 is recommended.")'
if [[ ! -x "$REPO_ROOT/.venv/bin/python" ]]; then
  "$PYTHON_COMMAND" -m venv "$REPO_ROOT/.venv"
fi
VENV_PYTHON="$REPO_ROOT/.venv/bin/python"
"$VENV_PYTHON" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,13) else "The existing .venv needs Python 3.10–3.12. Create a new environment with Python 3.11.")'
"$VENV_PYTHON" -m pip install --upgrade pip
# Select CPU wheels on Linux x86_64 instead of downloading CUDA libraries.
if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]]; then
  "$VENV_PYTHON" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
fi
"$VENV_PYTHON" -m pip install -e "$REPO_ROOT" -c "$REPO_ROOT/requirements-tested.txt"
if [[ ! -e "$REPO_ROOT/.env" ]]; then
  cp -- "$REPO_ROOT/.env.example" "$REPO_ROOT/.env"
fi
if [[ "${1:-}" != "--skip-opsin" ]]; then
  if command -v java >/dev/null 2>&1; then
    "$VENV_PYTHON" "$REPO_ROOT/scripts/download_opsin.py"
  else
    echo "Java is needed for full extraction. Install Java, then run:"
    echo "  \"$VENV_PYTHON\" \"$REPO_ROOT/scripts/download_opsin.py\""
  fi
fi
echo ""
echo "Python environment prepared. Next steps:"
echo "  1. source \"$REPO_ROOT/.venv/bin/activate\""
echo "  2. Edit \"$REPO_ROOT/.env\" with your model-service URL, API key and model name."
echo "  3. Run dianshi-check"
