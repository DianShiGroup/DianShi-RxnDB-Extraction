#!/usr/bin/env bash
set -euo pipefail
PIPELINE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PIPELINE_ROOT"
exec "${PYTHON_BIN:-python}" -m src.core.molecule_extraction_pipeline "$@"
