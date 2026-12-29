#!/bin/sh
# Build a private, local installation. No tokens, cloud service or Docker.
set -eu
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' "Install uv before running setup." >&2
  exit 1
fi
if ! [ -x .venv/bin/python ]; then
  uv venv --python 3.12 .venv
fi
if [ "$(uname)" = Linux ]; then
  uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
fi
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python prepare.py "$@"
./build.sh
.venv/bin/python -m pytest -q tests
