#!/bin/bash
# One-time Mac setup: bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=$(command -v python3.12 || true)
if [ -z "$PY" ]; then
  echo "Python 3.12 nahi mila. https://www.python.org/downloads/macos/ se 3.12 install karein (ya: brew install python@3.12)."
  exit 1
fi
"$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
python scripts/download_model.py
if [ ! -f .env ]; then
  cp .env.example .env
  PASS=$(python -c "import secrets;print(secrets.token_urlsafe(16))")
  sed -i.bak "s/^DASH_PASSWORD=.*/DASH_PASSWORD=$PASS/" .env && rm .env.bak
  chmod 600 .env
fi
python -m pytest -q
echo
echo "Setup complete. Dashboard login:"
grep -E "^DASH_(USER|PASSWORD)=" .env
