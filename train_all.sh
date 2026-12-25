#!/bin/bash
# Downloads public data and trains both models: bash train_all.sh   (stop the server first)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
set -a; source .env; set +a
python scripts/download_model.py
python -m scripts.download_data
python -m scripts.train          # fall model (UR Fall)
python -m scripts.train_public   # posture model (public photos + UR Fall)
echo "Training complete. Now run: bash run.sh"
