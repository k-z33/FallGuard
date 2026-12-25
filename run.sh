#!/bin/bash
# Start monitoring: bash run.sh   (stop with Ctrl+C)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
set -a; source .env; set +a
export OPENCV_AVFOUNDATION_SKIP_AUTH=1   # permission is granted by check_camera.py
python scripts/download_model.py
echo "Dashboard: http://127.0.0.1:8000"
# caffeinate keeps the Mac awake while monitoring
KEEP=""; command -v caffeinate >/dev/null && KEEP="caffeinate -is"
exec $KEEP uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log --timeout-graceful-shutdown 2
