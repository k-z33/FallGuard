"""Download Google's pose and face models once (skips files you already have)."""
import subprocess
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "pose_landmarker_lite.task": "pose_landmarker/pose_landmarker_lite/float16/latest/",
    "pose_landmarker_full.task": "pose_landmarker/pose_landmarker_full/float16/latest/",
    "face_landmarker.task": "face_landmarker/face_landmarker/float16/latest/",
}
folder = Path(__file__).resolve().parent.parent / "models"
folder.mkdir(exist_ok=True)
for name, path in MODELS.items():
    out = folder / name
    if out.exists():
        continue
    part = out.with_suffix(".part")
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(part), BASE + path + name], check=True)
    part.rename(out)
    print(f"Saved {out}")
