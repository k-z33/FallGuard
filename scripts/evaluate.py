"""Test the trained model on NEW clips (never put these in mydata/).

Put videos in eval/fall/ and eval/normal/, then: python -m scripts.evaluate eval
"""
import sys
from pathlib import Path

import joblib

from app.config import Settings
from scripts.train import alerts, extract, video_frames


def main(root: str):
    cfg = Settings()
    if not Path(cfg.fall_model_path).exists():
        raise SystemExit("Train first: python -m scripts.train")
    model = joblib.load(cfg.fall_model_path)
    model.n_jobs = 1
    for label in ("fall", "normal"):
        clips = sorted(p for p in Path(root, label).glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov"})
        hits = 0
        for clip in clips:
            hit = alerts(extract(video_frames(clip), cfg.model_path), cfg, model, cfg.decider)
            hits += hit
            print(f"{label:6} {'ALERT' if hit else '-':5} {clip.name}")
        if clips:
            name = "Falls caught" if label == "fall" else "False alarm clips"
            print(f"{name}: {hits}/{len(clips)} = {hits / len(clips):.0%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval")
