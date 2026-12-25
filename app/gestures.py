"""Posture/gesture model trained on your own recordings (standing, sitting, lying, hand_raised)."""
import math
from pathlib import Path

import numpy as np

CLASSES = ("standing", "sitting", "lying", "hand_raised")
JOINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


def pose_features(pose) -> np.ndarray:
    """Joint positions relative to the shoulders, so distance from the camera does not matter."""
    shoulders = [pose.points[i] for i in (11, 12) if i in pose.points]
    width = math.dist(*shoulders) if len(shoulders) == 2 else 0
    size = max(math.dist(pose.shoulder, pose.hip), width, 1.0)
    out = []
    for i in JOINTS:
        if i in pose.points:
            x, y = pose.points[i]
            out += [(x - pose.shoulder[0]) / size, (y - pose.shoulder[1]) / size, 1.0]
        else:
            out += [0.0, 0.0, 0.0]
    dx, dy = pose.hip[0] - pose.shoulder[0], pose.hip[1] - pose.shoulder[1]
    out += [math.atan2(abs(dx), dy) / math.pi, min(pose.aspect, 5.0)]
    return np.array(out)


class PoseModel:
    def __init__(self, model):
        self.model = model

    def __call__(self, pose) -> str | None:
        """Class name, or None when the model is unsure (the rules then decide)."""
        proba = self.model.predict_proba([pose_features(pose)])[0]
        best = int(np.argmax(proba))
        return self.model.classes_[best] if proba[best] >= 0.6 else None


def load_pose_model(path: str):
    """Only load model files you created yourself."""
    if not Path(path).exists():
        return None
    import joblib
    model = joblib.load(path)
    model.n_jobs = 1
    return PoseModel(model)
