"""Turns a short window of poses into numbers. Training and live detection share this code."""
import math
from collections import deque
from pathlib import Path

import numpy as np

WINDOW = 2.0   # seconds
STEPS = 20     # samples per window, so camera frame rate does not matter
THRESHOLD = 0.5


def window_features(samples) -> np.ndarray | None:
    """samples: [(time, Pose or None), ...] covering about WINDOW seconds."""
    if len(samples) < 8 or samples[-1][0] - samples[0][0] < WINDOW * 0.8:
        return None
    seen = [(t, p) for t, p in samples if p is not None]
    if len(seen) < 0.6 * len(samples):
        return None
    t = np.array([s[0] for s in seen])
    dx = np.array([p.shoulder[0] - p.hip[0] for _, p in seen])
    dy = np.array([p.hip[1] - p.shoulder[1] for _, p in seen])
    hip = np.array([p.hip[1] for _, p in seen])
    aspect = np.array([p.aspect for _, p in seen])
    torso = max(float(np.percentile(np.hypot(dx, dy), 90)), 1.0)
    grid = np.linspace(samples[-1][0] - WINDOW, samples[-1][0], STEPS)
    angle = np.interp(grid, t, np.degrees(np.arctan2(np.abs(dx), dy)) / 180)
    height = np.interp(grid, t, hip)
    height = (height - height[0]) / torso
    shape = np.interp(grid, t, aspect)
    speed = np.diff(height) / (WINDOW / (STEPS - 1))
    summary = [angle.max(), angle[-1] - angle[0], height.max(), speed.max(), speed.min(), shape[-1] - shape[0]]
    return np.concatenate([angle, height, shape, speed, summary])


class LiveClassifier:
    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self._buf, self._next = deque(), -math.inf
        self.probability = 0.0

    def update(self, pose, now: float) -> bool:
        """True when the latest window looks like a fall."""
        self._buf.append((now, pose))
        while now - self._buf[0][0] > WINDOW:
            self._buf.popleft()
        if now >= self._next:  # predict 4 times a second to save CPU
            self._next = now + 0.25
            x = window_features(list(self._buf))
            self.probability = 0.0 if x is None else float(self.model.predict_proba([x])[0][1])
        return self.probability >= THRESHOLD


def load_classifier(path: str):
    """Returns None if no model was trained yet. Only load model files you created yourself."""
    if not Path(path).exists():
        return None
    import joblib
    model = joblib.load(path)
    model.n_jobs = 1
    return LiveClassifier(model)
