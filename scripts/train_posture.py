"""python -m scripts.train_posture   (accuracy is measured on recordings the model did not see)"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from app.config import Settings


def train(folder, out_path) -> float:
    X, y, takes = [], [], []
    for take, path in enumerate(sorted(Path(folder).glob("*.npy"))):
        rows = np.load(path)
        X.extend(rows)
        y.extend([path.name.split("__")[0]] * len(rows))
        takes.extend([take] * len(rows))
    X, y, takes = np.array(X), np.array(y), np.array(takes)
    labels = sorted(set(y))
    per_class = [len(set(takes[y == c])) for c in labels]
    if len(labels) < 2 or min(per_class) < 2:
        raise SystemExit("Need at least 2 recordings of each class: python -m scripts.collect")
    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, class_weight="balanced",
                                   random_state=42)
    predicted = np.empty_like(y)
    for train_idx, test_idx in StratifiedGroupKFold(min(min(per_class), 5)).split(X, y, takes):
        predicted[test_idx] = model.fit(X[train_idx], y[train_idx]).predict(X[test_idx])
    accuracy = float((predicted == y).mean())
    report = (classification_report(y, predicted, zero_division=0)
              + f"\nConfusion matrix {labels}:\n{confusion_matrix(y, predicted, labels=labels)}\n")
    print(report)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.fit(X, y), out_path)
    Path(out_path).with_suffix(".report.txt").write_text(report)
    print(f"Accuracy on unseen recordings: {accuracy:.0%}. Saved {out_path}")
    return accuracy


if __name__ == "__main__":
    train("mydata/poses", Settings().pose_model_path)
