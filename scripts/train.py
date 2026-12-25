"""Train the fall classifier: python -m scripts.train

Uses data/urfd (downloaded) and mydata/fall, mydata/normal (recorded by you).
Scores are measured only on sequences the model did not see during training.
"""
import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from app.config import Settings
from app.detector import FallDetector
from app.features import WINDOW, LiveClassifier, window_features


def extract(frames, model_path):
    """frames: iterable of (time, image). Returns [(time, Pose|None)]."""
    from app.pose import PoseEstimator
    est = PoseEstimator(model_path)
    samples = [(t, est(img, t)) for t, img in frames]
    est.close()
    return samples


def video_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 25, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield n / fps, img
        n += 1
    cap.release()


def image_frames(folder):
    import cv2
    for n, path in enumerate(sorted(folder.glob("*.png"))):
        yield n / 30, cv2.imread(str(path))


def first_lying(samples, angle):
    """Time of the first lying pose, used to label your own fall clips."""
    for t, p in samples:
        if p and np.degrees(np.arctan2(abs(p.shoulder[0] - p.hip[0]), p.hip[1] - p.shoulder[1])) >= angle:
            return t
    return None


def load_sequences(cfg):
    """[(name, is_fall, onset_time_or_None, samples)]"""
    seqs = []
    urfd = Path("data/urfd")
    onset = {}
    csv_path = urfd / "urfall-cam0-falls.csv"
    if csv_path.exists():
        with csv_path.open() as f:
            for row in csv.reader(f):
                name, frame, label = row[0], int(row[1]), int(float(row[2]))
                if label == 1 and name not in onset:
                    onset[name] = (frame - 1) / 30
    for folder in sorted(urfd.glob("*-cam0-rgb")):
        name = folder.name.replace("-cam0-rgb", "")
        is_fall = name.startswith("fall")
        if is_fall and name not in onset:
            continue
        print("pose:", name, flush=True)
        seqs.append((name, is_fall, onset.get(name), extract(image_frames(folder), cfg.model_path)))
    for label in ("fall", "normal"):
        for clip in sorted(Path("mydata", label).glob("*.mp4")):
            print("pose:", clip, flush=True)
            samples = extract(video_frames(clip), cfg.model_path)
            start = first_lying(samples, cfg.lying_angle) if label == "fall" else None
            if label == "fall" and start is None:
                print("  skipped: no lying posture found, record it again")
                continue
            seqs.append((f"my-{clip.stem}", label == "fall", start, samples))
    return seqs


def windows(is_fall, onset, samples):
    X, y, next_t = [], [], samples[0][0] + WINDOW
    for i, (t, _) in enumerate(samples):
        if t < next_t:
            continue
        next_t = t + 0.2
        x = window_features([s for s in samples[: i + 1] if t - s[0] <= WINDOW])
        if x is None:
            continue
        if not is_fall or t < onset - 0.8:
            X.append(x), y.append(0)
        elif onset <= t <= onset + 1.0:
            X.append(x), y.append(1)
    return X, y


def alerts(samples, cfg, model, decider):
    det = FallDetector(cfg.drop_speed, cfg.lying_angle, cfg.confirm_seconds, cfg.bed_zone,
                       LiveClassifier(model), decider)
    # Short clips end right after the fall, so hold the last pose long enough to confirm.
    end, last = samples[-1]
    tail = [(end + i / 10, last) for i in range(1, int((cfg.confirm_seconds + 1) * 10))]
    return any([det.update(p, t).new_alert for t, p in samples + tail])


def train(seqs, cfg, out_path):
    data = [windows(f, o, s) for _, f, o, s in seqs]
    kinds = np.array([f for _, f, _, _ in seqs])
    if min(kinds.sum(), (~kinds).sum()) < 5:
        raise SystemExit("Need at least 5 fall and 5 normal sequences. Run: python -m scripts.download_data")

    def fit(indices):
        X = [x for i in indices for x in data[i][0]]
        y = [v for i in indices for v in data[i][1]]
        model = RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                       class_weight="balanced", random_state=42, n_jobs=-1)
        return model.fit(X, y)

    score = {m: [0, 0] for m in ("rules", "ml", "either")}  # [falls caught, false alarms]
    for train_idx, test_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(kinds, kinds):
        model = fit(train_idx)
        model.n_jobs = 1
        for i in test_idx:
            for mode in score:
                if alerts(seqs[i][3], cfg, model, mode):
                    score[mode][0 if kinds[i] else 1] += 1
    falls, normals = int(kinds.sum()), int((~kinds).sum())
    lines = [f"Sequences: {falls} fall, {normals} normal (5-fold, unseen sequences only)"]
    for mode, (caught, false) in score.items():
        lines.append(f"DECIDER={mode:6}  falls caught {caught}/{falls} ({caught / falls:.0%})   "
                     f"false alarms {false}/{normals} ({false / normals:.0%})")
    report = "\n".join(lines)
    print(report)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fit(range(len(seqs))), out_path)
    Path(out_path).with_suffix(".report.txt").write_text(report + "\n")
    print("Saved", out_path)
    return score


def main():
    cfg = Settings()
    train(load_sequences(cfg), cfg, cfg.fall_model_path)


if __name__ == "__main__":
    main()
