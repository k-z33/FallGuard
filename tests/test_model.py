from app.config import Settings
from app.detector import Pose
from app.features import LiveClassifier, load_classifier
from scripts.train import train, windows


def sequence(fall_seconds, jitter=0.0, fps=30, total=6.0):
    """Standing at first, then moves to lying over fall_seconds (None = stays standing)."""
    out = []
    for n in range(int(total * fps)):
        t = n / fps
        k = 0.0 if fall_seconds is None else min(max((t - 3) / fall_seconds, 0), 1)
        shoulder = (320 - 120 * k + jitter, 150 + 280 * k)
        out.append((t, Pose(shoulder, (320 + jitter, 270 + 170 * k), 640, 480, aspect=0.4 + 1.8 * k)))
    return out


def test_train_save_load_and_predict(tmp_path):
    seqs = [(f"f{i}", True, 3.4, sequence(0.4, i)) for i in range(8)]
    seqs += [(f"n{i}", False, None, sequence(None if i % 2 else 2.8, i)) for i in range(8)]
    path = str(tmp_path / "m.joblib")
    score = train(seqs, Settings(), path)
    assert score["ml"][0] >= 7
    clf = load_classifier(path)
    assert isinstance(clf, LiveClassifier)
    assert any([clf.update(p, t) for t, p in sequence(0.4)])


def test_missing_model_is_optional(tmp_path):
    assert load_classifier(str(tmp_path / "none.joblib")) is None


def test_window_labels():
    _, y = windows(True, 3.4, sequence(0.4))
    assert 0 in y and 1 in y
    assert set(windows(False, None, sequence(None))[1]) == {0}
