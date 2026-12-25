import cv2
import numpy as np

from app.detector import Pose
from scripts import train_public


def test_labels_from_file_names():
    assert train_public.label_of("train/pose/stand.jpg") == "standing"
    assert train_public.label_of("train/pose/sit_side-2.jpg") == "sitting"
    assert train_public.label_of("train/pose/lying3.png") == "lying"
    for other in ("bend.jpg", "fall.jpg", "squat.jpg", "features_output.csv"):
        assert train_public.label_of(other) is None


def test_extract_writes_one_group_per_source(tmp_path, monkeypatch):
    monkeypatch.setattr(train_public, "FEATURES", tmp_path / "f")
    photo = tmp_path / "sit.jpg"
    cv2.imwrite(str(photo), np.zeros((100, 100, 3), np.uint8))

    class Estimator:
        def detect_still(self, image):
            return Pose((50, 20), (50, 60), 100, 100, points={11: (40, 20), 12: (60, 20)})

    train_public.extract(Estimator(), [(photo, "sitting")], {})
    (saved,) = (tmp_path / "f").glob("*.npy")
    assert saved.name == "sitting__photo0.npy" and len(np.load(saved)) == 6
