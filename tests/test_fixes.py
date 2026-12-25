import time

import numpy as np

from app.condition import HelpGesture
from app.detector import Pose
from app.gestures import CLASSES, load_pose_model, pose_features
from app.latest import LatestFrame
from app.pose import real_others
from scripts.train_posture import train


def body(x, wrist_y=330):
    points = {0: (x, 160), 11: (x - 30, 200), 12: (x + 30, 200), 13: (x - 40, 260), 14: (x + 40, 260),
              15: (x - 45, wrist_y), 16: (x + 45, 330), 23: (x - 20, 320), 24: (x + 20, 320)}
    return Pose((x, 200), (x, 320), 640, 480, points=points)


def test_hand_just_above_head_is_seen_quickly():
    h = HelpGesture()
    times = [i / 10 for i in range(20) if h.update(body(300, wrist_y=150), i / 10)]
    assert times and times[0] <= 1.0


def test_hand_at_chest_is_not_a_call():
    h = HelpGesture()
    assert not any(h.update(body(300, wrist_y=230), i / 10) for i in range(30))


def test_double_detection_of_one_body_is_removed():
    patient, double, visitor = body(200), body(215), body(500)
    assert real_others(patient, [patient, double, visitor]) == [visitor]


def test_slow_processing_gets_newest_frame():
    class Camera:
        n = 0

        def read(self):
            time.sleep(0.01)
            self.n += 1
            return True, self.n

        def release(self):
            pass

    reader = LatestFrame(Camera())
    time.sleep(0.3)
    ok, frame = reader.read()
    reader.release()
    assert ok and frame > 10


def test_posture_model_trains_and_loads(tmp_path):
    rng = np.random.default_rng(1)
    base = pose_features(body(300))
    for i, label in enumerate(CLASSES):
        for take in range(3):
            np.save(tmp_path / f"{label}__{take}.npy", base + i + rng.normal(0, 0.05, (40, len(base))))
    out = str(tmp_path / "m.joblib")
    assert train(tmp_path, out) > 0.95
    assert load_pose_model(out)(body(300)) in (*CLASSES, None)


def test_resting_hand_while_lying_is_not_a_call():
    lying = Pose((200, 410), (320, 420), 640, 480,
                 points={0: (152, 398), 11: (195, 390), 12: (197, 430), 15: (295, 372)})
    h = HelpGesture()
    assert not any(h.update(lying, i / 10) for i in range(40))
