import cv2

from app.condition import Condition, HelpGesture, Walking
from app.detector import Pose
from app.draw import posture
from app.pose import Mark, pick_patient, unrotate

STILL = Pose((200, 400), (320, 405), 640, 480)
HAND_UP = Pose((320, 200), (320, 320), 640, 480, points={11: (290, 200), 12: (350, 200), 15: (280, 100)})
HAND_DOWN = Pose((320, 200), (320, 320), 640, 480, points={11: (290, 200), 12: (350, 200), 15: (280, 300)})


def feed(cond, eyes, start, seconds, **kw):
    """Returns the last result and every event raised."""
    events = []
    for i in range(int(seconds * 10)):
        out = cond.update(STILL, eyes, start + i / 10, **kw)
        events += [out["event"]] if out["event"] else []
    return out, events


def test_no_answer_asks_first_then_alerts():
    out, events = feed(Condition(30), "CLOSED", 0, 50)
    assert events == ["ASK", "NO_RESPONSE"] and out["awareness"] == "NO RESPONSE"


def test_opening_eyes_answers_the_question():
    c = Condition(30)
    _, first = feed(c, "CLOSED", 0, 33)
    out, later = feed(c, "OPEN", 33, 30)
    assert first == ["ASK"] and later == [] and out["awareness"] == "AWAKE"


def test_in_bed_is_not_woken_only_flagged():
    _, events = feed(Condition(30), "CLOSED", 0, 60, in_bed=True)
    assert events == ["CHECK_PATIENT"]


def test_after_a_fall_hidden_face_still_gets_checked():
    _, events = feed(Condition(30), "UNKNOWN", 0, 50, fallen=True)
    assert events == ["ASK", "NO_RESPONSE"]


def test_open_eyes_and_blinks_never_alert():
    c = Condition(5)
    _, events = feed(c, "OPEN", 0, 20)
    assert events == [] and c.update(STILL, "CLOSED", 20.1)["eyes"] == "OPEN"


def test_raised_hand_calls_once():
    h = HelpGesture()
    assert sum(h.update(HAND_UP, i / 10) for i in range(100)) == 1
    assert not any(h.update(HAND_DOWN, 10 + i / 10) for i in range(50)) and not h.active


def test_short_wave_is_not_a_call():
    h = HelpGesture()
    assert not any(h.update(HAND_UP, i / 10) for i in range(5))


def test_walking():
    w = Walking()
    moved = [w.update(Pose((100 + i * 8, 150), (100 + i * 8, 270), 640, 480), i / 10) for i in range(30)]
    assert moved[-1] is True and moved[0] is False


def test_visitor_does_not_become_patient():
    patient = Pose((100, 100), (100, 200), 640, 480, points={11: (90, 100), 24: (110, 200)})
    visitor = Pose((500, 100), (500, 300), 640, 480, points={11: (450, 50), 24: (600, 450)})
    assert pick_patient([visitor, patient], (105, 200)) is patient
    assert pick_patient([visitor, patient], None) is visitor


def test_posture_labels():
    knees_far, knees_near = {25: (300, 370), 26: (340, 370)}, {25: (300, 300), 26: (340, 300)}
    assert posture(Pose((320, 150), (320, 270), 640, 480, points=knees_far), 55) == "STANDING"
    assert posture(Pose((320, 150), (320, 270), 640, 480, points=knees_near), 55) == "SITTING"
    assert posture(STILL, 55) == "LYING"
    hidden = Pose((200, 300), (210, 320), 640, 480, points={11: (200, 260), 12: (205, 340)}, reliable=False)
    assert posture(hidden, 55) == "LYING"


def test_unrotate_returns_original_position():
    x, y = 0.2, 0.7
    for rotation, turned in ((cv2.ROTATE_90_CLOCKWISE, (1 - y, x)), (cv2.ROTATE_90_COUNTERCLOCKWISE, (y, 1 - x))):
        back = unrotate([Mark(*turned, 1.0)], rotation)[0]
        assert abs(back.x - x) < 1e-9 and abs(back.y - y) < 1e-9
