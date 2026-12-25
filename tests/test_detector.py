from app.detector import FallDetector, Pose

STAND = Pose((320, 150), (320, 270), 640, 480)
LYING = Pose((200, 430), (320, 440), 640, 480)


def run(det, segments, fps=20):
    """segments: list of (seconds, start_pose, end_pose); None means person not visible."""
    t, results = 0.0, []
    for seconds, a, b in segments:
        n = max(1, int(seconds * fps))
        for i in range(n):
            k = (i + 1) / n
            pose = None
            if a is not None:
                lerp = lambda p, q: tuple(x + (y - x) * k for x, y in zip(p, q))
                pose = Pose(lerp(a.shoulder, b.shoulder), lerp(a.hip, b.hip), 640, 480)
            results.append(det.update(pose, t))
            t += 1 / fps
    return results


def alerts(results):
    return sum(r.new_alert for r in results)


def test_fast_fall_alerts_once():
    r = run(FallDetector(), [(1, STAND, STAND), (0.4, STAND, LYING), (6, LYING, LYING)])
    assert alerts(r) == 1 and r[-1].state == "FALL"


def test_slowly_lying_down_does_not_alert():
    r = run(FallDetector(), [(1, STAND, STAND), (4, STAND, LYING), (6, LYING, LYING)])
    assert alerts(r) == 0


def test_quick_recovery_does_not_alert():
    r = run(FallDetector(), [(1, STAND, STAND), (0.4, STAND, LYING), (1, LYING, LYING), (3, STAND, STAND)])
    assert alerts(r) == 0


def test_person_lost_after_fall_still_alerts():
    r = run(FallDetector(), [(1, STAND, STAND), (0.4, STAND, LYING), (5, None, None)])
    assert alerts(r) == 1


def test_bed_zone_is_ignored():
    det = FallDetector(bed_zone=(0.0, 0.7, 1.0, 1.0))
    r = run(det, [(1, STAND, STAND), (0.4, STAND, LYING), (6, LYING, LYING)])
    assert alerts(r) == 0


def test_second_fall_alerts_again():
    fall = [(1, STAND, STAND), (0.4, STAND, LYING), (5, LYING, LYING)]
    assert alerts(run(FallDetector(), fall + fall)) == 2
