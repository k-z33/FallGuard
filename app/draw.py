"""Draws the patient box, skeleton and posture label."""
import math

import cv2

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
         (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]
# OpenCV colours are Blue, Green, Red
COLORS = {"LYING": (60, 160, 20), "SITTING": (220, 100, 20), "STANDING": (0, 130, 255),
          "FALL": (30, 30, 220), "CHECKING": (0, 190, 220)}


def posture(pose, lying_angle: float) -> str:
    """LYING, SITTING or STANDING. For the screen; fall alerts are decided by the detector."""
    if not pose.reliable:  # hips hidden: judge by the shoulder line
        a, b = pose.points.get(11), pose.points.get(12)
        tilted = a and b and abs(b[1] - a[1]) > abs(b[0] - a[0]) * 1.2
        return "LYING" if tilted else "SITTING"
    dx, dy = pose.shoulder[0] - pose.hip[0], pose.hip[1] - pose.shoulder[1]
    if math.degrees(math.atan2(abs(dx), dy)) >= lying_angle:
        return "LYING"
    knees = [pose.points[i][1] for i in (25, 26) if i in pose.points]
    if not knees:
        return "SITTING"
    thigh_drop = sum(knees) / len(knees) - pose.hip[1]
    return "SITTING" if thigh_drop < 0.65 * math.hypot(dx, dy) else "STANDING"


def annotate_other(view, pose, label: str, number: int):
    xs, ys = zip(*pose.points.values())
    x1, y1 = max(int(min(xs)) - 10, 0), max(int(min(ys)) - 10, 22)
    cv2.rectangle(view, (x1, y1), (int(max(xs)) + 10, int(max(ys)) + 10), (130, 130, 130), 2)
    cv2.putText(view, f"PERSON {number}: {label}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 2)


def annotate(view, pose, state: str, label: str, eyes: str):
    if not pose or not pose.points:
        cv2.putText(view, "NO PERSON IN VIEW", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (110, 110, 110), 2)
        return view
    shown = {"FALL": "FALL", "SUSPECTED": "CHECKING"}.get(state, label)
    shown = "HELP!" if label == "HELP" and shown != "FALL" else shown
    color = COLORS.get({"WALKING": "STANDING", "HELP!": "FALL"}.get(shown, shown), COLORS["SITTING"])
    pts = {i: (int(x), int(y)) for i, (x, y) in pose.points.items()}
    for a, b in BONES:
        if a in pts and b in pts:
            cv2.line(view, pts[a], pts[b], color, 3, cv2.LINE_AA)
    for i in {i for bone in BONES for i in bone} & pts.keys():
        cv2.circle(view, pts[i], 4, color, -1)
    h, w = view.shape[:2]
    xs, ys = [p[0] for p in pts.values()], [p[1] for p in pts.values()]
    x1, y1 = max(min(xs) - 20, 0), max(min(ys) - 30, 32)
    cv2.rectangle(view, (x1, y1), (min(max(xs) + 20, w - 1), min(max(ys) + 15, h - 1)), color, 3)
    text = shown if eyes == "UNKNOWN" else f"{shown} | EYES {eyes}"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x = min(x1, max(w - tw - 12, 0))
    cv2.rectangle(view, (x, y1 - 32), (x + tw + 12, y1), color, -1)
    cv2.putText(view, text, (x + 6, y1 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return view
