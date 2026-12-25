"""MediaPipe Pose Landmarker wrapper (Apache-2.0). Finds up to 4 people and follows one patient."""
from collections import namedtuple

import math

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .detector import Pose

Mark = namedtuple("Mark", "x y visibility")
ROTATIONS = (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE)


def unrotate(marks, rotation):
    """Map normalised landmarks found on a rotated image back to the original image."""
    if rotation == cv2.ROTATE_90_CLOCKWISE:
        return [Mark(m.y, 1 - m.x, m.visibility) for m in marks]
    return [Mark(1 - m.y, m.x, m.visibility) for m in marks]


def to_pose(p, w: int, h: int) -> Pose | None:
    """Needs visible shoulders. Hips may be hidden (bed, blanket, desk)."""
    if (p[11].visibility + p[12].visibility) / 2 < 0.35:
        return None

    def mid(a, b):
        return ((p[a].x + p[b].x) / 2 * w, (p[a].y + p[b].y) / 2 * h)

    points = {i: (q.x * w, q.y * h) for i, q in enumerate(p) if q.visibility >= 0.3}
    xs, ys = zip(*points.values())
    aspect = (max(xs) - min(xs)) / max(max(ys) - min(ys), 1.0)
    reliable = (p[23].visibility + p[24].visibility) / 2 >= 0.3
    return Pose(shoulder=mid(11, 12), hip=mid(23, 24), frame_w=w, frame_h=h, aspect=aspect,
                points=points, reliable=reliable)


def overlap(a, b) -> float:
    """Shared area divided by the smaller box."""
    def box(p):
        xs, ys = zip(*p.points.values())
        return min(xs), min(ys), max(xs), max(ys)

    a, b = box(a), box(b)
    shared = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return shared / max(smaller, 1.0)


def real_others(patient, people):
    """Drop doubles of the same body and half-guessed shapes."""
    kept = []
    for p in people:
        if p is patient or not p.reliable or len(p.points) < 8:
            continue
        if all(overlap(p, q) < 0.4 and math.dist(p.hip, q.hip) > 0.15 * p.frame_w for q in [patient, *kept]):
            kept.append(p)
    return kept


def pick_patient(poses, last_hip):
    """Keep following the same person; a visitor must not become the patient."""
    if last_hip:
        nearest = min(poses, key=lambda p: math.dist(p.hip, last_hip))
        if math.dist(nearest.hip, last_hip) < 0.25 * nearest.frame_w:
            return nearest

    def size(p):
        xs, ys = zip(*p.points.values())
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    return max(poses, key=size)


class PoseEstimator:
    def __init__(self, model_path: str):
        def create(mode, confidence):
            return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=mode, num_poses=4,
                min_pose_detection_confidence=confidence, min_pose_presence_confidence=confidence,
                min_tracking_confidence=0.5))

        self._video = create(vision.RunningMode.VIDEO, 0.5)
        self._still = create(vision.RunningMode.IMAGE, 0.4)  # second try for lying people
        self._last_ms, self._misses, self._rotation = -1, 0, None
        self._last_hip = None
        self.others = []  # people in view who are not the patient

    @staticmethod
    def _image(frame_bgr):
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    def _rotated(self, frame, rotation, w, h):
        found = self._still.detect(self._image(cv2.rotate(frame, rotation))).pose_landmarks
        return to_pose(unrotate(found[0], rotation), w, h) if found else None

    def detect_still(self, frame_bgr) -> Pose | None:
        """One unrelated photo (no tracking), also tried sideways."""
        h, w = frame_bgr.shape[:2]
        found = self._still.detect(self._image(frame_bgr)).pose_landmarks
        pose = to_pose(found[0], w, h) if found else None
        for rotation in ROTATIONS:
            pose = pose or self._rotated(frame_bgr, rotation, w, h)
        return pose

    def __call__(self, frame_bgr, seconds: float) -> Pose | None:
        h, w = frame_bgr.shape[:2]
        ms = max(int(seconds * 1000), self._last_ms + 1)  # must strictly increase
        self._last_ms = ms
        found = self._video.detect_for_video(self._image(frame_bgr), ms).pose_landmarks
        people = [p for p in (to_pose(marks, w, h) for marks in found) if p]
        self.others = []
        if people:
            self._misses, self._rotation = 0, None
            patient = pick_patient(people, self._last_hip)
            self._last_hip = patient.hip
            self.others = real_others(patient, people)
            return patient
        # A person lying sideways is often only found after turning the picture.
        if self._rotation is not None:
            pose = self._rotated(frame_bgr, self._rotation, w, h)
            if pose:
                return pose
        self._misses += 1
        if self._misses % 4 == 1:  # limit CPU use when the room is empty
            for rotation in ROTATIONS:
                pose = self._rotated(frame_bgr, rotation, w, h)
                if pose:
                    self._rotation = rotation
                    return pose
        return None

    def close(self):
        self._video.close()
        self._still.close()
