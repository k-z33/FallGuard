"""Eyes open / closed using MediaPipe Face Landmarker. No face recognition, nothing is stored."""
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


def head_crop(frame, pose):
    """Cut out the head (bigger picture = works from further away)."""
    head = [pose.points[i] for i in range(11) if i in pose.points]
    if len(head) < 3:
        return None
    xs, ys = zip(*head)
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    sx, sy = pose.points.get(11, (cx, cy)), pose.points.get(12, (cx, cy))
    size = max(max(xs) - min(xs), max(ys) - min(ys), 0.5 * abs(complex(sx[0] - sy[0], sx[1] - sy[1])))
    scale = frame.shape[1] / pose.frame_w  # pose was measured on a smaller frame
    half, cx, cy = size * 1.1 * scale, cx * scale, cy * scale
    if half * 2 < 48:  # too few pixels to judge eyes
        return None
    crop = frame[max(int(cy - half), 0):int(cy + half), max(int(cx - half), 0):int(cx + half)]
    return cv2.resize(crop, (320, 320)) if crop.size else None


class EyeReader:
    def __init__(self, model_path: str):
        self._lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            output_face_blendshapes=True, num_faces=1))

    def __call__(self, frame, pose) -> str:
        """OPEN, CLOSED or UNKNOWN."""
        crop = head_crop(frame, pose) if pose else None
        if crop is None:
            return "UNKNOWN"
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        shapes = self._lm.detect(image).face_blendshapes
        if not shapes:
            return "UNKNOWN"
        blink = [s.score for s in shapes[0] if s.category_name in ("eyeBlinkLeft", "eyeBlinkRight")]
        return "CLOSED" if sum(blink) / len(blink) > 0.5 else "OPEN"
