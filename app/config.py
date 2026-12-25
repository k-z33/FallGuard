"""All settings come from environment variables (see .env.example)."""
import os
from dataclasses import dataclass, field


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _zone() -> tuple | None:
    raw = os.getenv("BED_ZONE", "").strip()
    if not raw:
        return None
    x1, y1, x2, y2 = (float(v) for v in raw.split(","))
    return (x1, y1, x2, y2)


@dataclass
class Settings:
    camera_source: str = field(default_factory=lambda: os.getenv("CAMERA_SOURCE", "0"))
    camera_id: str = field(default_factory=lambda: os.getenv("CAMERA_ID", "room-1"))
    model_path: str = field(default_factory=lambda: os.getenv("MODEL_PATH", "models/pose_landmarker_lite.task"))
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", "data/fallguard.db"))
    user: str = field(default_factory=lambda: os.getenv("DASH_USER", "nurse"))
    password: str = field(default_factory=lambda: os.getenv("DASH_PASSWORD", ""))
    webhook_url: str = field(default_factory=lambda: os.getenv("ALERT_WEBHOOK_URL", ""))
    privacy_mode: bool = field(default_factory=lambda: os.getenv("PRIVACY_MODE", "true").lower() != "false")
    drop_speed: float = field(default_factory=lambda: _f("DROP_SPEED", 1.2))
    lying_angle: float = field(default_factory=lambda: _f("LYING_ANGLE", 55))
    confirm_seconds: float = field(default_factory=lambda: _f("CONFIRM_SECONDS", 1.2))
    bed_zone: tuple | None = field(default_factory=_zone)
    fall_model_path: str = field(default_factory=lambda: os.getenv("FALL_MODEL_PATH", "models/fall_model.joblib"))
    decider: str = field(default_factory=lambda: os.getenv("DECIDER", "either"))
    face_model_path: str = field(default_factory=lambda: os.getenv("FACE_MODEL_PATH", "models/face_landmarker.task"))
    check_seconds: float = field(default_factory=lambda: _f("CHECK_SECONDS", 30))
    pose_model_path: str = field(default_factory=lambda: os.getenv("POSE_MODEL_PATH", "models/posture_model.joblib"))
    sound_alarm: bool = field(default_factory=lambda: os.getenv("SOUND_ALARM", "true").lower() != "false")
