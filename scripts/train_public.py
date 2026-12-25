"""Train the posture model from public datasets only. Run after scripts.download_data.

Sources:
  pat2echo/fall-detection-posture-classification (Hugging Face, CC BY 4.0): stand / sit / lie photos
  UR Fall Detection (CC BY-NC-SA 4.0, non-commercial): extra lying frames
"""
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from app.config import Settings
from app.gestures import pose_features
from scripts.train_posture import train

REPO = "datasets/pat2echo/fall-detection-posture-classification"
RAW, FEATURES = Path("data/public_pose"), Path("data/public_features")
PREFIXES = {"stand": "standing", "sit": "sitting", "lie": "lying", "lying": "lying", "lay": "lying"}
MIN_ACCURACY = 0.8


def label_of(filename: str) -> str | None:
    name = Path(filename).name.lower()
    if Path(name).suffix not in {".jpg", ".jpeg", ".png"}:
        return None
    word = name.split(".")[0].replace("-", "_").split("_")[0].rstrip("0123456789 (")
    return PREFIXES.get(word) or PREFIXES.get(word.removesuffix("ing"))


def curl(url: str, out: Path):
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(out), url], check=True)


def download_photos() -> list[tuple[Path, str]]:
    RAW.mkdir(parents=True, exist_ok=True)
    listing = RAW / "listing.json"
    curl(f"https://huggingface.co/api/{REPO}/tree/main/train/pose", listing)
    photos = []
    for item in json.loads(listing.read_text()):
        label = label_of(item["path"])
        if not label:
            continue
        out = RAW / Path(item["path"]).name
        if not out.exists():
            curl(f"https://huggingface.co/{REPO}/resolve/main/" + item["path"].replace(" ", "%20"), out)
        photos.append((out, label))
    return photos


def variants(image):
    """Mirrored and slightly tilted copies of one photo."""
    h, w = image.shape[:2]
    for picture in (image, cv2.flip(image, 1)):
        for angle in (-8, 0, 8):
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            yield cv2.warpAffine(picture, matrix, (w, h))


def urfd_lying(folder: Path = Path("data/urfd")) -> dict:
    """{sequence: [image paths]} for frames the dataset marks as lying."""
    found = {}
    table = folder / "urfall-cam0-falls.csv"
    if not table.exists():
        return found
    with table.open() as f:
        for row in csv.reader(f):
            name, frame = row[0], int(row[1])
            path = folder / f"{name}-cam0-rgb" / f"{name}-cam0-rgb-{frame:03d}.png"
            if int(float(row[2])) == 1 and frame % 3 == 0 and path.exists():
                found.setdefault(name, []).append(path)
    return found


def extract(estimator, photos, lying):
    """One .npy per source, so copies of a photo never sit in both training and testing."""
    FEATURES.mkdir(parents=True, exist_ok=True)
    for old in FEATURES.glob("*.npy"):
        old.unlink()
    for n, (path, label) in enumerate(photos):
        image = cv2.imread(str(path))
        if image is None:
            continue
        if image.shape[1] > 960:
            image = cv2.resize(image, (960, image.shape[0] * 960 // image.shape[1]))
        rows = [pose_features(p) for p in map(estimator.detect_still, variants(image)) if p]
        if rows:
            np.save(FEATURES / f"{label}__photo{n}.npy", np.array(rows))
        print(f"{label:9} {path.name}: {len(rows)} usable")
    for name, paths in lying.items():
        poses = [estimator.detect_still(cv2.imread(str(p))) for p in paths]
        rows = [pose_features(p) for p in poses if p]
        if rows:
            np.save(FEATURES / f"lying__{name}.npy", np.array(rows))


def main():
    cfg = Settings()
    photos = download_photos()
    counts = {label: sum(1 for _, found in photos if found == label) for label in ("standing", "sitting", "lying")}
    print("Public photos:", counts)
    from app.pose import PoseEstimator
    extract(PoseEstimator(cfg.model_path), photos, urfd_lying())
    model = Path(cfg.pose_model_path)
    accuracy = train(FEATURES, model)
    if accuracy < MIN_ACCURACY:
        model.replace(model.with_suffix(".rejected"))
        print(f"Accuracy is below {MIN_ACCURACY:.0%}, so this model is NOT used. The built-in rules stay active.")


if __name__ == "__main__":
    main()
