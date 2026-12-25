"""Download the UR Fall Detection dataset (side camera, RGB).

License: CC BY-NC-SA 4.0, non-commercial academic use only.
Kwolek & Kepski, Computer Methods and Programs in Biomedicine 117(3), 2014.
"""
import subprocess
import zipfile
from pathlib import Path

BASE = "https://fenix.ur.edu.pl/~mkepski/ds/data/"
OUT = Path("data/urfd")


def fetch(name: str) -> Path:
    target = OUT / name
    if not target.exists():
        part = target.with_suffix(".part")
        subprocess.run(["curl", "-fL", "--retry", "10", "--speed-limit", "10000", "--speed-time", "30", "-o", str(part), BASE + name], check=True)
        part.rename(target)
    return target


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fetch("urfall-cam0-falls.csv")
    for kind, count in (("fall", 30), ("adl", 40)):
        for i in range(1, count + 1):
            seq = f"{kind}-{i:02d}"
            if (OUT / f"{seq}.done").exists():
                continue
            with zipfile.ZipFile(fetch(f"{seq}-cam0-rgb.zip")) as z:
                # Some archives have a top folder, some do not. Keep only file names.
                dest = OUT / f"{seq}-cam0-rgb"
                dest.mkdir(exist_ok=True)
                for item in z.namelist():
                    if item.endswith(".png"):
                        (dest / Path(item).name).write_bytes(z.read(item))
            (OUT / f"{seq}-cam0-rgb.zip").unlink()
            (OUT / f"{seq}.done").touch()
            print("ready", seq)
    print("Done. Now run: python -m scripts.train")


if __name__ == "__main__":
    main()
