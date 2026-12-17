"""Shenzhen + (optional) Montgomery CXR sets, U.S. National Library of Medicine."""
import argparse
import re
import time
import urllib.request
from pathlib import Path

from app.config import DATA_DIR, EXTERNAL_DIR

BASE = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
SHENZHEN = BASE + "Shenzhen-Hospital-CXR-Set/CXR_png/"
MONTGOMERY = BASE + "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/"


def get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch(base: str, name: str, folder: Path) -> bool:
    dest = folder / name
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(1, 4):
        try:
            part = folder / (name + ".part")
            part.write_bytes(get(base + name))
            part.replace(dest)
            return True
        except Exception as exc:
            print(f"  error {name} (try {attempt}/3): {exc}")
            time.sleep(3)
    return False


def download(base: str, names: list, folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    failed = []
    for i, name in enumerate(names, 1):
        print(f"[{i}/{len(names)}] {name}")
        if not fetch(base, name, folder):
            failed.append(name)
    print(f"Done. Failed: {len(failed)} (marubadi run panna failed mattum varum)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external", action="store_true", help="Montgomery set download")
    args = parser.parse_args()

    if not args.external:
        # 0001-0326 normal (_0), 0327-0662 TB (_1)
        names = [f"CHNCXR_{n:04d}_{int(n > 326)}.png" for n in range(1, 663)]
        download(SHENZHEN, names, DATA_DIR)
        return

    try:
        index = get(MONTGOMERY, timeout=60).decode("utf-8", "ignore")
        names = sorted(set(re.findall(r"MCUCXR_\d{4}_[01]\.png", index)))
    except Exception as exc:
        names = []
        print("Index read aagala:", exc)
    if not names:
        print("Montgomery files list kidaikkala. Browser-la download panni")
        print(f"MCUCXR_xxxx_0/1.png files-a '{EXTERNAL_DIR.name}' folder-la podunga.")
        return
    download(MONTGOMERY, names, EXTERNAL_DIR)


if __name__ == "__main__":
    main()