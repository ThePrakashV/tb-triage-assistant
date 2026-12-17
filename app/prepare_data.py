"""Seeded, stratified split + duplicate check. Feedback images train-ku mattum."""
import csv
import hashlib
import random

from app.config import DATA_DIR, FEEDBACK_DIR, MANIFEST, ROOT, SEED


def label_of(name: str) -> int:
    return int(name.rsplit("_", 1)[1].split(".")[0])


def main() -> None:
    seen = set()

    def unique(paths):
        for path in paths:
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in seen:
                print("duplicate skip:", path.name)
                continue
            seen.add(digest)
            yield path

    by_label = {0: [], 1: []}
    for path in unique(sorted(DATA_DIR.glob("*.png"))):
        by_label[label_of(path.name)].append(path)
    if min(len(v) for v in by_label.values()) < 10:
        raise SystemExit(f"{DATA_DIR} la images podhavillai. First: python -m app.download_data")

    rng = random.Random(SEED)
    rows = []
    for label, paths in by_label.items():
        rng.shuffle(paths)
        n_train, n_val = int(len(paths) * 0.70), int(len(paths) * 0.15)
        for i, path in enumerate(paths):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            rows.append((path.relative_to(ROOT).as_posix(), label, split, "shenzhen"))

    for path in unique(sorted(FEEDBACK_DIR.glob("*.png"))):
        rows.append((path.relative_to(ROOT).as_posix(), label_of(path.name), "train", "feedback"))

    MANIFEST.parent.mkdir(exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "split", "source"])
        writer.writerows(rows)
    for split in ("train", "val", "test"):
        labels = [r[1] for r in rows if r[2] == split]
        print(f"{split:5s}: {len(labels)} images, TB={sum(labels)}")


if __name__ == "__main__":
    main()