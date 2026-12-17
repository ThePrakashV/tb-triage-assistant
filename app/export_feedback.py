"""Doctor review panna scans-a adutha training-ku feedback/ folder-ku copy pannum."""
import shutil

from app import config, db


def main() -> None:
    config.FEEDBACK_DIR.mkdir(exist_ok=True)
    rows, done = db.to_export(), []
    for r in rows:
        src = config.SCANS_DIR / f"{r['id']}_orig.png"
        if not src.exists():
            continue
        for old in config.FEEDBACK_DIR.glob(f"FB_{r['id']:06d}_*.png"):
            old.unlink()   # doctor label maathina pazhaya copy remove
        shutil.copy(src, config.FEEDBACK_DIR / f"FB_{r['id']:06d}_{r['review_label']}.png")
        done.append(r["id"])
    db.mark_exported(done)
    print(f"Exported {len(done)} reviewed scans to {config.FEEDBACK_DIR.name}/")
    print("Retrain: prepare_data -> train -> calibrate -> evaluate")


if __name__ == "__main__":
    main()