import shutil
from pathlib import Path
import kagglehub

ROTTEN_OUT = Path("apple_fruit_data/Rotten_Apple")
FRESH_DIR = Path("apple_fruit_data/Fresh_Apple")


def main() -> None:
    ROTTEN_OUT.mkdir(parents=True, exist_ok=True)
    fresh_count = len([p for p in FRESH_DIR.glob("*") if p.is_file()]) if FRESH_DIR.exists() else 40
    target = max(fresh_count, 20)

    dataset_path = Path(kagglehub.dataset_download("sriramr/fruits-fresh-and-rotten-for-classification"))
    existing = len([p for p in ROTTEN_OUT.glob("*") if p.is_file()])
    added = 0

    for img_path in dataset_path.rglob("*"):
        if existing + added >= target:
            break
        if not img_path.is_file():
            continue
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        parts = [part.lower() for part in img_path.parts]
        if any("rottenapple" in part or part == "rotten_apples" for part in parts):
            added += 1
            out_name = f"rotten_clean_{existing + added:03d}{img_path.suffix.lower()}"
            shutil.copy2(img_path, ROTTEN_OUT / out_name)

    total_rotten = len([p for p in ROTTEN_OUT.glob("*") if p.is_file()])
    print(f"تەواو بوو! زیادکراو: {added} | کۆی Rotten_Apple: {total_rotten} | کۆی Fresh_Apple: {fresh_count}")


if __name__ == "__main__":
    main()