import shutil
from pathlib import Path
import kagglehub

TARGET_BASE = Path("apple_fruit_data")
FRESH_OUT = TARGET_BASE / "Fresh_Apple"
ROTTEN_OUT = TARGET_BASE / "Rotten_Apple"
MAX_PER_CLASS = 80


def _copy_matching_images(src_root: Path, dst_dir: Path, keywords: tuple[str, ...], prefix: str) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for img_path in src_root.rglob("*"):
        if not img_path.is_file():
            continue
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        full_str = str(img_path).lower()
        if "apple" in full_str and any(k in full_str for k in keywords):
            count += 1
            shutil.copy2(img_path, dst_dir / f"{prefix}_{count:03d}{img_path.suffix.lower()}")
            if count >= MAX_PER_CLASS:
                break
    return count


def main() -> None:
    dataset_path = Path(kagglehub.dataset_download("sriramr/fruits-fresh-and-rotten-for-classification"))
    fresh_n = _copy_matching_images(dataset_path, FRESH_OUT, ("fresh",), "fresh")
    rotten_n = _copy_matching_images(dataset_path, ROTTEN_OUT, ("rotten",), "rotten")
    print(f"تەواو بوو! Fresh_Apple: {fresh_n} وێنە | Rotten_Apple: {rotten_n} وێنە")


if __name__ == "__main__":
    main()