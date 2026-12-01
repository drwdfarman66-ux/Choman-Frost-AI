import hashlib
import io
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
import requests

BASE_DIR = Path("apple_fruit_data")
FRESH_DIR = BASE_DIR / "Fresh_Apple"
ROTTEN_DIR = BASE_DIR / "Rotten_Apple"

TARGET_PER_CLASS = 40
TIMEOUT = 12

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

FRESH_QUERIES = ["fresh apple", "red apple", "green apple"]
ROTTEN_QUERIES = ["rotten apple", "spoiled apple", "bruised apple"]


def _save_unique_jpeg(img: Image.Image, out_dir: Path, prefix: str, seen_hashes: set[str]) -> bool:
    buf = io.BytesIO()
    img.resize((160, 160), Image.Resampling.LANCZOS).save(buf, format="JPEG", quality=90)
    raw = buf.getvalue()
    h = hashlib.md5(raw).hexdigest()
    if h in seen_hashes:
        return False
    seen_hashes.add(h)
    idx = len(list(out_dir.glob("*.jpg"))) + 1
    (out_dir / f"{prefix}_{idx:03d}.jpg").write_bytes(raw)
    return True


def _fetch_online_urls(queries: list[str]) -> list[str]:
    urls: list[str] = []
    for q in queries:
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrsearch": f"filetype:bitmap {q}",
                    "gsrnamespace": 6,
                    "gsrlimit": 20,
                    "prop": "imageinfo",
                    "iiprop": "url",
                },
                headers=HEADERS,
                timeout=TIMEOUT,
            )
            if r.ok:
                pages = r.json().get("query", {}).get("pages", {})
                for p in pages.values():
                    info = p.get("imageinfo", [])
                    if info and info[0].get("url"):
                        u = info[0]["url"]
                        if u not in urls:
                            urls.append(u)
        except Exception:
            pass
    return urls


def _make_fresh_sample(rng: np.random.Generator) -> Image.Image:
    bg = int(rng.integers(210, 248))
    img = Image.new("RGB", (160, 160), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    cx = int(rng.integers(68, 93))
    cy = int(rng.integers(72, 94))
    rx = int(rng.integers(40, 54))
    ry = int(rng.integers(42, 56))

    variant = int(rng.integers(0, 3))
    if variant == 0:
        color = (int(rng.integers(190, 238)), int(rng.integers(35, 85)), int(rng.integers(25, 60)))
    elif variant == 1:
        color = (int(rng.integers(80, 145)), int(rng.integers(175, 225)), int(rng.integers(40, 95)))
    else:
        color = (int(rng.integers(210, 245)), int(rng.integers(165, 210)), int(rng.integers(45, 90)))

    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=color)
    draw.ellipse([cx - 10, cy - ry - 4, cx + 10, cy - ry + 10], fill=(bg, bg, bg))
    draw.rectangle([cx - 2, cy - ry - 14, cx + 2, cy - ry + 2], fill=(92, 56, 28))
    draw.ellipse([cx - rx // 2, cy - ry // 2, cx - rx // 2 + 10, cy - ry // 2 + 16], fill=(255, 245, 240))

    angle = float(rng.uniform(-25, 25))
    img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(bg, bg, bg))
    return img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.2, 0.8))))


def _make_rotten_sample(rng: np.random.Generator) -> Image.Image:
    bg = int(rng.integers(185, 232))
    img = Image.new("RGB", (160, 160), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    cx = int(rng.integers(68, 93))
    cy = int(rng.integers(72, 94))
    rx = int(rng.integers(38, 52))
    ry = int(rng.integers(40, 54))

    base_color = (int(rng.integers(110, 155)), int(rng.integers(72, 105)), int(rng.integers(38, 65)))
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=base_color)
    draw.ellipse([cx - 10, cy - ry - 4, cx + 10, cy - ry + 10], fill=(bg, bg, bg))

    spots = int(rng.integers(6, 13))
    for _ in range(spots):
        px = int(rng.integers(cx - rx + 6, cx + rx - 6))
        py = int(rng.integers(cy - ry + 6, cy + ry - 6))
        pr = int(rng.integers(6, 17))
        spot_color = (int(rng.integers(40, 82)), int(rng.integers(24, 52)), int(rng.integers(12, 32)))
        draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=spot_color)

    angle = float(rng.uniform(-30, 30))
    img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(bg, bg, bg))
    return img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 1.1))))


def populate_class(
    queries: list[str],
    out_dir: Path,
    prefix: str,
    maker_fn,
    seed: int,
    target: int = TARGET_PER_CLASS,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()
    for f in out_dir.glob("*.jpg"):
        seen_hashes.add(hashlib.md5(f.read_bytes()).hexdigest())

    for url in _fetch_online_urls(queries):
        if len(list(out_dir.glob("*.jpg"))) >= target:
            break
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            if r.ok and r.content:
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                if min(im.size) >= 70:
                    _save_unique_jpeg(im, out_dir, prefix, seen_hashes)
        except Exception:
            continue

    rng = np.random.default_rng(seed)
    guard = 0
    while len(list(out_dir.glob("*.jpg"))) < target and guard < target * 10:
        guard += 1
        _save_unique_jpeg(maker_fn(rng), out_dir, prefix, seen_hashes)

    return len(list(out_dir.glob("*.jpg")))


def main() -> None:
    fresh_n = populate_class(FRESH_QUERIES, FRESH_DIR, "fresh", _make_fresh_sample, seed=101)
    rotten_n = populate_class(ROTTEN_QUERIES, ROTTEN_DIR, "rotten", _make_rotten_sample, seed=202)
    print(f"تەواو بوو! Fresh_Apple: {fresh_n} وێنە | Rotten_Apple: {rotten_n} وێنە")


if __name__ == "__main__":
    main()