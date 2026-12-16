"""
Prepare model-agnostic evaluation inputs for each dashboard.

Full-page screenshots captured by Selenium can be very tall (up to 1920 x 24,135 px).
Vision APIs downscale such images to fit their size limits, which makes page text
illegible (e.g., a 1920 x 24,135 px page shrinks to roughly 163 x 2,048 px).
To give every model the same legible input, each screenshot is:

  1. resized to at most MAX_WIDTH px wide (aspect ratio preserved), then
  2. cut top-to-bottom into sequential tiles of at most TILE_HEIGHT px, and
  3. saved as JPEG.

With the defaults (1920 x 1950) every tile stays under 3.75 megapixels and under
3,000 px per side, so no API rescales it further, including requests carrying
more than 20 images.

A manifest (tiles/<dashboard>/manifest.json) records the source file, tile order,
dimensions, and SHA-256 hash of every tile so runs can be audited and reproduced.

Usage:
    python prepare_inputs.py   (defaults: ../results/1_scraped_dashboards -> ../results/1_tiles)
"""

import argparse
import hashlib
import json
import os
import re

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

Image.MAX_IMAGE_PIXELS = None  # full-page screenshots exceed PIL's default safety limit

MAX_WIDTH = 1920
TILE_HEIGHT = 1950
JPEG_QUALITY = 85


def page_index(filename, prefix):
    match = re.match(rf"^{prefix}_(\d+)\.", filename)
    return int(match.group(1)) if match else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tile_dashboard(src_dir, out_dir, max_width=MAX_WIDTH, tile_height=TILE_HEIGHT):
    os.makedirs(out_dir, exist_ok=True)
    pages = {}
    for fname in os.listdir(src_dir):
        idx = page_index(fname, "screenshot")
        if idx is not None:
            pages.setdefault(idx, {})["screenshot"] = fname
        idx = page_index(fname, "html_section")
        if idx is not None and fname.endswith(".json"):
            pages.setdefault(idx, {})["html"] = fname

    manifest = {"source_dir": os.path.abspath(src_dir), "max_width": max_width,
                "tile_height": tile_height, "jpeg_quality": JPEG_QUALITY, "pages": []}
    for idx in sorted(pages):
        entry = {"page": idx, "html": pages[idx].get("html"), "tiles": []}
        shot = pages[idx].get("screenshot")
        if shot:
            img = Image.open(os.path.join(src_dir, shot)).convert("RGB")
            entry["screenshot"] = shot
            entry["original_size"] = list(img.size)
            if img.width > max_width:
                img = img.resize((max_width, round(img.height * max_width / img.width)), Image.LANCZOS)
            n_tiles = -(-img.height // tile_height)  # ceiling division
            for t in range(n_tiles):
                tile = img.crop((0, t * tile_height, img.width, min((t + 1) * tile_height, img.height)))
                tile_name = f"page_{idx:02d}_tile_{t + 1:02d}_of_{n_tiles:02d}.jpg"
                tile_path = os.path.join(out_dir, tile_name)
                tile.save(tile_path, "JPEG", quality=JPEG_QUALITY)
                entry["tiles"].append({"file": tile_name, "size": list(tile.size), "sha256": sha256(tile_path)})
        manifest["pages"].append(entry)

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "..", "results", "1_scraped_dashboards"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "1_tiles"))
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    parser.add_argument("--tile-height", type=int, default=TILE_HEIGHT)
    args = parser.parse_args()

    for name in sorted(os.listdir(args.data_dir)):
        src = os.path.join(args.data_dir, name)
        if os.path.isdir(src) and name.startswith("dashboard_"):
            m = tile_dashboard(src, os.path.join(args.out_dir, name), args.max_width, args.tile_height)
            n_tiles = sum(len(p["tiles"]) for p in m["pages"])
            print(f"{name}: {len(m['pages'])} pages -> {n_tiles} tiles")
