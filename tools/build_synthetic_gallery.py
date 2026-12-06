"""Build the README images of the synthetic data generators.

Writes assets/readme/synthetic-gallery.png (degraded pages with their boxes) and
assets/readme/synthetic-demo.gif (each page is composed, degraded, then annotated line by line).
Run ``python tools/download_fonts.py`` first. ``--synthdog`` adds a page from a SynthDoG ``pages.jsonl``.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

from PIL import Image

from pilot.synthesis import Line, Page, create
from pilot.synthesis.degrade import degrade
from pilot.synthesis.preview import contact_sheet, draw_boxes

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "readme"
PRESETS = {"iam": 11, "rimes": 4, "sroie": 9}
HEIGHT = 560


def preset_pages():
    pages = []
    for name, seed in PRESETS.items():
        preset = json.loads((ROOT / "configs" / "synthesis" / f"{name}.json").read_text(encoding="utf-8"))
        options = {key: str(ROOT / value) if key.endswith("fonts") else value for key, value in preset["options"].items()}
        effects = options.pop("effects")
        generator = create(preset["generator"], **options)
        rng = random.Random(seed)
        clean = generator.compose(rng)
        final = degrade(copy.deepcopy(clean), effects, rng)
        # Degradations may rotate or frame the page: centre the clean page on a canvas of the final size.
        canvas = Image.new("RGB", final.image.size, (243, 247, 252))
        canvas.paste(clean.image, ((canvas.width - clean.image.width) // 2, (canvas.height - clean.image.height) // 2))
        clean.image = canvas
        pages.append((clean, final))
    return pages


def synthdog_page(path: Path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    row = max(rows, key=lambda r: len(r["lines"]))
    with Image.open(path.parent / row["image"]) as image:
        page = Page(image.convert("RGB"), [Line.from_dict(line) for line in row["lines"]])
    return page, page


def progressive(page: Page, count: int) -> Image.Image:
    return draw_boxes(Page(page.image, page.lines[:count]))


def build_gif(pages, path: Path):
    steps = 10
    frames, durations = [], []

    def frame(images):
        sheet = contact_sheet(images, height=HEIGHT, background=(243, 247, 252))
        return sheet.resize((sheet.width * 3 // 5, sheet.height * 3 // 5), Image.Resampling.LANCZOS)

    frames.append(frame([clean.image for clean, _ in pages]))
    durations.append(900)
    for alpha in (0.33, 0.66, 1.0):
        frames.append(frame([Image.blend(clean.image, final.image.convert("RGB"), alpha) for clean, final in pages]))
        durations.append(120)
    for step in range(1, steps + 1):
        frames.append(frame([progressive(final, round(len(final.lines) * step / steps)) for _, final in pages]))
        durations.append(110)
    durations[-1] = 2200
    frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=96) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


def build_gallery(pages, path: Path):
    sheet = contact_sheet([draw_boxes(final) for _, final in pages], height=HEIGHT, background=(243, 247, 252))
    sheet.save(path, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthdog", type=Path, help="A SynthDoG pages.jsonl; its page with most lines is added.")
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    pages = preset_pages()
    if args.synthdog:
        pages.append(synthdog_page(args.synthdog))
    build_gallery(pages, ASSETS / "synthetic-gallery.png")
    build_gif(pages, ASSETS / "synthetic-demo.gif")
    print(f"Wrote {ASSETS / 'synthetic-gallery.png'} and {ASSETS / 'synthetic-demo.gif'}")


if __name__ == "__main__":
    main()
