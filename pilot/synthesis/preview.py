"""Draw pages with their annotated boxes, to check a generator at a glance."""
from __future__ import annotations

from PIL import Image, ImageDraw

from .page import Page

PALETTE = [(37, 99, 235), (8, 127, 120), (114, 82, 201), (217, 119, 6), (190, 24, 93), (22, 163, 74)]


def draw_boxes(page: Page, words: bool = False, width: int = 2) -> Image.Image:
    """Overlay line boxes (coloured by block) and optionally word boxes on a copy of the page."""
    image = page.image.convert("RGB")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    colors: dict[str, tuple] = {}
    for line in page.lines:
        color = colors.setdefault(line.block, PALETTE[len(colors) % len(PALETTE)])
        draw.rectangle(line.box, fill=(*color, 38), outline=(*color, 255), width=width)
        if words:
            for word in line.words:
                draw.rectangle(word.box, outline=(*color, 160), width=1)
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def contact_sheet(images: list[Image.Image], height: int = 520, gap: int = 16, background=(255, 255, 255)):
    """Lay images side by side at a common height."""
    scaled = [im.resize((max(1, round(im.width * height / im.height)), height), Image.Resampling.LANCZOS)
              for im in images]
    sheet = Image.new("RGB", (sum(im.width for im in scaled) + gap * (len(scaled) + 1), height + 2 * gap), background)
    x = gap
    for im in scaled:
        sheet.paste(im, (x, gap))
        x += im.width + gap
    return sheet
