"""Render text lines with ink-tight word and line boxes."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from .page import Box, Line, Word, union


@dataclass
class RenderedLine:
    """An RGBA text patch with boxes relative to its top-left corner."""

    image: Image.Image
    text: str
    words: list[Word]

    @property
    def box(self) -> Box:
        return union(word.box for word in self.words)

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def place(self, canvas: Image.Image, x: int, y: int, block: str = "body") -> Line:
        """Paste the patch on ``canvas`` at ``(x, y)`` and return the line in canvas coordinates."""
        canvas.paste(self.image.convert(canvas.mode), (x, y), self.image.getchannel("A"))
        words = [Word(w.text, _shift(w.box, x, y)) for w in self.words]
        return Line(self.text, union(w.box for w in words), words, block)

    def resized(self, scale: float) -> "RenderedLine":
        width, height = self.image.size
        size = max(1, round(width * scale)), max(1, round(height * scale))
        words = [Word(w.text, tuple(round(v * scale) for v in w.box)) for w in self.words]
        return RenderedLine(self.image.resize(size, Image.Resampling.LANCZOS), self.text, words)


def _shift(box: Box, dx: int, dy: int) -> Box:
    return box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy


def render_line(
    text: str,
    font: ImageFont.FreeTypeFont,
    color=(0, 0, 0),
    rng: random.Random | None = None,
    slant: float = 0.0,
    baseline_jitter: float = 0.0,
    spacing_jitter: float = 0.0,
    opacity: float = 1.0,
) -> RenderedLine:
    """Render one line of text.

    ``slant`` shears the line (positive leans right). ``baseline_jitter`` moves each word up or down
    by up to that fraction of the font size and ``spacing_jitter`` varies inter-word spaces by up to
    that fraction, which makes handwriting fonts look less mechanical. Boxes are tightened to the ink.
    """
    rng = rng or random.Random(0)
    words = text.split()
    if not words:
        raise ValueError("Cannot render an empty line.")
    size = font.size
    ascent, descent = font.getmetrics()
    pad = max(2, size // 6)
    jitter = int(baseline_jitter * size)
    space = font.getlength(" ")

    placements = []
    x = pad
    for word in words:
        dy = rng.randint(-jitter, jitter) if jitter else 0
        placements.append((word, x, pad + jitter + dy))
        x += font.getlength(word) + space * (1 + rng.uniform(-spacing_jitter, spacing_jitter))
    width = math.ceil(x - space + pad)
    height = ascent + descent + 2 * (pad + jitter)

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    boxes = []
    for word, wx, wy in placements:
        draw.text((wx, wy), word, font=font, fill=255)
        left, top, right, bottom = font.getbbox(word)
        boxes.append((wx + left, wy + top, wx + right, wy + bottom))

    if slant:
        baseline = pad + jitter + ascent
        margin = math.ceil(abs(slant) * height)
        mask = mask.transform(
            (width + 2 * margin, height), Image.Transform.AFFINE,
            (1, slant, -margin - slant * baseline, 0, 1, 0), resample=Image.Resampling.BICUBIC,
        )

        def forward(px, py):
            return px + margin + slant * (baseline - py)

        boxes = [
            (min(forward(x1, y1), forward(x1, y2)), y1, max(forward(x2, y1), forward(x2, y2)), y2)
            for x1, y1, x2, y2 in boxes
        ]

    tight = []
    for word, (x1, y1, x2, y2) in zip(words, boxes):
        box = (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
        ink = mask.crop(box).getbbox()
        if ink:
            box = (box[0] + ink[0], box[1] + ink[1], box[0] + ink[2], box[1] + ink[3])
        tight.append(Word(word, box))

    patch = Image.new("RGBA", mask.size, (*color, 0))
    alpha = mask.point(lambda v: round(v * opacity)) if opacity < 1 else mask
    patch.putalpha(alpha)
    return RenderedLine(patch, " ".join(words), tight)
