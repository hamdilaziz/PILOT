"""Scanning and capture degradations that keep boxes consistent with the image.

Each effect is configured by name with a probability ``p`` and its own parameters, for example
``{"rotate": {"p": 0.3, "degrees": 2}, "blur": {"p": 0.5, "radius": [0.2, 1.0]}}``.
Effects run in the order they are listed. Geometric effects also transform every box of the page.
"""
from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image, ImageFilter

from .page import Page


def _uniform(rng: random.Random, value) -> float:
    return rng.uniform(*value) if isinstance(value, (list, tuple)) else float(value)


def _numpy_rng(rng: random.Random) -> np.random.Generator:
    return np.random.default_rng(rng.getrandbits(64))


def _smooth_noise(nrng: np.random.Generator, size: tuple[int, int], scale: int) -> np.ndarray:
    """Low-frequency noise in [0, 1] with features about ``scale`` pixels wide."""
    width, height = size
    grid = nrng.random((max(2, height // scale + 2), max(2, width // scale + 2))).astype(np.float32)
    noise = Image.fromarray((grid * 255).astype(np.uint8)).resize(size, Image.Resampling.BICUBIC)
    return np.asarray(noise, dtype=np.float32) / 255


def rotate(page: Page, rng: random.Random, degrees=2.0, fill=None) -> None:
    """Rotate by up to ``degrees``; uncovered corners take ``fill`` or, by default, the mean border colour."""
    angle = rng.uniform(-degrees, degrees)
    width, height = page.image.size
    if fill is None:
        pixels = np.asarray(page.image.convert("RGB"))
        border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        fill = border.mean(axis=0).round().astype(int)
    page.image = page.image.convert("RGB").rotate(angle, Image.Resampling.BICUBIC, expand=True,
                                                  fillcolor=tuple(int(v) for v in fill))
    new_width, new_height = page.image.size
    theta = math.radians(angle)
    cos, sin = math.cos(theta), math.sin(theta)
    cx, cy, ncx, ncy = width / 2, height / 2, new_width / 2, new_height / 2

    def transform(box):
        corners = [(box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])]
        # PIL rotates counter-clockwise in image coordinates (y points down).
        points = [(ncx + (x - cx) * cos + (y - cy) * sin, ncy - (x - cx) * sin + (y - cy) * cos) for x, y in corners]
        xs, ys = zip(*points)
        return math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))

    page.map_boxes(transform)


def paper(page: Page, rng: random.Random, strength=(0.02, 0.08), tint=0.5) -> None:
    """Uneven paper tone with an optional warm or cool tint."""
    nrng = _numpy_rng(rng)
    pixels = np.asarray(page.image.convert("RGB"), dtype=np.float32)
    texture = _smooth_noise(nrng, page.image.size, scale=rng.randint(40, 200))
    shade = 1 - _uniform(rng, strength) * texture[..., None]
    if rng.random() < tint:
        shade = shade * np.array([1.0, rng.uniform(0.96, 1.0), rng.uniform(0.88, 1.0)], dtype=np.float32)
    page.image = Image.fromarray(np.clip(pixels * shade, 0, 255).astype(np.uint8))


def ink(page: Page, rng: random.Random, fade=(0.0, 0.35), patchiness=0.5) -> None:
    """Lighten the ink unevenly, as with a drying pen or a worn printer head."""
    nrng = _numpy_rng(rng)
    pixels = np.asarray(page.image.convert("RGB"), dtype=np.float32)
    darkness = 1 - pixels.mean(axis=2, keepdims=True) / 255
    amount = _uniform(rng, fade)
    if rng.random() < patchiness:
        amount = amount * (0.5 + _smooth_noise(nrng, page.image.size, scale=rng.randint(20, 120))[..., None])
    page.image = Image.fromarray(np.clip(pixels + darkness * amount * 255, 0, 255).astype(np.uint8))


def streaks(page: Page, rng: random.Random, count=(1, 4), strength=(0.2, 0.6)) -> None:
    """Faded vertical bands typical of thermal receipt printers."""
    pixels = np.asarray(page.image.convert("RGB"), dtype=np.float32)
    width = pixels.shape[1]
    for _ in range(rng.randint(*count)):
        center, half = rng.uniform(0, width), rng.uniform(3, width / 12)
        columns = np.clip(1 - np.abs(np.arange(width) - center) / half, 0, 1)
        lift = (255 - pixels) * columns[None, :, None] * _uniform(rng, strength)
        pixels = pixels + lift
    page.image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def shadow(page: Page, rng: random.Random, strength=(0.1, 0.35)) -> None:
    """A linear lighting gradient across the page."""
    width, height = page.image.size
    angle = rng.uniform(0, 2 * math.pi)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    ramp = xs / max(width, 1) * math.cos(angle) + ys / max(height, 1) * math.sin(angle)
    ramp = (ramp - ramp.min()) / max(float(np.ptp(ramp)), 1e-6)
    factor = 1 - _uniform(rng, strength) * ramp[..., None]
    pixels = np.asarray(page.image.convert("RGB"), dtype=np.float32)
    page.image = Image.fromarray(np.clip(pixels * factor, 0, 255).astype(np.uint8))


def blur(page: Page, rng: random.Random, radius=(0.2, 1.0)) -> None:
    page.image = page.image.filter(ImageFilter.GaussianBlur(_uniform(rng, radius)))


def noise(page: Page, rng: random.Random, sigma=(2.0, 8.0)) -> None:
    pixels = np.asarray(page.image.convert("RGB"), dtype=np.float32)
    grain = _numpy_rng(rng).normal(0, _uniform(rng, sigma), pixels.shape[:2])[..., None]
    page.image = Image.fromarray(np.clip(pixels + grain, 0, 255).astype(np.uint8))


def jpeg(page: Page, rng: random.Random, quality=(40, 90)) -> None:
    buffer = io.BytesIO()
    page.image.convert("RGB").save(buffer, "JPEG", quality=int(_uniform(rng, quality)))
    page.image = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def backdrop(page: Page, rng: random.Random, margin=(0.02, 0.12), color=((60, 140), (60, 140), (60, 140))) -> None:
    """Place the document on a darker surface, as in a photo or a flatbed scan with the lid open."""
    width, height = page.image.size
    left, right = (round(width * _uniform(rng, margin)) for _ in range(2))
    top, bottom = (round(height * _uniform(rng, margin) / 2) for _ in range(2))
    base = tuple(rng.randint(*channel) for channel in color)
    canvas = Image.new("RGB", (width + left + right, height + top + bottom), base)
    canvas.paste(page.image.convert("RGB"), (left, top))
    page.image = canvas
    page.map_boxes(lambda b: (b[0] + left, b[1] + top, b[2] + left, b[3] + top))


EFFECTS = {
    "rotate": rotate, "paper": paper, "ink": ink, "streaks": streaks, "shadow": shadow,
    "backdrop": backdrop, "blur": blur, "noise": noise, "jpeg": jpeg,
}


def degrade(page: Page, effects: dict, rng: random.Random) -> Page:
    """Apply configured effects in order, each with its probability ``p``."""
    for name, options in effects.items():
        if name not in EFFECTS:
            raise ValueError(f"Unknown effect {name!r}; available: {', '.join(EFFECTS)}.")
        options = dict(options)
        if rng.random() < options.pop("p", 1.0):
            EFFECTS[name](page, rng, **options)
    page.clip()
    return page
