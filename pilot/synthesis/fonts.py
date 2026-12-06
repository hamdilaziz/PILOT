"""Font discovery and sampling."""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

FONT_SUFFIXES = {".ttf", ".otf"}


@lru_cache(maxsize=512)
def load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType font, or Pillow's bundled font when ``path`` is None."""
    if path is None:
        return ImageFont.load_default(size)
    return ImageFont.truetype(path, size)


@lru_cache(maxsize=512)
def _codepoints(path: str) -> frozenset[int] | None:
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return None
    with TTFont(path, lazy=True) as font:
        return frozenset(font.getBestCmap() or {})


def supports(path: str, characters: str) -> bool:
    """Whether the font has a glyph for every character (assumed true without fontTools)."""
    codepoints = _codepoints(path)
    if codepoints is None:
        return True
    return all(ord(char) in codepoints for char in set(characters) if not char.isspace())


class FontPool:
    """Fonts found under one or more directories, optionally restricted to those covering a charset."""

    def __init__(self, directories=(), charset: str = "", allow_default: bool = True):
        self.paths: list[str] = []
        for directory in [directories] if isinstance(directories, (str, Path)) else directories:
            directory = Path(directory)
            if directory.is_file():
                candidates = [directory]
            elif directory.is_dir():
                candidates = sorted(p for p in directory.rglob("*") if p.suffix.lower() in FONT_SUFFIXES)
            else:
                candidates = []
            self.paths.extend(str(p) for p in candidates if supports(str(p), charset))
        if not self.paths and not allow_default:
            raise FileNotFoundError(f"No usable font in {directories}. Run: python tools/download_fonts.py")
        self.uses_default = not self.paths

    def __len__(self) -> int:
        return max(1, len(self.paths))

    def sample(self, rng: random.Random) -> str | None:
        return rng.choice(self.paths) if self.paths else None

    def font(self, rng: random.Random, size: int) -> ImageFont.FreeTypeFont:
        return load_font(self.sample(rng), size)
