"""Handwritten paragraphs in the style of IAM pages."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from PIL import Image

from ..fonts import FontPool, load_font
from ..page import Page
from ..render import RenderedLine, render_line
from ..text import Corpus, wrap
from .base import BaseOptions, Generator, between, place_block, register

INKS = [(20, 20, 25), (15, 25, 70), (25, 35, 95), (40, 40, 45), (10, 30, 60)]


@dataclass
class Hand:
    """One writer: a font, a size and the irregularities applied to every line they write."""

    font_path: str | None
    size: int
    ink: tuple[int, int, int]
    slant: float
    baseline_jitter: float
    spacing_jitter: float

    @classmethod
    def sample(cls, rng: random.Random, handwriting: FontPool, printed: FontPool, handwriting_probability: float,
               size, slant, baseline_jitter, spacing_jitter, inks=INKS) -> "Hand":
        cursive = rng.random() < handwriting_probability or printed.uses_default
        pool = handwriting if cursive else printed
        return cls(
            pool.sample(rng), int(between(rng, size)), tuple(rng.choice(inks)),
            between(rng, slant) if cursive else 0.0,
            between(rng, baseline_jitter) if cursive else 0.0,
            between(rng, spacing_jitter) if cursive else 0.0,
        )

    def scaled(self, factor: float) -> "Hand":
        return Hand(self.font_path, max(8, round(self.size * factor)), self.ink, self.slant,
                    self.baseline_jitter, self.spacing_jitter)

    @property
    def font(self):
        return load_font(self.font_path, self.size)

    def measure(self, text: str) -> float:
        return self.font.getlength(text) + abs(self.slant) * self.size

    def write(self, text: str, rng: random.Random) -> RenderedLine:
        return render_line(text, self.font, self.ink, rng, self.slant, self.baseline_jitter, self.spacing_jitter)

    def chars_per_line(self, width: float) -> int:
        return max(1, int(width / (self.font.getlength("the quick brown fox jumps over a lazy dog") / 41)))


def end_at_sentence(lines: list[str]) -> list[str]:
    """Cut the last line after its final sentence end, when the block holds one."""
    for i in range(len(lines) - 1, 0, -1):
        match = list(re.finditer(r"[.!?](?=\s|$)", lines[i]))
        if match:
            return lines[:i] + [lines[i][:match[-1].end()]]
    return lines


@dataclass
class HandwritingOptions(BaseOptions):
    corpus: str | list = "en"
    charset: str | None = None
    handwriting_fonts: str | list = "fonts/handwriting"
    printed_fonts: str | list = "fonts/print"
    handwriting_probability: float = 0.9
    width: list = field(default_factory=lambda: [850, 1250])
    lines: list = field(default_factory=lambda: [3, 12])
    font_size: list = field(default_factory=lambda: [30, 46])
    line_spacing: list = field(default_factory=lambda: [1.1, 1.6])
    margin: list = field(default_factory=lambda: [0.02, 0.07])
    slant: list = field(default_factory=lambda: [-0.12, 0.3])
    baseline_jitter: list = field(default_factory=lambda: [0.0, 0.06])
    spacing_jitter: list = field(default_factory=lambda: [0.1, 0.4])
    indent_jitter: float = 0.012
    hyphenate: float = 0.25
    sentence_end: float = 0.5


@register("handwriting")
class HandwritingGenerator(Generator):
    """A block of handwritten lines from a text corpus, cropped below the last line like IAM pages."""

    Options = HandwritingOptions

    def __init__(self, options: HandwritingOptions):
        super().__init__(options)
        self.corpus = Corpus(options.corpus, options.charset)
        charset = options.charset or ""
        self.handwriting = FontPool(options.handwriting_fonts, charset)
        self.printed = FontPool(options.printed_fonts, charset)

    def compose(self, rng: random.Random) -> Page:
        o = self.options
        hand = Hand.sample(rng, self.handwriting, self.printed, o.handwriting_probability,
                           o.font_size, o.slant, o.baseline_jitter, o.spacing_jitter)
        width = int(between(rng, o.width))
        margin = int(width * between(rng, o.margin))
        usable = width - 2 * margin
        count = int(between(rng, o.lines))

        passage = self.corpus.passage(rng, int(count * hand.chars_per_line(usable) * 1.3))
        texts = wrap(passage, hand.measure, usable, rng, o.hyphenate)[:count]
        if rng.random() < o.sentence_end:
            texts = end_at_sentence(texts)

        step = hand.size * between(rng, o.line_spacing)
        rendered = [hand.write(text, rng) for text in texts]
        height = int(margin + step * (len(rendered) + 1) + hand.size * 2)
        tone = rng.randint(240, 253)
        paper = tuple(min(255, tone + rng.randint(-2, 2)) for _ in range(3))
        canvas = Image.new("RGB", (max(width, max(r.size[0] for r in rendered) + margin), height), paper)
        lines, bottom = place_block(canvas, rendered, margin, margin, step, rng,
                                    indent_jitter=int(o.indent_jitter * width))
        canvas = canvas.crop((0, 0, canvas.width, min(height, bottom + margin + rng.randint(0, hand.size))))
        return Page(canvas, lines)
