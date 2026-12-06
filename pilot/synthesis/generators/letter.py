"""Handwritten French correspondence in the style of RIMES letters."""
from __future__ import annotations

import random
import unicodedata
from dataclasses import dataclass, field

from PIL import Image

from .. import vocab
from ..fonts import FontPool
from ..page import Line, Page
from ..text import Corpus, wrap
from .base import BaseOptions, Generator, between, place_block, register
from .handwriting import Hand, end_at_sentence


def _digits(rng: random.Random, count: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(count))


def _reference(rng: random.Random) -> str:
    letters = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(rng.randint(0, 3)))
    return f"{letters}{_digits(rng, rng.randint(5, 9))}" + (f"-{_digits(rng, 2)}" if rng.random() < 0.3 else "")


def _city(rng: random.Random) -> tuple[str, str]:
    return rng.choice(vocab.FR_CITIES)


def _street(rng: random.Random) -> str:
    number = f"{rng.randint(1, 140)}{rng.choice(['', '', '', ' bis', ' ter'])}"
    return f"{number} {rng.choice(vocab.FR_STREET_TYPES)} {rng.choice(vocab.FR_STREET_NAMES)}"


def _upper(text: str, rng: random.Random, probability: float) -> str:
    """Capitalize with the given probability, dropping accents as is common on French capitals."""
    if rng.random() >= probability:
        return text
    return "".join(c for c in unicodedata.normalize("NFKD", text.upper()) if not unicodedata.combining(c))


def sender_block(rng: random.Random, city: str, code: str) -> list[str]:
    first, last = rng.choice(vocab.FR_FIRST_NAMES), rng.choice(vocab.FR_LAST_NAMES)
    name = rng.choice([f"{first} {last}", f"{last.upper()} {first}", f"{rng.choice(['M.', 'Mme', 'Mlle'])} {first} {last}"])
    lines = [name, _street(rng), f"{code} {_upper(city, rng, 0.5)}"]
    if rng.random() < 0.5:
        lines.append(f"Tél : 0{rng.randint(1, 7)} {' '.join(_digits(rng, 2) for _ in range(4))}")
    if rng.random() < 0.2:
        lines.append(f"{first.lower()}.{last.lower()}@exemple.fr")
    return [_upper(line, rng, 0.15) for line in lines]


def recipient_block(rng: random.Random) -> list[str]:
    company = rng.choice(vocab.FR_COMPANIES).format(name=rng.choice(vocab.FR_COMPANY_WORDS))
    city, code = _city(rng)
    lines = [company]
    if rng.random() < 0.6:
        lines.append(rng.choice(vocab.FR_DEPARTMENTS))
    if rng.random() < 0.3:
        lines.append(f"BP {rng.randint(10, 9999)}")
    lines += [_street(rng), f"{code} {_upper(city, rng, 0.6)}"]
    return [_upper(line, rng, 0.2) for line in lines]


def date_line(rng: random.Random, city: str) -> str:
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2003, 2024)
    return rng.choice([
        f"{city}, le {day} {vocab.FR_MONTHS[month - 1]} {year}",
        f"Le {day} {vocab.FR_MONTHS[month - 1]} {year}",
        f"{city}, le {day:02d}/{month:02d}/{year}",
        f"Fait à {city}, le {day:02d}/{month:02d}/{year}",
    ])


@dataclass
class LetterOptions(BaseOptions):
    corpus: str | list = "fr"
    charset: str | None = None
    handwriting_fonts: str | list = "fonts/handwriting"
    printed_fonts: str | list = "fonts/print"
    handwriting_probability: float = 0.95
    width: list = field(default_factory=lambda: [1100, 1400])
    aspect_ratio: list = field(default_factory=lambda: [1.35, 1.45])
    font_size: list = field(default_factory=lambda: [30, 44])
    line_spacing: list = field(default_factory=lambda: [1.15, 1.6])
    margin: list = field(default_factory=lambda: [0.04, 0.09])
    slant: list = field(default_factory=lambda: [-0.1, 0.3])
    baseline_jitter: list = field(default_factory=lambda: [0.0, 0.05])
    spacing_jitter: list = field(default_factory=lambda: [0.1, 0.4])
    body_lines: list = field(default_factory=lambda: [4, 16])
    paragraphs: list = field(default_factory=lambda: [1, 3])
    hyphenate: float = 0.15
    crop: float = 0.2
    block_probability: dict = field(default_factory=lambda: {
        "sender": 0.9, "recipient": 0.85, "date": 0.7, "subject": 0.8, "reference": 0.5,
        "opening": 0.9, "closing": 0.7, "attachment": 0.3,
    })


@register("letter")
class LetterGenerator(Generator):
    """A full-page letter: addresses, date, subject, opening, body paragraphs and closing."""

    Options = LetterOptions

    def __init__(self, options: LetterOptions):
        super().__init__(options)
        self.corpus = Corpus(options.corpus, options.charset)
        charset = options.charset or ""
        self.handwriting = FontPool(options.handwriting_fonts, charset)
        self.printed = FontPool(options.printed_fonts, charset)

    def compose(self, rng: random.Random) -> Page:
        o = self.options
        keep = {name: rng.random() < p for name, p in o.block_probability.items()}
        hand = Hand.sample(rng, self.handwriting, self.printed, o.handwriting_probability,
                           o.font_size, o.slant, o.baseline_jitter, o.spacing_jitter)
        width = int(between(rng, o.width))
        height = int(width * between(rng, o.aspect_ratio))
        margin = int(width * between(rng, o.margin))
        step = hand.size * between(rng, o.line_spacing)
        tone = rng.randint(238, 252)
        canvas = Image.new("RGB", (width, height), tuple(min(255, tone + rng.randint(-3, 3)) for _ in range(3)))
        lines: list[Line] = []
        y = margin

        def write(texts, x, top, block, max_width, first_indent=0):
            nonlocal lines
            wrapped = [part for text in texts for part in wrap(text, hand.measure, max_width - first_indent)]
            rendered = [hand.write(text, rng) for text in wrapped]
            if not rendered or top + step * len(rendered) > height - margin:
                return top
            placed, bottom = place_block(canvas, rendered, x, top, step, rng, block,
                                         indent_jitter=hand.size // 6, first_indent=first_indent)
            lines += placed
            return bottom

        city, code = _city(rng)
        column = int(width * rng.uniform(0.48, 0.6))
        if keep["sender"]:
            sender_bottom = write(sender_block(rng, city, code), margin, y, "sender", column - margin - hand.size)
        else:
            sender_bottom = y
        if keep["recipient"]:
            top = y + hand.size * rng.randint(0, 2) if rng.random() < 0.5 else sender_bottom + hand.size
            y = max(sender_bottom, write(recipient_block(rng), column, top, "recipient", width - column - margin))
        else:
            y = sender_bottom
        if keep["date"]:
            y = write([date_line(rng, city)], column, y + hand.size * rng.uniform(0.5, 1.5), "date",
                      width - column - margin)
        y += hand.size * rng.uniform(1.0, 2.5)
        if keep["subject"]:
            subject = rng.choice(vocab.FR_SUBJECTS).format(num=_digits(rng, rng.randint(5, 8)))
            y = write([f"Objet : {subject}"], margin, y, "subject", width - 2 * margin)
        if keep["reference"]:
            y = write([rng.choice(vocab.FR_REFERENCES).format(ref=_reference(rng))], margin, y, "reference",
                      width - 2 * margin)
        y += hand.size * rng.uniform(0.8, 2.0)
        if keep["opening"]:
            y = write([rng.choice(vocab.FR_OPENINGS)], margin + rng.randint(0, hand.size * 3), y, "opening",
                      width - 2 * margin) + hand.size * rng.uniform(0.3, 1.0)

        budget = int(between(rng, o.body_lines))
        paragraphs = int(between(rng, o.paragraphs))
        indent = hand.size * rng.randint(0, 3)
        for index in range(paragraphs):
            share = max(1, budget // (paragraphs - index))
            passage = self.corpus.passage(rng, share * hand.chars_per_line(width - 2 * margin))
            texts = end_at_sentence(wrap(passage, hand.measure, width - 2 * margin - indent, rng, o.hyphenate)[:share])
            y = write([" ".join(texts)], margin, y, "body", width - 2 * margin, first_indent=indent)
            y += hand.size * rng.uniform(0.2, 0.9)
            budget -= len(texts)
            if budget <= 0:
                break
        if keep["closing"]:
            y = write([rng.choice(vocab.FR_CLOSINGS)], margin, y, "body", width - 2 * margin, first_indent=indent)
        if keep["attachment"]:
            y = write([rng.choice(vocab.FR_ATTACHMENTS)], margin, y + hand.size, "attachment", width - 2 * margin)

        if rng.random() < o.crop and lines:
            canvas = canvas.crop((0, 0, width, min(height, int(y + margin))))
        return Page(canvas, lines)
