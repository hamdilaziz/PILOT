"""Page representation shared by every generator, and conversion to PILOT training targets."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]
TASKS = ("ocr", "ocr_with_boxes", "find_it", "ocr_on_box")
MAX_COORD_TOKEN = 499


@dataclass
class Word:
    text: str
    box: Box


@dataclass
class Line:
    """One transcribed region: a text line (or a line segment on receipts) with its words."""

    text: str
    box: Box
    words: list[Word] = field(default_factory=list)
    block: str = "body"

    @classmethod
    def from_dict(cls, data: dict) -> "Line":
        words = [Word(w["text"], tuple(w["box"])) for w in data.get("words", [])]
        return cls(data["text"], tuple(data["box"]), words, data.get("block", "body"))


@dataclass
class Page:
    image: Image.Image
    lines: list[Line]
    fields: dict[str, str] = field(default_factory=dict)

    def map_boxes(self, transform) -> None:
        """Apply ``transform(box) -> box`` to every line and word box."""
        for line in self.lines:
            line.box = transform(line.box)
            for word in line.words:
                word.box = transform(word.box)

    def clip(self) -> None:
        """Clip boxes to the image and drop lines that ended up outside it."""
        width, height = self.image.size

        def clip(box):
            x1, y1, x2, y2 = box
            return max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)

        self.map_boxes(clip)
        self.lines = [line for line in self.lines if _area(line.box) > 0 and line.text.strip()]
        for line in self.lines:
            line.words = [word for word in line.words if _area(word.box) > 0]


def _area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def union(boxes) -> Box:
    boxes = np.asarray(list(boxes))
    return int(boxes[:, 0].min()), int(boxes[:, 1].min()), int(boxes[:, 2].max()), int(boxes[:, 3].max())


def box_tokens(box: Box, bin_size: int) -> tuple[str, str]:
    """Return the top-left and bottom-right coordinate tokens of a pixel box."""
    x1, y1, x2, y2 = (int(v) // bin_size for v in box)
    if max(x1, y1, x2, y2) > MAX_COORD_TOKEN:
        raise ValueError(f"Box {box} exceeds coordinate token <*_{MAX_COORD_TOKEN}> with bin size {bin_size}.")
    return f"<x_{x1}><y_{y1}>", f"<x_{x2}><y_{y2}>"


def ocr_target(lines: list[Line]) -> str:
    return "<sep/>".join(line.text for line in lines)


def ocr_with_boxes_target(lines: list[Line], bin_size: int) -> str:
    parts = []
    for line in lines:
        start, end = box_tokens(line.box, bin_size)
        parts.append(f"{start}{line.text}{end}")
    return "<sep/>".join(parts)


def _normalize_word(text: str) -> str:
    return re.sub(r"^\W+|\W+$", "", text)


def spotting_example(page: Page, bin_size: int, rng: random.Random, min_length: int = 3):
    """Pick a query word on the page and return ``(prompt, target)`` listing every occurrence."""
    occurrences: dict[str, list[Box]] = {}
    for line in page.lines:
        for word in line.words:
            key = _normalize_word(word.text)
            if len(key) >= min_length:
                occurrences.setdefault(key, []).append(word.box)
    if not occurrences:
        return None
    query = rng.choice(sorted(occurrences))
    target = "".join("".join(box_tokens(box, bin_size)) for box in occurrences[query])
    return f"<find_it> {query}", target


def region_example(page: Page, bin_size: int, rng: random.Random, max_lines: int = 4):
    """Pick consecutive lines of one block and return ``(prompt, target)`` for region-conditioned OCR."""
    if not page.lines:
        return None
    start = rng.randrange(len(page.lines))
    block = page.lines[start].block
    selected = [page.lines[start]]
    for line in page.lines[start + 1:start + rng.randint(1, max_lines)]:
        if line.block != block:
            break
        selected.append(line)
    start_token, end_token = box_tokens(union(line.box for line in selected), bin_size)
    return f"<ocr_on_box> {start_token}{end_token}", ocr_target(selected)


def page_examples(page: Page, tasks, bin_size: int, rng: random.Random) -> list[tuple[str, str]]:
    """Return one ``(prompt, target)`` pair per requested task that the page supports."""
    examples = []
    for task in tasks:
        if task == "ocr":
            examples.append(("<ocr>", ocr_target(page.lines)))
        elif task == "ocr_with_boxes":
            examples.append(("<ocr_with_boxes>", ocr_with_boxes_target(page.lines, bin_size)))
        elif task == "find_it":
            example = spotting_example(page, bin_size, rng)
            if example:
                examples.append(example)
        elif task == "ocr_on_box":
            example = region_example(page, bin_size, rng)
            if example:
                examples.append(example)
        else:
            raise ValueError(f"Unknown task {task!r}; choose from {', '.join(TASKS)}.")
    return examples
