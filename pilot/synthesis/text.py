"""Text sources and pixel-accurate line wrapping."""
from __future__ import annotations

import random
import re
import unicodedata
from pathlib import Path

RESOURCES = Path(__file__).with_name("resources")
BUILTIN_CORPORA = {"en": RESOURCES / "corpus_en.txt", "fr": RESOURCES / "corpus_fr.txt"}
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'«(]?[A-ZÀ-Ý0-9])")


def normalize(text: str, charset: str | None = None) -> str:
    """Collapse whitespace and, given a charset, transliterate or drop characters outside it."""
    text = re.sub(r"\s+", " ", text.replace("’", "'").replace("“", '"').replace("”", '"')).strip()
    if charset is None:
        return text
    allowed = set(charset) | {" "}
    out = []
    for char in text:
        if char in allowed:
            out.append(char)
            continue
        ascii_form = unicodedata.normalize("NFKD", char).encode("ascii", "ignore").decode()
        out.append("".join(c for c in ascii_form if c in allowed))
    return re.sub(r" +", " ", "".join(out)).strip()


class Corpus:
    """Paragraphs read from UTF-8 text files; blank lines separate paragraphs.

    ``source`` is a path, a list of paths, or a built-in language code (``"en"`` or ``"fr"``).
    """

    def __init__(self, source="en", charset: str | None = None, min_paragraph_chars: int = 40):
        sources = [source] if isinstance(source, (str, Path)) else list(source)
        self.paragraphs: list[list[str]] = []
        for item in sources:
            path = BUILTIN_CORPORA.get(str(item), Path(item))
            for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
                block = normalize(block, charset)
                if len(block) >= min_paragraph_chars:
                    self.paragraphs.append(SENTENCE_END.split(block))
        if not self.paragraphs:
            raise ValueError(f"No paragraph of at least {min_paragraph_chars} characters in {sources}.")

    def passage(self, rng: random.Random, min_chars: int) -> str:
        """Consecutive sentences, starting at a random sentence, until ``min_chars`` is reached."""
        paragraph_index = rng.randrange(len(self.paragraphs))
        sentence_index = rng.randrange(len(self.paragraphs[paragraph_index]))
        sentences: list[str] = []
        while sum(len(s) + 1 for s in sentences) < min_chars:
            paragraph = self.paragraphs[paragraph_index]
            sentences.append(paragraph[sentence_index])
            sentence_index += 1
            if sentence_index == len(paragraph):
                paragraph_index, sentence_index = (paragraph_index + 1) % len(self.paragraphs), 0
        return " ".join(sentences)

    def sentence(self, rng: random.Random, max_chars: int = 10_000) -> str:
        candidates = [s for s in rng.choice(self.paragraphs) if len(s) <= max_chars]
        return rng.choice(candidates) if candidates else self.passage(rng, 1)[:max_chars].rsplit(" ", 1)[0]


def wrap(text: str, measure, max_width: float, rng: random.Random | None = None, hyphenate: float = 0.0) -> list[str]:
    """Greedy word wrap using real rendered widths; ``measure(text) -> pixels``.

    With probability ``hyphenate`` a long word that does not fit is split with a hyphen,
    as writers do at the end of a handwritten line.
    """
    lines: list[str] = []
    current = ""
    words = text.split()
    i = 0
    while i < len(words):
        word = words[i]
        candidate = f"{current} {word}" if current else word
        if measure(candidate) <= max_width:
            current, i = candidate, i + 1
            continue
        if current and rng and len(word) >= 7 and rng.random() < hyphenate:
            for cut in range(len(word) - 3, 2, -1):
                head = f"{current} {word[:cut]}-"
                if measure(head) <= max_width:
                    lines.append(head)
                    words[i] = word[cut:]
                    current = ""
                    break
            else:
                lines.append(current)
                current = ""
            continue
        if current:
            lines.append(current)
            current = ""
            continue
        # A single word wider than the line: split it on characters.
        cut = max(1, max(k for k in range(1, len(word) + 1) if measure(word[:k]) <= max_width or k == 1))
        lines.append(word[:cut])
        words[i] = word[cut:]
        if not words[i]:
            i += 1
    if current:
        lines.append(current)
    return lines
