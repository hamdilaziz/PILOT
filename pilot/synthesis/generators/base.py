from __future__ import annotations

import random
from dataclasses import dataclass, field, fields

from ..degrade import degrade
from ..page import Page

GENERATORS: dict[str, type["Generator"]] = {}


def register(name: str):
    def decorator(cls):
        cls.name = name
        GENERATORS[name] = cls
        return cls
    return decorator


def create(name: str, **options) -> "Generator":
    if name not in GENERATORS:
        raise ValueError(f"Unknown generator {name!r}; available: {', '.join(sorted(GENERATORS))}.")
    cls = GENERATORS[name]
    known = {f.name for f in fields(cls.Options)}
    unknown = set(options) - known
    if unknown:
        raise ValueError(f"Unknown {name} options: {', '.join(sorted(unknown))}. Known: {', '.join(sorted(known))}.")
    return cls(cls.Options(**options))


def between(rng: random.Random, value):
    """Sample an int or float from ``[low, high]``; return scalars unchanged."""
    if not isinstance(value, (list, tuple)):
        return value
    low, high = value
    return rng.randint(low, high) if isinstance(low, int) and isinstance(high, int) else rng.uniform(low, high)


@dataclass
class BaseOptions:
    effects: dict = field(default_factory=dict)


class Generator:
    """Turns a seeded random generator into a degraded synthetic :class:`Page`."""

    name = "base"
    Options = BaseOptions

    def __init__(self, options: BaseOptions):
        self.options = options

    def compose(self, rng: random.Random) -> Page:
        raise NotImplementedError

    def __call__(self, rng: random.Random) -> Page:
        return degrade(self.compose(rng), self.options.effects, rng)


def place_block(canvas, rendered, x: int, y: int, step: float, rng: random.Random,
                block: str = "body", indent_jitter: int = 0, first_indent: int = 0):
    """Stack rendered lines top to bottom from ``(x, y)``; return the placed lines and the next free y."""
    lines = []
    for i, line in enumerate(rendered):
        left = x + (first_indent if i == 0 else 0) + (rng.randint(-indent_jitter, indent_jitter) if indent_jitter else 0)
        top = round(y + i * step)
        lines.append(line.place(canvas, max(0, left), top, block))
    bottom = max((line.box[3] for line in lines), default=y)
    return lines, bottom
