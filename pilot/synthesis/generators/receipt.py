"""Printed shop receipts in the style of SROIE, composed procedurally.

Every receipt is built from scratch: a fictional shop, a basket of items with consistent totals,
tax and change, then typeset in a monospaced font. Each annotated region is a text segment
(a line is split into its left and right parts when both exist), and the key fields
``company``, ``date``, ``address`` and ``total`` are returned with the page.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from .. import vocab
from ..fonts import FontPool, load_font
from ..page import Line, Page
from ..render import render_line
from ..text import wrap
from .base import BaseOptions, Generator, between, register


@dataclass
class Segment:
    text: str
    align: str = "left"  # left, center or right
    block: str = "body"


@dataclass
class Rule:
    char: str = "-"


Row = list  # list[Segment] | Rule


def _money(value: float) -> str:
    return f"{value:,.2f}" if value >= 1000 else f"{value:.2f}"


def _round_to_5_cents(value: float) -> float:
    return round(round(value * 20) / 20, 2)


def _digits(rng: random.Random, count: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(count))


def shop(rng: random.Random) -> dict:
    words = rng.sample(vocab.MY_STORE_WORDS, rng.randint(1, 2))
    kind = rng.choice(vocab.MY_STORE_TYPES)
    name = f"{' '.join(words)} {kind} {rng.choice(vocab.MY_COMPANY_SUFFIXES)}"
    code, city, state = rng.choice(vocab.MY_PLACES)
    street = rng.choice(vocab.MY_STREET_WORDS)
    address = [
        rng.choice([f"NO. {rng.randint(1, 120)}, ", f"LOT {rng.randint(100, 9999)}, ", f"{rng.randint(1, 80)}-G, "])
        + f"JALAN {street} {rng.randint(1, 12)}" + rng.choice(["", f"/{rng.randint(1, 9)}"]) + ",",
        rng.choice([f"TAMAN {rng.choice(vocab.MY_STREET_WORDS)},", f"SEKSYEN {rng.randint(1, 30)},",
                    f"KAWASAN PERINDUSTRIAN {rng.choice(vocab.MY_STREET_WORDS)},", ""]),
        f"{code} {city}, {state}.",
    ]
    return {
        "name": name,
        "kind": vocab.RECEIPT_STORE_KIND.get(kind, "grocery"),
        "registration": rng.choice([f"({_digits(rng, rng.randint(5, 7))}-{rng.choice('ADHKMPTUVWX')})",
                                    f"CO-REG: {_digits(rng, 6)}-{rng.choice('AKMPTUVWX')}",
                                    f"COMPANY NO. {_digits(rng, 6)}-{rng.choice('AKMPTUVWX')}"]),
        "address": [line for line in address if line],
        "phone": f"TEL: 0{rng.randint(3, 9)}-{_digits(rng, 4)} {_digits(rng, 4)}",
        "gst": rng.choice(["GST REG NO: ", "GST ID NO: ", "GST NO : "]) + _digits(rng, 12),
    }


@dataclass
class ReceiptOptions(BaseOptions):
    fonts: str | list = "fonts/receipt"
    width: list = field(default_factory=lambda: [460, 720])
    font_size: list = field(default_factory=lambda: [17, 25])
    line_spacing: list = field(default_factory=lambda: [1.2, 1.6])
    margin: list = field(default_factory=lambda: [0.03, 0.08])
    items: list = field(default_factory=lambda: [1, 10])
    tax_rate: float = 0.06
    currency: str = "RM"


@register("receipt")
class ReceiptGenerator(Generator):
    """A thermal-printed shop receipt with header, items, totals and footer."""

    Options = ReceiptOptions

    def __init__(self, options: ReceiptOptions):
        super().__init__(options)
        self.fonts = FontPool(options.fonts)

    def content(self, rng: random.Random, columns: int) -> tuple[list[Row], dict]:
        o = self.options
        store = shop(rng)
        rows: list[Row] = []

        def centered(text, block="header"):
            for part in wrap(text, len, columns):
                rows.append([Segment(part, "center", block)])

        def pair(left, right="", block="body"):
            if not right:
                rows.append([Segment(left, "left", block)])
            elif len(left) + len(right) + 1 <= columns:
                rows.append([Segment(left, "left", block), Segment(right, "right", block)])
            else:
                rows.append([Segment(left, "left", block)])
                rows.append([Segment(right, "right", block)])

        centered(store["name"], "company")
        if rng.random() < 0.8:
            centered(store["registration"])
        for line in store["address"]:
            centered(line, "address")
        if rng.random() < 0.8:
            centered(store["phone"])
        taxed = rng.random() < 0.8
        if taxed:
            centered(store["gst"])
        rows.append(Rule(rng.choice("-=*")))
        centered(rng.choice(vocab.MY_RECEIPT_TITLES), "title")

        day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2015, 2019)
        date = rng.choice([f"{day:02d}/{month:02d}/{year}", f"{day:02d}-{month:02d}-{year}",
                           f"{year}-{month:02d}-{day:02d}", f"{day:02d}/{month:02d}/{year % 100:02d}"])
        time = f"{rng.randint(8, 22):02d}:{rng.randint(0, 59):02d}" + (f":{rng.randint(0, 59):02d}" if rng.random() < 0.5 else "")
        number = rng.choice(["CS", "INV", "OR", "TX", ""]) + _digits(rng, rng.randint(5, 9))
        pair(f"{rng.choice(['INVOICE NO', 'RECEIPT #', 'BILL NO', 'DOC NO'])}: {number}", block="meta")
        pair(f"DATE: {date}", f"TIME: {time}", "meta")
        if rng.random() < 0.6:
            counter = f"COUNTER: {rng.randint(1, 9)}" if rng.random() < 0.5 else ""
            pair(f"CASHIER: {rng.choice(vocab.MY_CASHIERS)}", counter, "meta")
        rows.append(Rule(rng.choice("-=")))

        catalog = vocab.RECEIPT_ITEMS[store["kind"]]
        subtotal, quantity_total = 0.0, 0
        style = rng.choice(["two_rows", "one_row"])
        for name, low, high in rng.sample(catalog, min(len(catalog), int(between(rng, o.items)))):
            quantity = rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 10])
            price = round(rng.uniform(low, high), 1) + rng.choice([0.0, 0.05, 0.09])
            amount = round(price * quantity, 2)
            subtotal += amount
            quantity_total += quantity
            code = f" {rng.choice(['SR', 'ZR', 'S', 'T'])}" if taxed and rng.random() < 0.6 else ""
            if style == "two_rows":
                rows.append([Segment(name, "left", "item")])
                pair(f"{quantity} X {price:.2f}", f"{_money(amount)}{code}", "item")
            else:
                pair(f"{quantity} {name}", f"{_money(amount)}{code}", "item")
        rows.append(Rule(rng.choice("-=")))

        tax = round(subtotal * o.tax_rate, 2) if taxed else 0.0
        gross = subtotal + tax
        total = _round_to_5_cents(gross)
        if rng.random() < 0.5:
            pair("TOTAL QTY:", str(quantity_total), "totals")
        pair("SUB TOTAL", _money(subtotal), "totals")
        if taxed:
            pair(f"GST {round(o.tax_rate * 100)}%", _money(tax), "totals")
        if abs(total - gross) > 0.001:
            pair("ROUNDING ADJ", f"{total - gross:.2f}", "totals")
        total_label = rng.choice(["TOTAL", f"TOTAL ({o.currency})", "TOTAL INCL. GST", "GRAND TOTAL", "NET TOTAL"])
        total_text = _money(total) if rng.random() < 0.6 else f"{o.currency} {_money(total)}"
        pair(total_label, total_text, "total")
        note = rng.choice([1, 10, 50, 100])
        cash = max(total, -(-total // note) * note)
        if rng.random() < 0.7:
            pair("CASH", _money(cash), "totals")
            pair("CHANGE", _money(cash - total), "totals")
        if taxed and rng.random() < 0.5:
            rows.append(Rule("-"))
            pair("GST SUMMARY", f"AMOUNT({o.currency})  TAX({o.currency})", "tax")
            pair(f"SR @ {round(o.tax_rate * 100)}%", f"{_money(subtotal)}  {_money(tax)}", "tax")
        rows.append(Rule(rng.choice("-=*")))
        for footer in rng.sample(vocab.MY_FOOTERS, rng.randint(1, 2)):
            centered(footer, "footer")

        fields = {
            "company": store["name"], "date": date, "address": " ".join(store["address"]),
            "total": total_text.replace(f"{o.currency} ", ""),
        }
        return rows, fields

    def compose(self, rng: random.Random) -> Page:
        o = self.options
        font_path = self.fonts.sample(rng)
        size = int(between(rng, o.font_size))
        font = load_font(font_path, size)
        width = int(between(rng, o.width))
        margin = int(width * between(rng, o.margin))
        char_width = font.getlength("0")
        columns = max(20, int((width - 2 * margin) // char_width))
        rows, fields = self.content(rng, columns)

        step = size * between(rng, o.line_spacing)
        height = int(2 * margin + step * (len(rows) + 1))
        paper = tuple(rng.randint(236, 255) for _ in range(3))
        ink = (rng.randint(0, 60),) * 3
        canvas = Image.new("RGB", (width, height), paper)
        draw = ImageDraw.Draw(canvas)
        lines: list[Line] = []
        y = margin
        for row in rows:
            if isinstance(row, Rule):
                draw.text((margin, y), row.char * columns, font=font, fill=ink)
            else:
                for segment in row:
                    rendered = render_line(segment.text, font, ink, rng)
                    pad = rendered.box[0]
                    if segment.align == "left":
                        x = margin - pad
                    elif segment.align == "right":
                        x = width - margin - rendered.box[2]
                    else:
                        x = (width - rendered.box[2] - pad) // 2
                    lines.append(rendered.place(canvas, max(0, x), int(y), segment.block))
            y += step
        return Page(canvas, lines, fields)
