import json
import random
import re

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pilot.synthesis import Line, Page, Word, create, export_pages, page_examples, write_dataset
from pilot.synthesis.degrade import degrade, rotate
from pilot.synthesis.fonts import load_font
from pilot.synthesis.render import render_line
from pilot.synthesis.text import Corpus, normalize, wrap

NO_FONTS = {
    "handwriting": {"handwriting_fonts": "missing", "printed_fonts": "missing"},
    "letter": {"handwriting_fonts": "missing", "printed_fonts": "missing"},
    "receipt": {"fonts": "missing"},
}
EFFECTS = {"rotate": {"p": 1, "degrees": 3}, "paper": {}, "ink": {}, "blur": {"radius": 0.5}, "noise": {}, "jpeg": {}}
BOXES = re.compile(r"^(<x_\d+><y_\d+>[^<]+<x_\d+><y_\d+>)(<sep/><x_\d+><y_\d+>[^<]+<x_\d+><y_\d+>)*$")


@pytest.mark.parametrize("name", sorted(NO_FONTS))
def test_generators_are_deterministic_and_boxes_stay_in_the_image(name):
    generator = create(name, **NO_FONTS[name], effects=EFFECTS)
    first, second = generator(random.Random(7)), generator(random.Random(7))
    assert first.lines and [line.text for line in first.lines] == [line.text for line in second.lines]
    assert np.array_equal(np.asarray(first.image), np.asarray(second.image))
    width, height = first.image.size
    for line in first.lines:
        x1, y1, x2, y2 = line.box
        assert 0 <= x1 < x2 < width and 0 <= y1 < y2 < height
        assert line.text == " ".join(word.text for word in line.words)
    target = dict(page_examples(first, ["ocr_with_boxes"], 10, random.Random(0)))["<ocr_with_boxes>"]
    assert BOXES.match(target)


def test_receipt_totals_are_consistent():
    page = create("receipt", **NO_FONTS["receipt"])(random.Random(3))
    texts = [line.text for line in page.lines]
    assert page.fields["company"] == texts[0] and page.fields["date"] in " ".join(texts)
    assert page.fields["total"] in texts


def test_rendered_word_boxes_are_tight_on_ink():
    line = render_line("tight boxes", load_font(None, 40), slant=0.3, rng=random.Random(0))
    alpha = np.asarray(line.image.getchannel("A")) > 0
    for word in line.words:
        x1, y1, x2, y2 = word.box
        assert alpha[y1:y2, x1:x2].any()
    ys, xs = np.nonzero(alpha)
    assert line.box == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def test_rotation_moves_boxes_with_the_ink():
    image = Image.new("RGB", (300, 200), "white")
    ImageDraw.Draw(image).rectangle((100, 60, 220, 90), fill="black")
    page = Page(image, [Line("block", (100, 60, 221, 91), [Word("block", (100, 60, 221, 91))])])
    rotate(page, random.Random(1), degrees=10)
    ys, xs = np.nonzero(np.asarray(page.image.convert("L")) < 128)
    x1, y1, x2, y2 = page.lines[0].box
    assert x1 <= xs.min() + 1 and y1 <= ys.min() + 1 and x2 >= xs.max() - 1 and y2 >= ys.max() - 1
    assert (x2 - x1) * (y2 - y1) < 1.6 * (np.ptp(xs) + 1) * (np.ptp(ys) + 1)


def test_unknown_effect_is_rejected():
    page = Page(Image.new("RGB", (10, 10)), [])
    with pytest.raises(ValueError, match="Unknown effect"):
        degrade(page, {"sparkles": {}}, random.Random(0))


def test_wrap_respects_width_and_keeps_words():
    text = "a reasonably long sentence that has to be wrapped over several lines of text"
    lines = wrap(text, lambda s: 10 * len(s), 200, random.Random(0), hyphenate=0.0)
    assert all(10 * len(line) <= 200 for line in lines)
    assert " ".join(lines) == text


def test_corpus_and_normalization():
    corpus = Corpus("fr", charset="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,'")
    passage = corpus.passage(random.Random(0), 300)
    assert len(passage) >= 300 and "é" not in passage
    assert normalize("Hôtel  “été”", "Hotelte\"") == 'Hotel "ete"'


def test_task_targets():
    words = [Word("Total", (10, 20, 60, 40)), Word("25.00", (70, 20, 120, 40))]
    page = Page(Image.new("RGB", (200, 100)), [
        Line("Total 25.00", (10, 20, 120, 40), words),
        Line("Total due", (10, 50, 100, 70), [Word("Total", (10, 50, 60, 70)), Word("due", (65, 50, 100, 70))]),
    ])
    examples = dict(page_examples(page, ["ocr", "ocr_with_boxes"], 10, random.Random(0)))
    assert examples["<ocr>"] == "Total 25.00<sep/>Total due"
    assert examples["<ocr_with_boxes>"] == "<x_1><y_2>Total 25.00<x_12><y_4><sep/><x_1><y_5>Total due<x_10><y_7>"
    prompt, target = page_examples(page, ["find_it"], 10, random.Random(0))[0]
    if prompt == "<find_it> Total":
        assert target == "<x_1><y_2><x_6><y_4><x_1><y_5><x_6><y_7>"
    prompt, target = page_examples(page, ["ocr_on_box"], 10, random.Random(0))[0]
    assert prompt.startswith("<ocr_on_box> <x_1>") and target in examples["<ocr>"]
    big = Page(page.image, [Line("far", (0, 0, 6000, 10), [Word("far", (0, 0, 6000, 10))])])
    with pytest.raises(ValueError, match="exceeds"):
        page_examples(big, ["ocr_with_boxes"], 10, random.Random(0))


def test_write_and_export_dataset(tmp_path):
    summary = write_dataset(tmp_path / "set", "receipt", NO_FONTS["receipt"], count=4,
                            tasks=["ocr", "ocr_with_boxes"], valid_fraction=0.25, preview=2)
    assert summary["train_records"] == 6 and summary["valid_records"] == 2
    train = [json.loads(line) for line in (tmp_path / "set" / "train.jsonl").read_text().splitlines()]
    valid = [json.loads(line) for line in (tmp_path / "set" / "valid.jsonl").read_text().splitlines()]
    assert not {r["image"] for r in train} & {r["image"] for r in valid}
    assert all((tmp_path / "set" / r["image"]).is_file() and "fields" in r for r in train)
    assert (tmp_path / "set" / "preview.jpg").is_file()

    again = write_dataset(tmp_path / "again", "receipt", NO_FONTS["receipt"], count=4,
                          tasks=["ocr", "ocr_with_boxes"], valid_fraction=0.25, preview=0, workers=2)
    assert again["train_records"] == 6
    assert (tmp_path / "again" / "train.jsonl").read_text() == (tmp_path / "set" / "train.jsonl").read_text()

    (tmp_path / "set" / "train.jsonl").unlink()
    exported = export_pages(tmp_path / "set" / "pages.jsonl", ["ocr_with_boxes"])
    assert exported == {"pages": 4, "skipped": 0, "train_records": 4, "valid_records": 0}


def test_target_check_rejects_unknown_tokens_and_long_targets(tokenizer, tmp_path):
    from pilot.synthesis.dataset import TargetCheck, generate_page

    tokenizer.save_pretrained(tmp_path)
    check = TargetCheck(tmp_path, max_length=6)
    assert check([("<ocr>", "hello world")])
    assert not check([("<ocr>", "hello unknownword")])
    assert not check([("<ocr>", "hello world hello world")])
    generator = create("receipt", **NO_FONTS["receipt"])
    with pytest.raises(RuntimeError, match="valid page"):
        generate_page(generator, 0, 0, 10, ["ocr"], check=lambda examples: False)
