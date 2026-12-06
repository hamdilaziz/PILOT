# Synthetic training data

Synthetic pages give PILOT unlimited, exactly annotated examples of text with its layout.
The paper's experiments used synthetic pages imitating IAM, RIMES and SROIE, together with
SynthDoG pages. This page explains how to generate such data with `synthesize.py`.

> The generators released here follow the same principles but are not bit-for-bit the ones used
> to train the released checkpoints, so generated samples differ from those of the experiments.

<img src="../assets/readme/synthetic-gallery.png" alt="Generated pages with their line boxes: an IAM-style handwritten paragraph, a RIMES-style French letter, a SROIE-style receipt and a SynthDoG page." width="100%">

| Preset | Imitates | Generator | Content |
| --- | --- | --- | --- |
| `iam` | IAM handwritten paragraphs | `handwriting` | English passages, handwriting fonts with slant and baseline jitter, cropped below the last line |
| `rimes` | RIMES letters | `letter` | French correspondence: sender, recipient, date, subject, reference, opening, body, closing, attachments |
| `sroie` | SROIE receipts | `receipt` | Thermal receipts with consistent items, tax, rounding, cash and change, plus the four SROIE key fields |
| SynthDoG | Varied layouts | [third_party/synthdog](../third_party/synthdog/README.md) | Multi-column pages on photographic backgrounds, from Donut's generator with box export |

## Quickstart

```bash
pip install -e ".[synthesis]"          # adds fontTools to check glyph coverage
python tools/download_fonts.py         # 35 open-licensed fonts into fonts/ (about 7 MB)
python synthesize.py --list
python synthesize.py sroie --count 2000 --workers 8 --valid-fraction 0.02
```

```text
data/synthetic/sroie/
  images/0000000.jpg ...
  train.jsonl          # records for train_pilot.py
  valid.jsonl
  pages.jsonl          # full annotations: line and word boxes, blocks, key fields
  preview.jpg          # first pages with their boxes, to check the output at a glance
  synthesis.json       # generator, options, seed and counts used
```

`configs/train_synthetic.json` trains on this folder; point its `train_manifest` and
`validation_manifest` elsewhere for other presets, and see the [training guide](training.md).

When `checkpoints/tokenizer` exists, every target is checked against it: a page with a character
the tokenizer does not know, or with more tokens than the preset's `max_length` (the decoder
capacity of the matching released checkpoint), is generated again from another seed. Use
`--tokenizer` and `--max-length` to check against another model. Without downloaded fonts, the generators
fall back to Pillow's built-in font, which is enough for a smoke test but not for training.

## One page, four tasks

Each generated page can supervise every PILOT prompt. Choose them with `--tasks`; each task adds
one record pointing to the same image.

```bash
python synthesize.py iam -n 1000 --tasks ocr ocr_with_boxes find_it ocr_on_box
```

| Task | Prompt | Target built from the page |
| --- | --- | --- |
| `ocr` | `<ocr>` | Lines in reading order, separated by `<sep/>` |
| `ocr_with_boxes` | `<ocr_with_boxes>` | `<x_i><y_j>text<x_k><y_l>` per line, separated by `<sep/>` |
| `find_it` | `<find_it> word` | Boxes of every occurrence of a word drawn from the page |
| `ocr_on_box` | `<ocr_on_box> <x_i><y_j><x_k><y_l>` | Text of 1 to 4 consecutive lines of one block inside that region |

Coordinates are pixel positions divided by `coord_bin_size` (10 by default, as in the released
configs). Coordinate tokens stop at 499, so a page cannot exceed 4,990 pixels at that bin size;
a page that would is regenerated with another seed.

Boxes come from the rendered ink rather than from font metrics, and every geometric degradation
(rotation, framing) transforms them with the image.

## Customize

Override any generator option from the command line; values are parsed as JSON:

```bash
python synthesize.py rimes -n 500 --set body_lines=[2,8] --set handwriting_probability=0.6
python synthesize.py iam -n 500 --set corpus=path/to/my_corpus.txt --set font_size=[24,36]
```

Or copy a preset from `configs/synthesis/` and pass its path:

```bash
python synthesize.py configs/synthesis/my_receipts.json -n 500
```

| Option | Generators | Meaning |
| --- | --- | --- |
| `corpus` | handwriting, letter | `"en"`, `"fr"` (small built-in samples) or paths to UTF-8 text files; blank lines separate paragraphs |
| `charset` | handwriting, letter | Characters allowed in the text; others are transliterated or dropped, and fonts that miss one are skipped |
| `handwriting_fonts`, `printed_fonts`, `handwriting_probability` | handwriting, letter | Font folders and the share of handwritten pages |
| `fonts` | receipt | Folder of (preferably monospaced) receipt fonts |
| `width`, `font_size`, `line_spacing`, `margin` | all | Page geometry, as `[min, max]` ranges |
| `lines`, `body_lines`, `paragraphs`, `items` | per generator | Amount of content |
| `slant`, `baseline_jitter`, `spacing_jitter` | handwriting, letter | Irregularity of the writing |
| `block_probability` | letter | Probability of each letter block |
| `tax_rate`, `currency` | receipt | Receipt arithmetic and labels |
| `effects` | all | Ordered degradations, each with a probability `p` |

Available effects: `rotate`, `paper`, `ink`, `streaks`, `shadow`, `backdrop`, `blur`, `noise`, `jpeg`.
See `pilot/synthesis/degrade.py` for their parameters.

The built-in corpora only hold a few thousand words, enough to try the generators. For training,
use a large text collection in the target language, for example a Wikipedia dump converted to
plain text, so that the decoder does not memorise a small vocabulary.

## Reproducibility

Page `i` depends only on `(--seed, i)` and the options, whatever the number of workers, so a dataset
can be regenerated or extended exactly. The split between `train.jsonl` and `valid.jsonl` is made
by page: all tasks of a page stay in the same split.

## Add a generator

A generator turns a seeded `random.Random` into a `Page`: an image and its lines, each with
words and boxes. Register it and it becomes available to `synthesize.py` and presets.

```python
import random
from dataclasses import dataclass

from PIL import Image

from pilot.synthesis import Page, register
from pilot.synthesis.fonts import load_font
from pilot.synthesis.generators.base import BaseOptions, Generator
from pilot.synthesis.render import render_line


@dataclass
class LabelOptions(BaseOptions):
    size: int = 40


@register("label")
class LabelGenerator(Generator):
    Options = LabelOptions

    def compose(self, rng: random.Random) -> Page:
        canvas = Image.new("RGB", (600, 120), "white")
        text = f"BATCH {rng.randint(1000, 9999)}"
        line = render_line(text, load_font(None, self.options.size), rng=rng).place(canvas, 20, 30)
        return Page(canvas, [line])
```

Effects configured in `effects` are applied after `compose`, and boxes are clipped to the image.

## Pages annotated elsewhere

`synthesize.py --from-pages` turns any `pages.jsonl` with the same schema into training records.
The vendored [SynthDoG](../third_party/synthdog/README.md) writes this format directly:

```bash
python synthesize.py --from-pages data/synthetic/synthdog/pages.jsonl --tasks ocr_with_boxes find_it
```

## Licenses

The fonts downloaded by `tools/download_fonts.py` are distributed under the SIL Open Font License
or Apache 2.0; their licenses are saved next to them. Names, companies and addresses in generated
documents are random combinations of common words. SynthDoG is © NAVER Corp., MIT license.
