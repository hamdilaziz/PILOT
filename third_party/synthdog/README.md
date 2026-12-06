# SynthDoG with layout annotations

This directory contains **SynthDoG**, the synthetic document generator released with
[Donut](https://github.com/clovaai/donut) by NAVER Corp. under the [MIT license](LICENSE).
PILOT uses it to pretrain on varied page layouts with real background and paper textures.

The original generator only exports the page transcription. The copy here also exports,
for every page, its text lines with **line and word boxes** and the layout region of each line,
so that the pages can supervise `<ocr_with_boxes>`, `<find_it>` and `<ocr_on_box>`.

| File | Status |
| --- | --- |
| `elements/background.py`, `elements/paper.py`, `elements/__init__.py`, `layouts/` | Unchanged |
| `elements/textbox.py` | Breaks lines at word boundaries, transliterates to ASCII, can shrink the font, returns glyph positions |
| `elements/content.py` | Retries a layout with a smaller font when a word does not fit; returns lines with their glyphs and region |
| `elements/document.py` | Drops document-level geometric effects (elastic, perspective), which would move text away from its boxes |
| `template.py` | Saves `images/*.jpg` and one annotated record per page in `pages.jsonl` |
| `config_pilot.yaml` | Configuration used for PILOT |

## Generate pages

SynthDoG runs on [synthtiger](https://github.com/clovaai/synthtiger), whose dependencies are older than
PILOT's: use a separate environment.

```bash
python -m venv .venv-synthdog && source .venv-synthdog/bin/activate
pip install synthtiger unidecode "numpy<2" "pillow<10"
```

Get the background, paper and corpus resources from the Donut repository and the fonts from this one:

```bash
git clone --depth 1 https://github.com/clovaai/donut.git /tmp/donut
cp -r /tmp/donut/synthdog/resources third_party/synthdog/resources
python tools/download_fonts.py handwriting print
```

Then, from this directory:

```bash
cd third_party/synthdog
synthtiger -o ../../data/synthetic/synthdog -c 1000 -w 8 template.py SynthDoG config_pilot.yaml
```

Replace `resources/corpus/enwiki.txt` in the config with any UTF-8 text file to change the language.
synthtiger renders text with Pillow's complex-layout engine (libraqm). If text rendering fails with a
`libraqm` error, typically on Windows, run SynthDoG under Linux or WSL.

## Convert to PILOT records

Back in the PILOT environment, at the repository root:

```bash
python synthesize.py --from-pages data/synthetic/synthdog/pages.jsonl --tasks ocr ocr_with_boxes find_it ocr_on_box
```

This writes `train.jsonl` next to `pages.jsonl`, in the format read by `train_pilot.py`.
