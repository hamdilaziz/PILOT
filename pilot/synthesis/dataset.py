"""Write generated pages as a PILOT training dataset (images + JSONL manifests)."""
from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from PIL import Image
from tqdm.auto import tqdm

from .generators import create
from .page import Line, Page, page_examples
from .preview import contact_sheet, draw_boxes

_worker = {}
MAX_ATTEMPTS = 20


def sample_seed(seed: int, index: int, attempt: int = 0) -> int:
    return (seed * 1_000_003 + index) * 101 + attempt


class TargetCheck:
    """Rejects examples the trainer would refuse: unknown tokens or more than ``max_length`` tokens."""

    def __init__(self, tokenizer_path, max_length: int | None = None):
        from ..tokenization import load_tokenizer

        self.tokenizer = load_tokenizer(tokenizer_path)
        self.max_length = max_length

    def __call__(self, examples) -> bool:
        for prompt, target in examples:
            ids = self.tokenizer.encode(prompt + target, add_special_tokens=False)
            if self.tokenizer.unk_token_id in ids:
                return False
            if self.max_length and len(ids) + 2 > self.max_length:
                return False
        return True


def generate_page(generator, seed: int, index: int, bin_size: int, tasks, check=None):
    """Generate page ``index`` deterministically.

    A page whose boxes exceed the coordinate tokens, or whose examples fail ``check``, is generated
    again from a derived seed.
    """
    for attempt in range(MAX_ATTEMPTS):
        rng = random.Random(sample_seed(seed, index, attempt))
        page = generator(rng)
        if not page.lines:
            continue
        try:
            examples = page_examples(page, tasks, bin_size, rng)
        except ValueError:
            continue
        if check is None or check(examples):
            return page, examples
    raise RuntimeError(f"Could not generate a valid page for index {index} in {MAX_ATTEMPTS} attempts.")


def _init(name, options, tokenizer=None, max_length=None):
    _worker["generator"] = create(name, **options)
    _worker["check"] = TargetCheck(tokenizer, max_length) if tokenizer else None


def _job(args):
    index, seed, bin_size, tasks, image_dir, image_format = args
    page, examples = generate_page(_worker["generator"], seed, index, bin_size, tasks, _worker["check"])
    filename = f"{index:07d}.{image_format}"
    save_options = {"quality": 92} if image_format == "jpg" else {}
    page.image.convert("RGB").save(Path(image_dir) / filename, **save_options)
    annotation = {
        "image": f"images/{filename}",
        "size": list(page.image.size),
        "lines": [asdict(line) for line in page.lines],
        "fields": page.fields,
    }
    return index, examples, annotation


def write_dataset(
    output_dir,
    generator: str,
    options: dict | None = None,
    count: int = 100,
    tasks=("ocr_with_boxes",),
    coord_bin_size: int = 10,
    seed: int = 0,
    valid_fraction: float = 0.0,
    workers: int = 0,
    image_format: str = "png",
    preview: int = 4,
    tokenizer=None,
    max_length: int | None = None,
) -> dict:
    """Generate ``count`` pages and write ``train.jsonl`` (and ``valid.jsonl``) under ``output_dir``.

    Every page gives one record per task, all pointing to the same image. Pages are split between
    training and validation by page, so a page and its tasks never appear in both. Full annotations
    (line and word boxes, block labels, key fields) are written to ``pages.jsonl`` for other uses.
    With ``tokenizer``, pages are regenerated until their examples have no unknown token and fit in
    ``max_length`` (prompt, target, BOS and EOS), as ``train_pilot.py`` requires.
    """
    output = Path(output_dir)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    options = options or {}
    n_valid = round(count * valid_fraction)
    jobs = [(i, seed, coord_bin_size, tuple(tasks), str(image_dir), image_format) for i in range(count)]

    results = []
    if workers and workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init,
                                 initargs=(generator, options, tokenizer, max_length)) as pool:
            for result in tqdm(pool.map(_job, jobs, chunksize=4), total=count, desc=f"Generate {generator}"):
                results.append(result)
    else:
        _init(generator, options, tokenizer, max_length)
        results = [_job(job) for job in tqdm(jobs, desc=f"Generate {generator}")]

    splits = {"train": [], "valid": []}
    with open(output / "pages.jsonl", "w", encoding="utf-8") as pages:
        for index, examples, annotation in results:
            split = "valid" if index >= count - n_valid else "train"
            pages.write(json.dumps({**annotation, "split": split}, ensure_ascii=False) + "\n")
            for prompt, target in examples:
                record = {"image": annotation["image"], "prompt": prompt, "target": target}
                if annotation["fields"]:
                    record["fields"] = annotation["fields"]
                splits[split].append(record)
    for split, records in splits.items():
        if records:
            with open(output / f"{split}.jsonl", "w", encoding="utf-8") as handle:
                handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)

    if preview:
        previews = []
        for _, _, annotation in results[:preview]:
            lines = [Line.from_dict(line) for line in annotation["lines"]]
            with Image.open(output / annotation["image"]) as image:
                previews.append(draw_boxes(Page(image.convert("RGB"), lines)))
        contact_sheet(previews).save(output / "preview.jpg", quality=90)

    summary = {
        "generator": generator, "pages": count, "tasks": list(tasks), "coord_bin_size": coord_bin_size,
        "seed": seed, "train_records": len(splits["train"]), "valid_records": len(splits["valid"]),
        "options": options,
    }
    (output / "synthesis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def export_pages(pages_file, tasks=("ocr_with_boxes",), coord_bin_size: int = 10, seed: int = 0,
                 valid_fraction: float = 0.0) -> dict:
    """Write ``train.jsonl``/``valid.jsonl`` next to an existing ``pages.jsonl``.

    Use it for pages annotated elsewhere, for example by the SynthDoG template in ``third_party/``.
    Image paths in ``pages.jsonl`` are relative to its directory. Pages whose boxes do not fit in the
    coordinate vocabulary are skipped and counted.
    """
    pages_file = Path(pages_file)
    rows = [json.loads(line) for line in pages_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_valid = round(len(rows) * valid_fraction)
    splits = {"train": [], "valid": []}
    skipped = 0
    for index, row in enumerate(rows):
        lines = [Line.from_dict(line) for line in row["lines"]]
        page = Page(None, lines, row.get("fields", {}))
        try:
            examples = page_examples(page, tasks, coord_bin_size, random.Random(sample_seed(seed, index)))
        except ValueError:
            skipped += 1
            continue
        split = "valid" if index >= len(rows) - n_valid else "train"
        for prompt, target in examples:
            record = {"image": row["image"], "prompt": prompt, "target": target}
            if page.fields:
                record["fields"] = page.fields
            splits[split].append(record)
    for split, records in splits.items():
        if records:
            with open(pages_file.parent / f"{split}.jsonl", "w", encoding="utf-8") as handle:
                handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    return {"pages": len(rows), "skipped": skipped,
            "train_records": len(splits["train"]), "valid_records": len(splits["valid"])}
