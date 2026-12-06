"""Generate synthetic training data for PILOT.

Examples::

    python synthesize.py --list
    python synthesize.py iam --count 1000 --output data/synthetic/iam
    python synthesize.py sroie -n 5000 -o data/synthetic/sroie --workers 8 --valid-fraction 0.02
    python synthesize.py rimes -n 50 --tasks ocr ocr_with_boxes ocr_on_box --set body_lines=[2,6]
    python synthesize.py --from-pages data/synthetic/synthdog/pages.jsonl --tasks ocr ocr_with_boxes

A preset is a name from configs/synthesis/ or a path to a JSON file of the same shape.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilot.synthesis import GENERATORS, TASKS, export_pages, write_dataset

ROOT = Path(__file__).resolve().parent
PRESETS = ROOT / "configs" / "synthesis"


def load_preset(name: str) -> dict:
    path = Path(name)
    if not path.suffix:
        path = PRESETS / f"{name}.json"
    if not path.is_file():
        raise SystemExit(f"Preset {name!r} not found. Available: {', '.join(p.stem for p in sorted(PRESETS.glob('*.json')))}.")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_override(text: str) -> tuple[str, object]:
    key, _, value = text.partition("=")
    if not key or not _:
        raise argparse.ArgumentTypeError(f"Expected key=value, got {text!r}.")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("preset", nargs="?", help="Preset name (iam, rimes, sroie) or path to a preset JSON.")
    parser.add_argument("-n", "--count", type=int, default=100, help="Number of pages to generate.")
    parser.add_argument("-o", "--output", type=Path, help="Output directory (default: data/synthetic/<preset>).")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, help="Tasks to write for every page.")
    parser.add_argument("--seed", type=int, default=0, help="Base seed; page i is reproducible from (seed, i).")
    parser.add_argument("--workers", type=int, default=0, help="Worker processes (0: run in this process).")
    parser.add_argument("--valid-fraction", type=float, default=0.0, help="Fraction of pages kept for validation.")
    parser.add_argument("--preview", type=int, default=4, help="Pages drawn with boxes in preview.jpg (0: none).")
    parser.add_argument("--set", dest="overrides", action="append", type=parse_override, default=[],
                        metavar="KEY=VALUE", help="Override a generator option; VALUE is parsed as JSON when possible.")
    parser.add_argument("--from-pages", type=Path, metavar="PAGES_JSONL",
                        help="Only write training records for pages annotated elsewhere (e.g. SynthDoG).")
    parser.add_argument("--coord-bin-size", type=int, help="Pixels per coordinate token (default: preset or 10).")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "checkpoints" / "tokenizer",
                        help="Regenerate pages whose targets have unknown tokens (skipped if the folder is missing).")
    parser.add_argument("--max-length", type=int,
                        help="Regenerate pages with more tokens than this (default: preset max_length).")
    parser.add_argument("--list", action="store_true", help="List presets and generators, then exit.")
    args = parser.parse_args()

    if args.from_pages:
        summary = export_pages(args.from_pages, args.tasks or ["ocr_with_boxes"], args.coord_bin_size or 10,
                               args.seed, args.valid_fraction)
        print(f"{summary['pages']} pages ({summary['skipped']} skipped): {summary['train_records']} training and "
              f"{summary['valid_records']} validation records in {args.from_pages.parent}")
        return

    if args.list or not args.preset:
        for path in sorted(PRESETS.glob("*.json")):
            preset = json.loads(path.read_text(encoding="utf-8"))
            print(f"{path.stem:<8} {preset['generator']:<12} {preset.get('description', '')}")
        print(f"\nGenerators: {', '.join(sorted(GENERATORS))}")
        return

    preset = load_preset(args.preset)
    if not args.tokenizer.is_dir():
        print(f"No tokenizer in {args.tokenizer}: targets are not checked against the vocabulary.")
    options = {**preset.get("options", {}), **dict(args.overrides)}
    output = args.output or ROOT / "data" / "synthetic" / Path(args.preset).stem
    summary = write_dataset(
        output,
        generator=preset["generator"],
        options=options,
        count=args.count,
        tasks=args.tasks or preset.get("tasks", ["ocr_with_boxes"]),
        coord_bin_size=args.coord_bin_size or preset.get("coord_bin_size", 10),
        seed=args.seed,
        valid_fraction=args.valid_fraction,
        workers=args.workers,
        image_format=preset.get("image_format", "png"),
        preview=args.preview,
        tokenizer=args.tokenizer if args.tokenizer.is_dir() else None,
        max_length=args.max_length or preset.get("max_length"),
    )
    print(f"Wrote {summary['train_records']} training and {summary['valid_records']} validation records to {output}")


if __name__ == "__main__":
    main()
