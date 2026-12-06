"""Synthetic document generation for PILOT pretraining and fine-tuning.

>>> import random
>>> from pilot.synthesis import create
>>> page = create("receipt")(random.Random(0))
>>> page.lines[0].text, page.lines[0].box  # doctest: +SKIP
"""
from .dataset import export_pages, write_dataset
from .generators import GENERATORS, Generator, create, register
from .page import TASKS, Line, Page, Word, page_examples

__all__ = ["GENERATORS", "Generator", "Line", "Page", "TASKS", "Word", "create", "export_pages", "page_examples", "register", "write_dataset"]
