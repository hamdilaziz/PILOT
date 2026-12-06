"""Page generators. Importing this package registers every built-in generator."""
from .base import GENERATORS, Generator, create, register
from . import handwriting, letter, receipt  # noqa: F401  (registration side effect)

__all__ = ["GENERATORS", "Generator", "create", "register"]
