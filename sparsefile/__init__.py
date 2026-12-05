"""sparsefile - persistent sparse files with block- or segment-granularity checksums.

Quick example::

    from sparsefile import SparseFile

    with SparseFile.create("data", chunk_size=4096, granularity="block") as f:
        f.write(0, b"x" * 10_000)      # materialises chunks 0 and 1
        f.truncate(3 * 4096)           # chunk 2 is a hole, reads as zeros
        assert f.read(2 * 4096, 4096) == b"\\x00" * 4096
"""

from .errors import (ChecksumError, IndexCorruptError, InvalidArgumentError,
                     OutOfRangeError, SparseFileError)
from .mapping import parse_granularity
from .store import BadUnit, SparseFile, VerifyReport

__all__ = [
    "SparseFile", "VerifyReport", "BadUnit", "parse_granularity",
    "SparseFileError", "OutOfRangeError", "InvalidArgumentError",
    "IndexCorruptError", "ChecksumError",
]
__version__ = "0.1.0"
