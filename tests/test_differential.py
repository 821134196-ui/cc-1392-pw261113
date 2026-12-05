"""Randomised differential test: the store must match an in-memory bytearray.

The reference model has no notion of chunks or segments, so a mismatch pinpoints
a placement or truncation bug.  After every batch the store is reopened, which
also exercises recovery against a real index log.
"""

from __future__ import annotations

import random

from sparsefile import SparseFile
from tests.runner import case, parametrize, reference

GRANS = ["block", "segment"]


def _verify_against(f, buf):
    assert f.size == len(buf), (f.size, len(buf))
    got = f.read(0, f.size)
    assert got == bytes(buf), "content mismatch"
    assert f.verify().ok


@parametrize("gran", GRANS)
@parametrize("seed", [1, 2, 3, 4])
def test_random_ops_match_reference(make_file, tmp_path, gran, seed):
    rng = random.Random(seed)
    f = make_file(granularity=gran, name=f"r{seed}")
    buf = bytearray()
    path = f.path
    for step in range(120):
        kind = rng.choices(
            ["write", "append", "truncate", "shrink", "grow", "verify"],
            weights=[6, 2, 3, 2, 1, 1])[0]
        if kind in ("write", "append"):
            n = rng.choice([1, 2, 7, 100, 4095, 4096, 4097, 9000])
            data = bytes(rng.randrange(256) for _ in range(n))
            if kind == "append" or not buf:
                off = len(buf)
            else:
                off = rng.randrange(len(buf) + 1)
            f.write(off, data)
            end = off + n
            if off > len(buf):
                buf.extend(b"\x00" * (off - len(buf)))
            if end > len(buf):
                buf.extend(b"\x00" * (end - len(buf)))
            buf[off:end] = data
        elif kind == "truncate":
            size = rng.randrange(0, max(1, len(buf)) + 5000)
            f.truncate(size)
            if size <= len(buf):
                del buf[size:]
            else:
                buf.extend(b"\x00" * (size - len(buf)))
        elif kind == "shrink" and buf:
            size = rng.randrange(0, len(buf))
            f.truncate(size)
            del buf[size:]
        elif kind == "grow":
            size = len(buf) + rng.randrange(1, 9000)
            f.truncate(size)
            buf.extend(b"\x00" * (size - len(buf)))
        _verify_against(f, buf)

    # Reopen and re-check: recovery must reproduce the same logical file.
    f.close()
    g = SparseFile.open(path)
    try:
        _verify_against(g, buf)
    finally:
        g.close()


@parametrize("gran", GRANS)
def test_overwrite_within_single_unit_keeps_neighbours(make_file, gran):
    f = make_file(granularity=gran)
    rng = random.Random(99)
    original = bytes(rng.randrange(256) for _ in range(64 * 1024))
    f.write(0, original)
    expected = bytearray(original)
    for _ in range(200):
        off = rng.randrange(len(original) - 32)
        n = rng.randrange(1, 32)
        data = bytes(rng.randrange(256) for _ in range(n))
        f.write(off, data)
        expected[off:off + n] = data
    assert f.read(0, len(original)) == bytes(expected)
    assert f.verify().ok
