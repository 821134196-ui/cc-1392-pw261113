"""Crash injection: kill a real writer subprocess mid-transaction.

The half-write is produced by ``os._exit`` from a forked child after the
payload hits the file but before the index record does -- the exact window
a power loss creates.  The parent then reopens the store on the same files.
"""

from __future__ import annotations

import multiprocessing as mp

from sparsefile import SparseFile
from tests.runner import case, parametrize

GRANS = ["block", "segment"]


def _child_crash(path):
    f = SparseFile.open(path, writable=True)
    f._crash_after_data = True
    f.append(b"LOST" * 2048)      # 8 KiB payload, never committed
    raise AssertionError("child should have exited inside write")


@parametrize("gran", GRANS)
def test_kill_between_payload_and_index(make_file, gran):
    f = make_file(granularity=gran)
    f.write(0, b"committed" * 1000)     # 9 KiB
    f.sync()
    path = f.path
    expected = f.read(0, f.size)
    size = f.size
    f.close()

    ctx = mp.get_context("fork")
    p = ctx.Process(target=_child_crash, args=(path,))
    p.start()
    p.join(30)
    assert not p.is_alive()
    assert p.exitcode == 17, f"child should die in the window, got {p.exitcode}"

    g = SparseFile.open(path, writable=True)
    try:
        assert g.size == size, "uncommitted append must not be visible"
        assert g.read(0, size) == expected
        assert g.verify().ok
        # and the file is still writable afterwards
        g.append(b"after recovery")
        assert g.read(size, 14) == b"after recovery"
        assert g.verify().ok
    finally:
        g.close()


@parametrize("gran", GRANS)
def test_crash_mid_overwrite_keeps_old_bytes(make_file, gran):
    """An overwrite's payload is new bytes; a crash must leave the old unit whole."""
    f = make_file(granularity=gran)
    base = bytes(range(256)) * 40        # 10 KiB
    f.write(0, base)
    f.sync()
    path = f.path
    size = f.size
    f.close()

    ctx = mp.get_context("fork")

    def child(path):
        g = SparseFile.open(path, writable=True)
        g._crash_after_data = True
        g.write(3000, b"\xEE" * 700)     # straddles unit boundaries
        raise AssertionError("child should have exited")

    p = ctx.Process(target=child, args=(path,))
    p.start()
    p.join(30)
    assert not p.is_alive()
    assert p.exitcode == 17

    h = SparseFile.open(path)
    try:
        assert h.size == size
        assert h.read(0, size) == base, "old bytes must survive a torn overwrite"
        assert h.verify().ok
    finally:
        h.close()


def test_repeated_kill_cycles_converge(make_file):
    """Kill a writer in every window repeatedly; the file stays readable."""
    f = make_file(granularity="segment")
    path = f.path
    f.write(0, b"seed")
    f.sync()
    f.close()

    ctx = mp.get_context("fork")
    committed = b"seed"

    for cycle in range(6):
        offset = len(committed)

        def child(path, offset=offset):
            g = SparseFile.open(path, writable=True)
            g._crash_after_data = True
            g.write(offset, bytes([cycle]) * 5000)
            raise AssertionError("child should have exited")

        p = ctx.Process(target=child, args=(path,))
        p.start()
        p.join(30)
        assert p.exitcode == 17

        g = SparseFile.open(path)
        try:
            assert g.read(0, g.size) == committed
            assert g.verify().ok
        finally:
            g.close()

        # Now a normal writer commits one more chunk, proving recovery allows
        # the file to move forward again.
        g = SparseFile.open(path, writable=True)
        try:
            g.append(b"next")
            committed += b"next"
            assert g.read(0, g.size) == committed
        finally:
            g.close()
    assert committed.startswith(b"seed")


def test_crash_after_payload_when_file_had_holes(make_file):
    f = make_file(granularity="block", fill=0x33)
    f.write(5 * 4096, b"end")
    f.sync()
    path = f.path
    f.close()
    expected = b"\x33" * (5 * 4096) + b"end"

    ctx = mp.get_context("fork")

    def child(path):
        g = SparseFile.open(path, writable=True)
        g._crash_after_data = True
        g.write(0, b"new" * 1000)
        raise AssertionError

    p = ctx.Process(target=child, args=(path,))
    p.start()
    p.join(30)
    assert p.exitcode == 17

    h = SparseFile.open(path)
    try:
        assert h.read(0, h.size) == expected
        assert h.verify().ok
    finally:
        h.close()
