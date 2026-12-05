"""Durability: torn index records, half-written payload, repeated truncation.

These tests operate on the real ``.idx`` and data files, not on tmpfs, and
corrupt them the way a power loss would: partially written payload, a record
with a bad CRC, a record cut mid-header, and truncated data.
"""

from __future__ import annotations

import os

from sparsefile import IndexCorruptError, SparseFile
from tests.runner import case, parametrize

GRANS = ["block", "segment"]


def _idx_size(path):
    return os.stat(path + ".idx").st_size


@parametrize("gran", GRANS)
def test_torn_index_record_is_discarded(make_file, gran):
    """A record appended but cut before its CRC covers it must not be applied."""
    f = make_file(granularity=gran)
    f.write(0, b"committed" * 100)
    f.sync()
    path = f.path
    committed = f.read(0, f.size)
    size_before = _idx_size(path)
    f.close()

    # Simulate a writer that died after appending a partial record.
    with open(path + ".idx", "ab") as idx:
        idx.write(b"SFLOG001" + b"\x00\x00\x00\x40" + b"\x00" * 12)

    g = SparseFile.open(path, writable=True)
    try:
        assert g.read(0, g.size) == committed
        assert g.verify().ok
        assert _idx_size(path) == size_before, "torn tail should be truncated away"
    finally:
        g.close()


@parametrize("gran", GRANS)
def test_crc_mismatch_record_is_discarded(make_file, gran):
    """A record whose payload is corrupt must stop replay at that record."""
    f = make_file(granularity=gran)
    f.write(0, b"base" * 1000)
    f.append(b"tail")
    f.sync()
    path = f.path
    size = f.size
    f.close()

    idx = path + ".idx"
    data = bytearray(open(idx, "rb").read())
    # Flip a payload byte in the last record (past its header + crc).
    data[-20] ^= 0xFF
    with open(idx, "wb") as fh:
        fh.write(bytes(data))

    g = SparseFile.open(path)
    try:
        assert g.size == size - 4, "the corrupt trailing write must be rolled back"
        assert g.read(0, 4 * 1000) == b"base" * 1000
        assert g.verify().ok
    finally:
        g.close()


@parametrize("gran", GRANS)
def test_half_written_payload_is_unreferenced(make_file, gran):
    """Payload written without its index record must never become visible."""
    f = make_file(granularity=gran)
    f.write(0, b"stable" * 500)
    f.sync()
    path = f.path
    size = f.size
    f.close()

    # Append 0xFF garbage past every live unit, exactly as a killed writer
    # would leave half-written payload.  Since the index never advanced, these
    # bytes are beyond the high-water mark and must be ignored.
    with open(path, "ab") as fh:
        fh.write(b"\xff" * 4096)

    g = SparseFile.open(path, writable=True)
    try:
        assert g.size == size
        assert g.read(0, size) == b"stable" * 500
        assert g.verify().ok
    finally:
        g.close()


@parametrize("gran", GRANS)
def test_half_written_payload_matching_record_offset(make_file, gran):
    """If the index *did* advance, a torn payload is reported, not silently zeroed."""
    f = make_file(granularity=gran)
    f.write(0, b"A" * 4096)
    f.close()
    path = f.path
    view_size = f.size

    # Overwrite the live unit's payload with a truncated/garbled copy on disk.
    g = SparseFile.open(path, writable=True)
    try:
        extents = list(g.units())
        start, end, data_off, _crc = extents[0]
        fd = os.open(path, os.O_RDWR)
        try:
            os.pwrite(fd, b"\x00" * 10, data_off)
        finally:
            os.close(fd)
        bad = g.verify()
        assert not bad.ok
        assert bad.bad[0].start == start
        try:
            g.read(0, 16)
        except Exception as exc:  # noqa: BLE001
            assert "checksum mismatch" in str(exc)
        else:
            raise AssertionError("read should surface the corrupt unit")
        assert bad.bad[0].end == end
    finally:
        g.close()


@parametrize("gran", GRANS)
def test_repeated_truncation_round_trip(make_file, gran):
    f = make_file(granularity=gran)
    pattern = bytes(range(256)) * 40            # 10 KiB
    f.write(0, pattern)
    f.append(b"EOF")
    reference = pattern + b"EOF"                # 10243 bytes, then holes
    f.truncate(3 * 4096 + 17)                   # grows past EOF into a hole
    assert f.size == 3 * 4096 + 17
    grown = reference + b"\x00" * (f.size - len(reference))
    assert f.read(3 * 4096, 17) == grown[3 * 4096:3 * 4096 + 17]
    f.truncate(2 * 4096 + 1)
    f.truncate(0)
    assert f.size == 0
    for _ in range(5):
        f.truncate(4096)
        f.truncate(2048)
    assert f.size == 2048
    assert f.read(0, 2048) == b"\x00" * 2048
    assert f.verify().ok


@parametrize("gran", GRANS)
def test_truncate_then_grow_reads_fill(make_file, gran):
    f = make_file(granularity=gran)
    f.write(0, b"z" * 8192)
    f.truncate(4096)
    f.truncate(8192)
    assert f.read(0, 4096) == b"z" * 4096
    assert f.read(4096, 4096) == b"\x00" * 4096   # old data beyond the new EOF is gone
    assert f.verify().ok


@parametrize("gran", GRANS)
def test_truncation_survives_reopen(make_file, gran):
    f = make_file(granularity=gran)
    f.write(0, b"q" * 10_000)
    f.truncate(333)
    f.truncate(9000)
    path = f.path
    f.close()
    g = SparseFile.open(path)
    try:
        assert g.size == 9000
        assert g.read(0, 333) == b"q" * 333
        assert g.read(333, 8667) == b"\x00" * 8667
        assert g.verify().ok
    finally:
        g.close()


@parametrize("gran", GRANS)
def test_shrink_cuts_checksum_unit(make_file, gran):
    """Truncating mid-unit must re-checksum the survivor so verify still passes."""
    f = make_file(granularity=gran)
    f.write(0, b"M" * 12_345)
    assert f.verify().ok
    f.truncate(7000)
    assert f.size == 7000
    assert f.read(0, 7000) == b"M" * 7000
    assert f.verify().ok
    assert all(u[1] <= 7000 for u in list(f.units()))


def test_high_water_is_not_reused_after_reopen(make_file):
    """A reopened writer must not append into space an old reader still holds.

    Truncation makes the live extent set end early, but payload past it may
    still be referenced by a reader in another process that captured an older
    view.  The high-water mark must therefore survive recovery instead of being
    recomputed from the survivors.
    """
    f = make_file(granularity="segment")
    f.write(0, b"payload-a" * 2000)         # 18 000 bytes of live payload
    high_water = f.view.high_water
    old_view = f.view
    path = f.path
    f.close()

    # Reopen and truncate to a tiny size; the live extents now end far below
    # the old high-water mark.
    w = SparseFile.open(path, writable=True)
    try:
        w.truncate(10)
        assert w.view.high_water == high_water, "truncate must keep the mark"
        old_span = (0, high_water)

        # Append data; it must land past the old high-water mark, not over the
        # bytes an old reader snapshot could still be reading.
        w.append(b"NEW" * 10)
        new_units = [u for u in w.units() if u[0] == 10]
        assert new_units, new_units
        assert new_units[0][2] >= high_water, (
            f"append reused physical offset {new_units[0][2]} below "
            f"high-water {high_water}")
    finally:
        w.close()

    # The bytes an old view referenced are still intact at their old offsets
    # (payload begins after the 64-byte header).
    raw = open(path, "rb").read()
    assert raw[64:high_water] == b"payload-a" * 2000


def test_reopen_after_truncate_recovers_high_water(make_file):
    f = make_file(granularity="segment")
    f.write(0, b"x" * 50_000)
    f.truncate(5)
    mark = f.view.high_water
    path = f.path
    f.close()
    g = SparseFile.open(path, writable=True)
    try:
        assert g.view.high_water == mark
        g.append(b"y" * 1000)
        assert g.view.high_water >= mark + 1000
        assert g.read(5, 1000) == b"y" * 1000
        assert g.verify().ok
    finally:
        g.close()


def test_data_header_must_agree_with_index(make_file):
    f = make_file()
    f.write(0, b"x" * 100)
    f.close()
    path = f.path
    with open(path, "r+b") as fh:
        raw = bytearray(fh.read(64))
        raw[16] ^= 0x01     # flip a chunk-size bit in the header
        fh.seek(0)
        fh.write(bytes(raw))
    try:
        SparseFile.open(path)
    except IndexCorruptError as exc:
        assert "disagree" in str(exc) or "bad data" in str(exc)
    else:
        raise AssertionError("mismatched header should be rejected")
