"""Core semantics: holes, zero fill, persistence, partial overwrite, truncation."""

from __future__ import annotations

import os

from tests.runner import case, parametrize, raises

from sparsefile import (InvalidArgumentError, OutOfRangeError, SparseFile)

GRANS = ["block", "segment"]


@parametrize("gran", GRANS)
def test_create_empty(make_file, gran):
    f = make_file(granularity=gran)
    assert f.size == 0
    assert f.read(0, 0) == b""
    assert not f.verify().bad


@parametrize("gran", GRANS)
def test_write_and_read_partial(make_file, gran):
    f = make_file(granularity=gran)
    f.write(0, b"hello world")
    assert f.size == 11
    assert f.read(0, 5) == b"hello"
    assert f.read(6, 5) == b"world"


@parametrize("gran", GRANS)
def test_growth_materialises_holes_as_zero(make_file, gran):
    f = make_file(granularity=gran)
    f.write(5 * 4096, b"tail")
    assert f.size == 5 * 4096 + 4
    hole = f.read(0, 5 * 4096)
    assert hole == b"\x00" * (5 * 4096)
    assert f.read(5 * 4096, 4) == b"tail"
    report = f.verify()
    assert report.ok
    assert report.holes == ((0, 5 * 4096),)


@parametrize("gran", GRANS)
def test_configured_hole_fill(make_file, gran):
    f = make_file(granularity=gran, fill=0x5A)
    f.write(4096, b"X")
    assert f.read(0, 4096) == b"\x5a" * 4096
    f.truncate(10 * 4096)
    assert f.read(4097, 100) == b"\x5a" * 100


@parametrize("gran", GRANS)
def test_partial_overwrite_keeps_surrounding_bytes(make_file, gran):
    f = make_file(granularity=gran)
    f.write(0, bytes(range(256)) * 16)          # 4096 bytes, 4 KiB exactly
    f.write(1000, b"patched")
    assert f.read(0, 1000) == (bytes(range(256)) * 16)[:1000]
    assert f.read(1000, 7) == b"patched"
    assert f.read(1007, 4096 - 1007) == (bytes(range(256)) * 16)[1007:]
    assert f.verify().ok


@parametrize("gran", GRANS)
def test_reopen_restores_bytes_and_size(make_file, tmp_path, gran):
    f = make_file(granularity=gran)
    f.write(0, b"A" * 9000)
    f.write(3000, b"B" * 10)
    f.truncate(5000)
    payload = f.read(0, 5000)
    path = f.path
    f.close()

    g = SparseFile.open(path)
    try:
        assert g.size == 5000
        assert g.read(0, 5000) == payload
        assert g.verify().ok
        assert g.granularity == gran
        assert g.chunk_size == 4096
    finally:
        g.close()


@parametrize("gran", GRANS)
def test_read_past_eof(make_file, gran):
    f = make_file(granularity=gran)
    f.write(0, b"abc")
    assert f.read(1, 100) == b"bc"       # clipped at EOF
    assert f.read(3, 0) == b""
    with raises(OutOfRangeError):
        f.read(4, 1)


@parametrize("gran", GRANS)
def test_negative_and_invalid_arguments(make_file, gran):
    f = make_file(granularity=gran)
    with raises(InvalidArgumentError):
        f.write(-1, b"x")
    with raises(InvalidArgumentError):
        f.read(-1, 1)
    with raises(InvalidArgumentError):
        f.truncate(-1)
    with raises(ValueError):
        f[::2]


@parametrize("gran", GRANS)
def test_file_is_really_sparse(make_file, gran):
    """A write far out must not allocate the hole before it."""
    f = make_file(granularity=gran)
    far = 64 * 1024 * 1024
    f.write(far, b"far")
    st = os.stat(f.path)
    assert f.size == far + 3
    assert st.st_blocks * 512 <= 4 * 4096, "hole was materialised on disk"
    assert f.stats()["holes"] == far
    assert f.read(0, far) == b"\x00" * far
    assert f.read(far, 3) == b"far"


@parametrize("gran", GRANS)
def test_write_spanning_many_chunks(make_file, gran):
    f = make_file(granularity=gran, chunk_size=4096)
    f.write(10, b"S" * (10 * 4096))            # starts and ends mid-chunk
    data = f.read(0, f.size)
    assert data[:10] == b"\x00" * 10
    assert data[10:10 + 10 * 4096] == b"S" * (10 * 4096)
    assert f.verify().ok
    # overwrite across the middle, again misaligned
    f.write(4096 + 7, b"X" * 8191)
    mixed = f.read(0, f.size)
    assert mixed[:4096 + 7] == data[:4096 + 7]
    assert mixed[4096 + 7:4096 + 7 + 8191] == b"X" * 8191
    assert mixed[4096 + 7 + 8191:] == data[4096 + 7 + 8191:]
    assert f.verify().ok


def test_unknown_granularity_rejected(tmp_path):
    with raises(InvalidArgumentError):
        SparseFile.create(str(tmp_path / "x"), granularity="page")
    with raises(InvalidArgumentError):
        SparseFile.create(str(tmp_path / "y"), granularity=0)


@parametrize("gran", GRANS)
def test_refresh_tracks_live_writer(make_file, tmp_path, gran):
    writer = make_file(granularity=gran)
    reader = SparseFile.open(writer.path)
    try:
        writer.append(b"first")
        assert reader.size == 0
        assert reader.refresh() is True
        assert reader.size == 5
        assert reader.read(0, 5) == b"first"
        assert reader.refresh() is False
    finally:
        reader.close()
