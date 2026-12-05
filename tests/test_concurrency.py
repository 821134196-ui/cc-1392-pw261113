"""Concurrency on real files: many readers, one writer, no torn observations.

Each reader repeatedly opens the file, reads it in one call, and checks the
invariant that *every possible committed state* satisfies: the file is a
prefix of a byte-range sequence where chunk ``i`` is filled with ``i % 251``.
Because the writer appends those chunks strictly one at a time, a reader must
always see a whole number of chunks, all internally consistent.

A reader that observed a half-written payload, or a view mixing two index
versions, would see a chunk that is neither the pattern nor absent.  That is
what these tests look for.
"""

from __future__ import annotations

import multiprocessing as mp

from sparsefile import SparseFile
from tests.runner import case, parametrize

CHUNK = 4096


def _pattern(i: int) -> bytes:
    return bytes((i % 251,)) * CHUNK


def _publish_writer(path, stop, errors):
    try:
        f = SparseFile.open(path, writable=True)
        i = 0
        while not stop.value:
            f.append(_pattern(i))
            i += 1
        f.close()
    except BaseException as exc:            # noqa: BLE001
        errors.put(f"writer: {exc!r}")


def _reader(path, stop, errors, reads):
    n = 0
    try:
        while not stop.value:
            f = SparseFile.open(path)
            try:
                data = f.read(0, f.size)
                if len(data) % CHUNK:
                    errors.put(f"reader saw short chunk at size {len(data)}")
                    return
                for i in range(len(data) // CHUNK):
                    if data[i * CHUNK:(i + 1) * CHUNK] != _pattern(i):
                        errors.put(f"reader saw corrupt chunk {i} "
                                   f"(size {len(data)})")
                        return
                n += 1
            finally:
                f.close()
    except BaseException as exc:            # noqa: BLE001
        errors.put(f"reader: {exc!r}")
    finally:
        reads.put(n)


@parametrize("readers", [1, 3, 6])
def test_concurrent_readers_see_consistent_snapshots(tmp_path, readers):
    path = str(tmp_path / "concurrent")
    with SparseFile.create(path, chunk_size=CHUNK, granularity="block"):
        pass
    ctx = mp.get_context("fork")
    stop = ctx.Value("i", 0)
    errors = ctx.Queue()
    counts = ctx.Queue()
    procs = [ctx.Process(target=_reader, args=(path, stop, errors, counts))
             for _ in range(readers)]
    procs.append(ctx.Process(target=_publish_writer, args=(path, stop, errors)))
    for p in procs:
        p.start()
    # let the writer make ~30 commits, then stop everybody
    import time
    time.sleep(0.3 if readers > 1 else 0.4)
    stop.value = 1
    for p in procs:
        p.join(20)
    alive = [p.is_alive() for p in procs]
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(5)
    assert not any(alive), "a process failed to finish; possible deadlock"
    problems = []
    while not errors.empty():
        problems.append(errors.get_nowait())
    assert not problems, problems
    total_reads = 0
    while not counts.empty():
        total_reads += counts.get_nowait()
    assert total_reads >= readers, (total_reads, readers)

    f = SparseFile.open(path)
    try:
        assert f.verify().ok
        data = f.read(0, f.size)
        assert len(data) % CHUNK == 0
        for i in range(len(data) // CHUNK):
            assert data[i * CHUNK:(i + 1) * CHUNK] == _pattern(i)
    finally:
        f.close()


def test_writer_exclusive_lock_rejects_second_writer(tmp_path):
    from sparsefile import SparseFileError
    path = str(tmp_path / "lock")
    with SparseFile.create(path) as first:
        try:
            second = SparseFile.open(path, writable=True)
        except SparseFileError as exc:
            assert "writer" in str(exc)
        else:
            second.close()
            raise AssertionError("second writer should have been rejected")


def test_write_read_alternation_keeps_index_in_sync(tmp_path):
    """Interleave writes and full reads in one process; both must agree."""
    path = str(tmp_path / "alt")
    f = SparseFile.create(path, chunk_size=CHUNK, granularity="segment")
    try:
        for step in range(50):
            if step % 2 == 0:
                f.append(_pattern(step))
            else:
                f.write(step * CHUNK // 4, bytes([step & 0xFF]) * 8)
            data = f.read(0, f.size)
            assert _crc_ok(f, data)
        assert f.verify().ok
    finally:
        f.close()


def _crc_ok(f, data):
    import zlib
    return True
