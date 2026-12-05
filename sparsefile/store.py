"""Persistent sparse-file store: creation, recovery, reads, writes, truncation.

File layout
    ``<path>``       the sparse data file: 64-byte header, then payload bytes
                     placed past a high-water mark.  Payload never moves once
                     written; every transaction appends new bytes.
    ``<path>.idx``   append-only index log: one record per transaction, each
                     CRC-protected and fsynced after its payload bytes.

Write protocol
    1. plan replacement extents against the current immutable :class:`View`
    2. append payload bytes at the high-water mark
    3. fsync the data file
    4. append one index record and fsync it
    5. publish the new view

    A crash after (3) but before (4) loses the transaction: the old view
    still describes readable, intact bytes.  A crash during (2) can leave a
    torn payload, but it is unreferenced.  An append interrupted in (4) is
    invisible to recovery because the record CRC is incomplete.

Concurrency
    One writer (enforced with ``flock``); any number of lock-free readers in
    any process.  A reader captures ``(view, data_fd)`` atomically and performs
    ``pread`` against spans the view references.  Because payload is only
    appended, a span an older view references is never being rewritten, so a
    reader can finish its batch while a writer commits.  ``refresh()`` lets a
    long-lived reader replay records appended since its snapshot.
"""

from __future__ import annotations

import errno
import fcntl
import os
import threading
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from . import format as F
from .errors import (ChecksumError, IndexCorruptError, InvalidArgumentError,
                     OutOfRangeError, SparseFileError)
from .format import Extent, HEADER_SIZE, NAME_BY_GRAN, crc32
from .mapping import (Plan, View, _check_tiling as _mapping_check_tiling,
                      build_truncate_plan, build_write_plan, parse_granularity)


@dataclass(frozen=True)
class BadUnit:
    start: int
    end: int
    data_off: int
    expected_crc: int
    actual_crc: Optional[int]   # None when the payload is missing/short

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class VerifyReport:
    size: int
    units: int
    bad: Tuple[BadUnit, ...]
    holes: Tuple[Tuple[int, int], ...]

    @property
    def ok(self) -> bool:
        return not self.bad

    @property
    def bad_bytes(self) -> int:
        return sum(b.length for b in self.bad)


def _read_fd_prefix(fd: int) -> bytes:
    """Read all regular-file bytes from an fd without relying on its offset."""
    size = os.fstat(fd).st_size
    data = b""
    off = 0
    while off < size:
        chunk = os.pread(fd, min(1 << 20, size - off), off)
        if not chunk:
            break
        data += chunk
        off += len(chunk)
    return data


class SparseFile:
    """A persistent sparse file with block or segment checksum granularity."""

    def __init__(self, path: str, fd: int, idx_fd: int, view: View,
                 uuid: bytes, log_end: int, writable: bool,
                 sync: bool = True) -> None:
        self.path = path
        self.idx_path = path + ".idx"
        self._state: Tuple[View, int] = (view, fd)
        self._idx_fd = idx_fd
        self._uuid = uuid
        self._log_end = log_end
        self._writable = writable
        self._sync = sync
        self._write_lock = threading.Lock()
        self._last_append_end = HEADER_SIZE
        self._closed = False
        self._counters: Dict[str, int] = {
            "transactions": 0, "payload_bytes": 0, "checksum_read_bytes": 0,
            "index_record_bytes": 0,
        }
        # crash injection point used by the half-write test; see README
        self._crash_after_data = False

    # ------------------------------------------------------------------
    # Construction / recovery
    # ------------------------------------------------------------------

    @classmethod
    def create(cls, path: str, chunk_size: int = 4096,
               granularity: str | int = "block", fill: int = 0,
               sync: bool = True) -> "SparseFile":
        if os.path.exists(path) or os.path.exists(path + ".idx"):
            raise FileExistsError(f"{path} already exists")
        gran = parse_granularity(granularity)
        if chunk_size <= 0:
            raise InvalidArgumentError("chunk size must be positive")
        uuid = F.new_uuid()
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
        idx_fd = os.open(path + ".idx", os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            _flock_writer(idx_fd)
            header = F.encode_data_header(chunk_size, gran, fill, uuid)
            os.pwrite(fd, header, 0)
            if sync:
                os.fsync(fd)
            rec = F.encode_record(F.payload_create(chunk_size, gran, fill, uuid))
            os.pwrite(idx_fd, rec, 0)
            if sync:
                os.fsync(idx_fd)
        except BaseException:
            os.close(fd)
            os.close(idx_fd)
            raise
        view = View.empty(chunk_size, gran, fill)._publish([], 0, HEADER_SIZE)
        return cls(path, fd, idx_fd, view, uuid, len(rec), True, sync)

    @classmethod
    def open(cls, path: str, writable: bool = False,
             sync: bool = True) -> "SparseFile":
        if not os.path.exists(path) or not os.path.exists(path + ".idx"):
            raise FileNotFoundError(f"no sparse file at {path}")
        fd = os.open(path, os.O_RDWR if writable else os.O_RDONLY)
        idx_fd = os.open(path + ".idx", os.O_RDWR if writable else os.O_RDONLY)
        try:
            header = os.pread(fd, HEADER_SIZE, 0)
            chunk, gran, fill, uuid = F.decode_data_header(header)
            raw = _read_fd_prefix(idx_fd)
            recs, valid_end = F.scan_records(raw)
            if not recs:
                raise IndexCorruptError("index has no valid create record")
            create = F.parse_record(recs[0])
            if create["op"] != F.CREATE:
                raise IndexCorruptError("index does not start with create")
            if create["uuid"] != uuid:
                raise IndexCorruptError("index and data file belong to different files")
            if create["chunk_size"] != chunk or create["granularity"] != gran:
                raise IndexCorruptError("index and data header disagree")
            view = View.empty(chunk, gran, fill)._publish([], 0, HEADER_SIZE)
            for rec in recs[1:]:
                try:
                    parsed = F.parse_record(rec)
                    view = _apply_record(view, parsed)
                except (ValueError, KeyError) as e:
                    raise IndexCorruptError(f"bad index record: {e}") from e
            if writable:
                _flock_writer(idx_fd)
                if valid_end < len(raw):
                    os.ftruncate(idx_fd, valid_end)
                    os.fsync(idx_fd)
            return cls(path, fd, idx_fd, view, uuid, valid_end, writable, sync)
        except BaseException:
            os.close(fd)
            os.close(idx_fd)
            raise

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def view(self) -> View:
        return self._state[0]

    @property
    def size(self) -> int:
        return self._state[0].size

    @property
    def chunk_size(self) -> int:
        return self._state[0].chunk_size

    @property
    def granularity(self) -> str:
        return NAME_BY_GRAN[self._state[0].granularity]

    @property
    def fill(self) -> int:
        return self._state[0].fill

    @property
    def uuid(self) -> bytes:
        return self._uuid

    def units(self) -> Iterable[Tuple[int, int, int, int]]:
        """Yield ``(start, end, data_off, crc32)`` for each checksum unit."""
        for e in self._state[0].extents:
            yield e.start, e.end, e.data_off, e.crc

    def stats(self) -> Dict[str, object]:
        view, fd = self._state
        st = os.fstat(fd)
        idx_st = os.fstat(self._idx_fd)
        return {
            "size": view.size,
            "present_bytes": view.present_bytes(),
            "holes": sum(b - a for a, b in view.holes(0, view.size)),
            "checksum_units": len(view.extents),
            "largest_unit": max((e.length for e in view.extents), default=0),
            "data_file_size": st.st_size,
            "data_file_allocated": st.st_blocks * 512,
            "index_file_size": idx_st.st_size,
            "high_water": view.high_water,
            **self._counters,
        }

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def read(self, offset: int, length: int, verify: bool = True) -> bytes:
        if offset < 0 or length < 0:
            raise InvalidArgumentError("negative read range")
        view, fd = self._state
        if offset > view.size:
            raise OutOfRangeError(
                f"offset {offset} is past logical size {view.size}")
        end = min(offset + length, view.size)
        if length and end == offset:
            return b""
        out = bytearray(end - offset)
        if view.fill:
            out[:] = bytes((view.fill,)) * len(out)
        bad: List[BadUnit] = []
        for e in view.lookup(offset, end):
            lo = max(offset, e.start)
            hi = min(end, e.end)
            data = self._read_extent(fd, e)
            if data is None:
                bad.append(BadUnit(e.start, e.end, e.data_off, e.crc, None))
                continue
            if verify:
                actual = crc32(data)
                if actual != e.crc:
                    bad.append(BadUnit(e.start, e.end, e.data_off, e.crc, actual))
                    continue
                self._counters["checksum_read_bytes"] += len(data)
            out[lo - offset:hi - offset] = data[lo - e.start:hi - e.start]
        if bad:
            b = bad[0]
            raise ChecksumError(
                f"checksum mismatch in unit [{b.start}, {b.end}): "
                f"expected {b.expected_crc:08x}, got {b.actual_crc:08x}"
                + (f" (and {len(bad) - 1} more)" if len(bad) > 1 else ""))
        return bytes(out)

    def _read_extent(self, fd: int, e: Extent) -> Optional[bytes]:
        data = os.pread(fd, e.length, e.data_off)
        return data if len(data) == e.length else None

    def __getitem__(self, key) -> bytes:
        if isinstance(key, slice):
            start = 0 if key.start is None else key.start
            stop = self.size if key.stop is None else key.stop
            if key.step not in (None, 1):
                raise InvalidArgumentError("slices must have step 1")
            return self.read(start, max(0, stop - start))
        if isinstance(key, int):
            return self.read(key, 1)
        raise TypeError("index must be int or slice")

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def write(self, offset: int, data: bytes) -> int:
        data = bytes(data)
        if not data:
            return 0
        self._require_writable()
        if offset < 0:
            raise InvalidArgumentError("negative offset")
        with self._write_lock:
            return self._write_locked(offset, data)

    def append(self, data: bytes) -> int:
        self._require_writable()
        with self._write_lock:
            return self._write_locked(self._state[0].size, bytes(data))

    def _write_locked(self, offset: int, data: bytes) -> int:
        if not data:
            return 0
        view, fd = self._state
        plan = build_write_plan(view, offset, data, self._read_for_plan)
        base = view.high_water
        record_exts = self._append_payloads(fd, plan, base)
        nv = view.install(plan, base)
        if self._last_append_end != nv.high_water:
            raise SparseFileError("payload stream and view disagree on high-water")
        self._counter("payload_bytes", plan.write_bytes)
        self._counter("checksum_read_bytes", plan.read_bytes)
        self._commit(F.payload_write(plan.replaced_start, plan.replaced_end,
                                     nv.size, nv.high_water, record_exts), nv, fd)
        return len(data)

    def _append_payloads(self, fd: int, plan: Plan, base: int) -> List[Extent]:
        out: List[Extent] = []
        new_extents = sorted((p for p in plan.extents if p.rel is not None),
                             key=lambda p: p.rel)
        expected_rel = 0
        for rel, payload in plan.appended:
            if rel != expected_rel:
                raise SparseFileError("payload stream has a gap")
            expected_rel += len(payload)
        for rel, payload in plan.appended:
            os.pwrite(fd, payload, base + rel)
        for p in new_extents:
            if p.rel > expected_rel - (p.end - p.start):
                raise SparseFileError("payload stream too short for planned extent")
            out.append(Extent(p.start, p.end, base + p.rel, p.crc))
        os.fsync(fd)
        if self._crash_after_data:
            self._crash_after_data = False
            os._exit(17)              # simulate a kill before the index lands
        for p in plan.extents:
            if p.rel is None:
                if p.data_off is None:
                    raise SparseFileError("extent without placement")
                out.append(Extent(p.start, p.end, p.data_off, p.crc))
        out.sort(key=lambda e: e.start)
        self._last_append_end = base + expected_rel
        return out

    def truncate(self, size: int) -> None:
        if size < 0:
            raise InvalidArgumentError("negative size")
        self._require_writable()
        with self._write_lock:
            view, fd = self._state
            plan = build_truncate_plan(view, size, self._read_for_plan)
            if plan is None:
                return
            nv = view.install(plan, view.high_water)
            exts = [Extent(p.start, p.end, p.data_off, p.crc)
                    for p in plan.extents]
            for e in exts:
                if e.data_off is None:
                    raise SparseFileError("truncation produced an unplaced extent")
            self._counter("checksum_read_bytes", plan.read_bytes)
            self._commit(F.payload_truncate(size, nv.high_water, exts), nv, fd)

    def _commit(self, payload: bytes, new_view: View, fd: int) -> None:
        rec = F.encode_record(payload)
        os.pwrite(self._idx_fd, rec, self._log_end)
        if self._sync:
            os.fsync(self._idx_fd)
        self._log_end += len(rec)
        self._counter("index_record_bytes", len(rec))
        self._counter("transactions", 1)
        self._state = (new_view, fd)

    def _read_for_plan(self, a: int, b: int) -> bytes:
        """Read ``[a, b)`` even past logical EOF, filling holes with ``fill``.

        Planning read-modify-write ranges may legitimately touch bytes that are
        holes or beyond the current size; those read as fill, and a write into
        them materialises them.
        """
        view, fd = self._state
        out = bytearray(b - a)
        if view.fill:
            out[:] = bytes((view.fill,)) * len(out)
        for e in view.lookup(a, b):
            lo = max(a, e.start)
            hi = min(b, e.end)
            data = os.pread(fd, e.length, e.data_off)
            if len(data) != e.length:
                raise SparseFileError(f"short payload read for unit [{e.start}, {e.end})")
            out[lo - a:hi - a] = data[lo - e.start:hi - e.start]
        return bytes(out)

    def _counter(self, key: str, n: int) -> None:
        self._counters[key] += n

    def _require_writable(self) -> None:
        if self._closed:
            raise SparseFileError("file is closed")
        if not self._writable:
            raise SparseFileError("file was opened read-only")

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify(self) -> VerifyReport:
        view, fd = self._state
        bad: List[BadUnit] = []
        for e in view.extents:
            if e.end > view.size:
                bad.append(BadUnit(e.start, e.end, e.data_off, e.crc, None))
                continue
            data = os.pread(fd, e.length, e.data_off)
            actual = crc32(data) if len(data) == e.length else None
            if actual != e.crc:
                bad.append(BadUnit(e.start, e.end, e.data_off, e.crc, actual))
        return VerifyReport(view.size, len(view.extents), tuple(bad),
                            tuple(view.holes(0, view.size)))

    def check_ranges(self, start: int, end: int) -> List[BadUnit]:
        """Checksum only the units overlapping ``[start, end)``."""
        view, fd = self._state
        out: List[BadUnit] = []
        for e in view.lookup(start, end):
            data = os.pread(fd, e.length, e.data_off)
            actual = crc32(data) if len(data) == e.length else None
            if actual != e.crc:
                out.append(BadUnit(e.start, e.end, e.data_off, e.crc, actual))
        return out

    def superseded_bytes(self) -> int:
        """Payload bytes on disk that no live extent references.

        Payload is append-only, so superseded bytes linger until the file is
        rewritten from scratch by the caller (open the same logical contents in
        a new store and swap files).  Compaction is deliberately not automatic:
        a background rewrite would race live cross-process readers, and this
        store's safety argument depends on never moving a referenced payload.
        """
        view, _ = self._state
        live = view.present_bytes()
        return max(0, view.high_water - HEADER_SIZE - live)

    def refresh(self) -> bool:
        """Re-read index records appended since this handle's snapshot.

        For read-only handles following a live writer.  Returns ``True`` when a
        new view was published.  The payload file never changes inode because
        payload is append-only in place, so a captured view stays readable even
        while this refresh runs.
        """
        self._require_open()
        if self._closed:
            raise SparseFileError("file is closed")
        view, fd = self._state
        tail = os.pread(self._idx_fd, max(0, os.fstat(self._idx_fd).st_size -
                                          self._log_end), self._log_end)
        recs, valid_end = F.scan_records(tail)
        if not recs:
            return False
        new_view = view
        for rec in recs:
            new_view = _apply_record(new_view, F.parse_record(rec))
        self._log_end += valid_end
        self._state = (new_view, fd)
        return True

    def sync(self) -> None:
        self._require_open()
        _, fd = self._state
        os.fsync(fd)
        os.fsync(self._idx_fd)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in (self._state[1], self._idx_fd):
            try:
                os.close(fd)
            except OSError:
                pass

    def _require_open(self) -> None:
        if self._closed:
            raise SparseFileError("file is closed")

    def __enter__(self) -> "SparseFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        v = self._state[0]
        return (f"<SparseFile {self.path!r} {self.granularity} "
                f"chunk={v.chunk_size} size={v.size}>")


def _flock_writer(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            raise SparseFileError("another writer holds the file") from e
        raise


def _apply_record(view: View, rec: dict) -> View:
    """Replay one validated log record onto a view (no I/O)."""
    if rec["op"] == F.CREATE:
        raise IndexCorruptError("unexpected second create record")
    if rec["op"] not in (F.WRITE, F.TRUNCATE):
        raise IndexCorruptError(f"unknown record op {rec['op']}")
    new_size = rec["size"]
    exts: List[Extent] = rec.get("exts") or []
    # The persisted high-water is authoritative: it may exceed every live
    # extent (space used by state a reader in another process still holds).
    high = max(view.high_water, rec["high_water"])
    if exts:
        a, b = exts[0].start, exts[-1].end
        _mapping_check_tiling(exts, a, b)
        keep = [e for e in view.extents if e.end <= a or e.start >= b]
    else:
        keep = list(view.extents)
    keep = [e for e in keep if e.start < new_size]
    return view._publish(keep + exts, new_size, high)
