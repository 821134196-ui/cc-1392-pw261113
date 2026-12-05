"""Immutable placement views and write/truncate plans.

A :class:`View` is an immutable snapshot of the file's logical size and extent
placement.  Readers capture the current view in one attribute load, so a
concurrent writer publishing a new view can never make a reader mix old and
new placement within a single operation.  Payload is copy-on-write (new bytes
always past the high-water mark), so an old view's physical spans stay readable
until the reader is done.

Granularity decides checksum-unit boundaries:

``block``
    Extents are one ``chunk_size``-aligned piece, clipped at EOF.  A partial
    overwrite expands to the aligned boundaries: up to two chunks are written
    with a read-modify-write, and the page/sector granularity of the medium is
    honoured.  Untouched chunks keep their checksums.

``segment``
    Extents are writer-created runs.  A partial overwrite replaces the whole
    extent that covers it; the surviving prefix/suffix keep their physical
    bytes but must be re-read and re-checksummed, since the old segment checksum
    described the old content and cannot describe the remainder.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from .errors import InvalidArgumentError
from .format import GRAN_BLOCK, GRAN_BY_NAME, GRAN_SEGMENT, Extent, crc32

ReadFn = Callable[[int, int], bytes]


def parse_granularity(value: object) -> int:
    if isinstance(value, str):
        try:
            return GRAN_BY_NAME[value]
        except KeyError:
            raise InvalidArgumentError(
                "granularity must be 'block' or 'segment'") from None
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return GRAN_BLOCK
    raise InvalidArgumentError("bad granularity")


@dataclass(frozen=True)
class PlannedExtent:
    start: int
    end: int
    crc: int
    data_off: Optional[int] = None   # explicit physical offset (reused bytes)
    rel: Optional[int] = None        # offset into the appended payload stream
    origin: str = "new"


@dataclass
class Plan:
    replaced_start: int
    replaced_end: int
    new_size: int
    appended: List[Tuple[int, bytes]] = field(default_factory=list)
    extents: List[PlannedExtent] = field(default_factory=list)
    read_bytes: int = 0
    drop_from: Optional[int] = None

    @property
    def write_bytes(self) -> int:
        return sum(len(p) for _, p in self.appended)

    @property
    def user_bytes(self) -> int:
        return self.replaced_end - self.replaced_start


@dataclass(frozen=True)
class View:
    chunk_size: int
    granularity: int
    fill: int
    size: int
    extents: Tuple[Extent, ...]
    starts: Tuple[int, ...]
    high_water: int

    @classmethod
    def empty(cls, chunk_size: int, granularity: int, fill: int = 0) -> "View":
        if chunk_size <= 0:
            raise InvalidArgumentError("chunk size must be positive")
        return cls(chunk_size, granularity, fill, 0, (), (), 0)

    def _index_of(self, a: int) -> int:
        i = bisect.bisect_right(self.starts, a) - 1
        return i if i >= 0 else 0

    def lookup(self, a: int, b: int) -> List[Extent]:
        i = self._index_of(a)
        out: List[Extent] = []
        exts = self.extents
        while i < len(exts) and exts[i].start < b:
            if exts[i].end > a:
                out.append(exts[i])
            i += 1
        return out

    def holes(self, a: int, b: int) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        pos = a
        for e in self.lookup(a, b):
            if e.start > pos:
                out.append((pos, min(e.start, b)))
            pos = max(pos, min(e.end, b))
        if pos < b:
            out.append((pos, b))
        return out

    def present_bytes(self) -> int:
        return sum(e.length for e in self.extents)

    # ---- publishing a new view ---------------------------------------

    def _publish(self, extents: List[Extent], size: int, high: int) -> "View":
        exts = tuple(sorted(extents, key=lambda e: e.start))
        return View(self.chunk_size, self.granularity, self.fill, size, exts,
                    tuple(e.start for e in exts), high)

    def install(self, plan: Plan, base: int) -> "View":
        """Place plan payloads at ``base`` and return the next view."""
        new: List[Extent] = []
        span = 0
        for p in plan.extents:
            if p.data_off is not None:
                off = p.data_off
                if p.rel is not None:
                    raise ValueError("planned extent has both placements")
            else:
                if p.rel is None:
                    raise ValueError("planned extent has no placement")
                off = base + p.rel
            new.append(Extent(p.start, p.end, off, p.crc))
            if p.rel is not None:
                span = max(span, p.rel + (p.end - p.start))
        _check_tiling(new, plan.replaced_start, plan.replaced_end)
        drop = plan.new_size if plan.drop_from is None else min(plan.drop_from,
                                                                plan.new_size)
        keep = [e for e in self.extents
                if (e.end <= plan.replaced_start or e.start >= plan.replaced_end)
                and e.start < drop]
        high = max(self.high_water, base + span)
        return self._publish(keep + new, plan.new_size, high)


def _check_tiling(exts: List[Extent], a: int, b: int) -> None:
    pos = a
    for e in exts:
        if e.start != pos:
            raise ValueError(f"replacement does not tile at {pos}")
        pos = e.end
    if pos != b:
        raise ValueError(f"replacement ends at {pos}, expected {b}")


def _read_slice(read: ReadFn, a: int, b: int) -> bytes:
    if a >= b:
        return b""
    return read(a, b)


def build_write_plan(view: View, start: int, data: bytes, read: ReadFn) -> Plan:
    """Plan a write of ``data`` at logical ``start``.

    The plan's payloads are appended contiguously; the caller writes them at
    the high-water mark, fsyncs, then publishes the next view.
    """
    if start < 0 or not data:
        raise InvalidArgumentError("write needs a non-negative offset and data")
    end = start + len(data)
    new_size = max(view.size, end)
    if view.granularity == GRAN_SEGMENT:
        return _plan_segment(view, start, end, data, new_size, read)
    return _plan_block(view, start, end, data, new_size, read)


def _plan_block(view: View, start: int, end: int, data: bytes, new_size: int,
                read: ReadFn) -> Plan:
    c = view.chunk_size
    lo = (start // c) * c
    hi = min(((end + c - 1) // c) * c, new_size)
    plan = Plan(lo, hi, new_size)
    rel = 0
    pos = lo
    while pos < hi:
        pe = min(pos + c, hi)
        a, b = max(pos, start), min(pe, end)
        if start <= pos and pe <= end:
            body = data[pos - start:pe - start]
        else:
            body = bytearray(_read_slice(read, pos, pe))
            if a < b:
                body[a - pos:b - pos] = data[a - start:b - start]
                plan.read_bytes += (pe - pos) - (b - a)
            body = bytes(body)
        plan.appended.append((rel, body))
        plan.extents.append(PlannedExtent(pos, pe, crc32(body), rel=rel))
        rel += len(body)
        pos = pe
    return plan


def _plan_segment(view: View, start: int, end: int, data: bytes,
                  new_size: int, read: ReadFn) -> Plan:
    old = view.lookup(start, end)
    rep_lo = min([start] + [e.start for e in old])
    rep_hi = max([end] + [e.end for e in old])
    plan = Plan(rep_lo, rep_hi, new_size, appended=[(0, data)])
    extents: List[PlannedExtent] = []
    for e in old:
        if e.start < start:
            body = read(e.start, start)
            plan.read_bytes += start - e.start
            extents.append(PlannedExtent(e.start, start, crc32(body),
                                         data_off=e.data_off, origin="retained"))
        if e.end > end:
            body = read(end, e.end)
            plan.read_bytes += e.end - end
            extents.append(PlannedExtent(end, e.end, crc32(body),
                                         data_off=e.data_off + (end - e.start),
                                         origin="retained"))
    extents.append(PlannedExtent(start, end, crc32(data), rel=0, origin="new"))
    extents.sort(key=lambda p: p.start)
    plan.extents = extents
    return plan


def build_truncate_plan(view: View, size: int, read: ReadFn) -> Optional[Plan]:
    """Plan for shrinking/growing to ``size``; ``None`` means only set size."""
    if size == view.size:
        return None
    if size > view.size:
        # Growing only changes the logical size: the new tail is a hole.
        return Plan(size, size, size, drop_from=size)
    plan = Plan(size, size, size, drop_from=size)
    for e in view.lookup(size, view.size):
        if e.start >= size:
            continue
        body = read(e.start, size)
        plan.read_bytes += len(body)
        plan.extents.append(PlannedExtent(e.start, size, crc32(body),
                                          data_off=e.data_off, origin="retained"))
    if plan.extents:
        plan.replaced_start = plan.extents[0].start
    return plan
