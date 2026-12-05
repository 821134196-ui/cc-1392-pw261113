"""On-disk formats for the data file and the append-only index log.

Data file
    Starts with a 64-byte header (magic, chunk size, granularity, fill byte,
    uuid).  Everything after the header is payload addressed by the log.  The
    file is sparse: payload regions are only allocated where a write placed
    bytes.

Index log (``<path>.idx``)
    A sequence of ``REC_HEADER + payload`` records.  Each header carries the
    payload length and a CRC32 of the payload.  Records are appended after the
    payload bytes they reference have been written and fsynced.  The valid
    prefix ends at the first record whose header is incomplete or whose CRC
    fails, so a writer killed mid-append loses the whole transaction.

Extent
    ``(start, end, data_off, crc32)``.  The bytes ``[start, end)`` logically
    are stored at ``data_off`` and their CRC is ``crc32``.  The extent is one
    checksum unit; holes are ranges no extent covers.
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from typing import List, Sequence, Tuple

DATA_MAGIC = b"SFDATA01"
LOG_MAGIC = b"SFLOG001"
HEADER_SIZE = 64
REC_HEADER = struct.Struct(">8sII")     # magic, payload length, payload crc
MAX_RECORD = 1 << 27

_DHEAD = struct.Struct(">8sIIBB2x16s")  # magic, version, chunk, gran, fill, uuid
_EHEAD = struct.Struct(">QQQI")         # start, end, data_off, crc

GRAN_BLOCK = 0
GRAN_SEGMENT = 1
GRAN_BY_NAME = {"block": GRAN_BLOCK, "segment": GRAN_SEGMENT}
NAME_BY_GRAN = {v: k for k, v in GRAN_BY_NAME.items()}

OP_CREATE = 1
OP_WRITE = 2
OP_TRUNCATE = 3


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Data header
# ---------------------------------------------------------------------------

def encode_data_header(chunk_size: int, granularity: int, fill: int, uuid: bytes) -> bytes:
    if not 0 <= fill <= 255:
        raise ValueError("fill byte out of range")
    if granularity not in (GRAN_BLOCK, GRAN_SEGMENT):
        raise ValueError("bad granularity")
    if chunk_size <= 0:
        raise ValueError("bad chunk size")
    if len(uuid) != 16:
        raise ValueError("bad uuid")
    raw = _DHEAD.pack(DATA_MAGIC, 1, chunk_size, granularity, fill, uuid)
    return raw + b"\x00" * (HEADER_SIZE - len(raw))


def decode_data_header(raw: bytes) -> Tuple[int, int, int, bytes]:
    if len(raw) < HEADER_SIZE:
        raise ValueError("short data header")
    magic, version, chunk, gran, fill, uuid = _DHEAD.unpack_from(raw, 0)
    if magic != DATA_MAGIC or version != 1:
        raise ValueError("bad data header")
    if gran not in (GRAN_BLOCK, GRAN_SEGMENT) or chunk <= 0 or not 0 <= fill <= 255:
        raise ValueError("bad data header fields")
    return chunk, gran, fill, uuid


def new_uuid() -> bytes:
    return os.urandom(16)


# ---------------------------------------------------------------------------
# Extents
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Extent:
    start: int
    end: int
    data_off: int
    crc: int

    @property
    def length(self) -> int:
        return self.end - self.start

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start or self.data_off < 0:
            raise ValueError("invalid extent")
        if not 0 <= self.crc <= 0xFFFFFFFF:
            raise ValueError("invalid crc")

    def clipped(self, a: int, b: int) -> "Extent":
        """The ``[a, b)`` portion, keeping the same checksum unit.

        Only valid when ``[a, b)`` equals the whole extent: clipping a partial
        prefix/suffix would leave a checksum that no longer covers the bytes.
        Callers that split an extent must re-checksum the survivors.
        """
        if a != self.start or b != self.end:
            raise ValueError("checksum units cannot be clipped")
        return self

    def encode(self) -> bytes:
        return _EHEAD.pack(self.start, self.end, self.data_off, self.crc)

    @classmethod
    def decode(cls, raw: bytes, at: int) -> Tuple["Extent", int]:
        if at + _EHEAD.size > len(raw):
            raise ValueError("truncated extent")
        start, end, data_off, crc = _EHEAD.unpack_from(raw, at)
        return cls(start, end, data_off, crc), at + _EHEAD.size


EXTENT_SIZE = _EHEAD.size


def encode_extents(exts: Sequence[Extent]) -> bytes:
    return struct.pack(">I", len(exts)) + b"".join(e.encode() for e in exts)


def decode_extents(raw: bytes, at: int) -> Tuple[List[Extent], int]:
    if at + 4 > len(raw):
        raise ValueError("truncated extent list")
    (n,) = struct.unpack_from(">I", raw, at)
    at += 4
    if n > len(raw) // EXTENT_SIZE:
        raise ValueError("bad extent count")
    out = []
    for _ in range(n):
        e, at = Extent.decode(raw, at)
        out.append(e)
    return out, at




# ---------------------------------------------------------------------------
# Log records
# ---------------------------------------------------------------------------

CREATE = "create"
WRITE = "write"
TRUNCATE = "truncate"

# ``_WRITE``: op, start, end, size, high-water.  The high-water mark is
# persisted because a reader in another process may still hold a view whose
# units live past the current live extent set; a writer must never reuse
# physical bytes a reader can still reference.
_CREATE = struct.Struct(">BIIB2x16s")   # op, chunk, gran, fill, uuid
_WRITE = struct.Struct(">BQQQQ")
_TRUNC = struct.Struct(">BQQQ")   # op, size, high-water, spare


def payload_create(chunk_size: int, granularity: int, fill: int, uuid: bytes) -> bytes:
    return _CREATE.pack(OP_CREATE, chunk_size, granularity, fill, uuid)


def payload_write(start: int, end: int, new_size: int, high_water: int,
                  exts: Sequence[Extent]) -> bytes:
    return _WRITE.pack(OP_WRITE, start, end, new_size, high_water) + encode_extents(exts)


def payload_truncate(new_size: int, high_water: int,
                     exts: Sequence[Extent] = ()) -> bytes:
    """Truncation record.

    ``exts`` are the surviving clipped pieces of units the new EOF cut through.
    They re-use their old physical offsets, so nothing is written for a
    truncation; only the index changes.
    """
    return _TRUNC.pack(OP_TRUNCATE, new_size, high_water, 0) + encode_extents(exts)


def encode_record(payload: bytes) -> bytes:
    if len(payload) == 0 or len(payload) > MAX_RECORD:
        raise ValueError("record size out of range")
    return REC_HEADER.pack(LOG_MAGIC, len(payload), crc32(payload)) + payload


def scan_records(raw: bytes) -> Tuple[List[bytes], int]:
    """Valid record payloads and the byte offset just past the last valid one."""
    recs: List[bytes] = []
    pos = 0
    n = len(raw)
    while pos + REC_HEADER.size <= n:
        magic, length, crc = REC_HEADER.unpack_from(raw, pos)
        if magic != LOG_MAGIC or length == 0 or length > MAX_RECORD:
            break
        end = pos + REC_HEADER.size + length
        if end > n:
            break
        payload = raw[pos + REC_HEADER.size:end]
        if crc32(payload) != crc:
            break
        recs.append(payload)
        pos = end
    return recs, pos


def parse_record(payload: bytes) -> dict:
    if not payload:
        raise ValueError("empty record")
    op = payload[0]
    if op == OP_CREATE:
        if len(payload) != _CREATE.size:
            raise ValueError("bad create record")
        _, chunk, gran, fill, uuid = _CREATE.unpack_from(payload, 0)
        return {"op": CREATE, "chunk_size": chunk, "granularity": gran,
                "fill": fill, "uuid": uuid}
    if op == OP_WRITE:
        if len(payload) < _WRITE.size:
            raise ValueError("bad write record")
        _, start, end, new_size, high = _WRITE.unpack_from(payload, 0)
        exts, used = decode_extents(payload, _WRITE.size)
        if used != len(payload) or start < 0 or end <= start or high < HEADER_SIZE:
            raise ValueError("bad write record")
        return {"op": WRITE, "start": start, "end": end,
                "size": new_size, "high_water": high, "exts": exts}
    if op == OP_TRUNCATE:
        if len(payload) < _TRUNC.size:
            raise ValueError("bad truncate record")
        _, new_size, high, _spare = _TRUNC.unpack_from(payload, 0)
        exts, used = decode_extents(payload, _TRUNC.size)
        if used != len(payload) or high < HEADER_SIZE:
            raise ValueError("bad truncate record")
        return {"op": TRUNCATE, "size": new_size, "high_water": high,
                "exts": exts}
    raise ValueError("unknown log op")
