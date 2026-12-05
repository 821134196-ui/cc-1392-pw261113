# sparsefile

A persistent sparse file with **local overwrite** and **truncation**, where the
checksum granularity can be either a fixed block or an actual written segment.
Holes read as a configurable zero value.  Verified against real files, including
concurrent readers, torn writes, and repeated truncation.

Pure Python 3.11+, no dependencies beyond the standard library.

```
sparsefile/      the library
  format.py      on-disk formats: data header, extent, append-only log records
  mapping.py     immutable placement views + write/truncate planning
  store.py       SparseFile: create/open/recovery, read, write, truncate, verify
bench/bench.py   block vs. segment: amplification and error-localisation
tests/runner.py  dependency-free runner (pytest is not required)
tests/           real-file test suite
```

## Design

### Layout

A file has two on-disk artifacts:

- **`data`** — a real sparse file. A 64-byte header holds magic, chunk size,
  granularity, hole fill byte, and a UUID. Payload starts after the header.
- **`data.idx`** — an append-only log, one CRC-protected record per
  transaction, fsynced after its payload.

A *unit* is the checksum granularity. Each unit is one **extent** record
`(logical start, logical end, physical offset, crc32)`.  Ranges no extent
covers are holes.  Units are byte-exact (never padded), which makes the sparse
file genuinely sparse and lets a partial overwrite keep the surviving bytes of
its unit.

### Two granularities

|                         | `block`                                      | `segment`                                  |
|-------------------------|----------------------------------------------|--------------------------------------------|
| unit boundary           | fixed, `chunk_size`-aligned chunk            | the exact run a write wrote                |
| partial overwrite       | RMW of the containing chunk (≤ 2 at a seam)  | writes exactly the overwritten bytes       |
| surviving bytes' CRC    | unchanged (they were their own unit)         | re-read and re-checksummed                 |
| unit / index growth     | bounded by chunk count                       | +2 units per split (fragments)             |
| error localisation      | always one chunk                             | the unit it hit (large if recently written)|

Both are selectable per file via `granularity="block"` or `"segment"` (or a
chunk size, which implies block).  Data written larger than the chunk is what
`segment` mode coalesces into one unit.

### Write protocol (crash safety)

1. plan replacement units against the current immutable **view**
2. append the payload bytes past the **high-water mark** (copy-on-write)
3. `fsync` the data file
4. append one index record and `fsync` it
5. publish the new view

Steps 1–3 place new bytes; step 4 makes them visible.  A crash anywhere before
step 4 leaves the old view naming intact bytes.  A record appended but cut
mid-way fails its CRC and is discarded on next open, together with its torn
payload.  Recovery is "replay valid records until the first bad one."

Copy-on-write is also the concurrency story: an open reader holds an immutable
`(view, fd)` snapshot; every payload span it can reference is still on disk
until the next compaction (which this library does not run automatically), so
a reader never observes a payload mid-rewrite.  One writer at a time is
enforced with `flock`; readers are lock-free.

### Holes

Any range without a unit reads as the fill byte (`0x00` by default, configurable
at creation via `fill=`).  Reading past EOF clips; reading past the end via
`read()` raises `OutOfRangeError`.  `VerifyReport.holes` enumerates them.

### Truncation

Shrinking drops units past the new size and clips a unit the EOF cuts through:
the survivor is re-read and re-checksummed against its old physical bytes, so
verification still passes afterwards.  Growing only changes the logical size.
Repeated truncation is idempotent and survives reopen.

## Usage

```python
from sparsefile import SparseFile

f = SparseFile.create("data", chunk_size=4096, granularity="block")
f.write(0, b"A" * 8192)            # two fully present 4 KiB chunks
f.write(5000, b"B" * 10)           # partial overwrite of chunk 1
f.truncate(5000)                   # chunk 1 is clipped and re-checksummed
assert f.read(4096, 904) == b"B" * 10 + b"A" * 894
assert f.verify().ok
f.close()

g = SparseFile.open("data")        # recovery replays the index log
assert g.size == 5000
g.close()
```

Cross-process readers can follow a live writer without reopening:

```python
reader = SparseFile.open("data")
writer.append(b"more")             # in another process
reader.refresh()                   # picks up new records
reader.read(0, reader.size)
```

## Tests (real files, no pytest)

```bash
python3 -m tests.runner                 # everything
python3 -m tests.runner test_durability # one module
```

What is covered:

- **core** — holes/zero fill, partial overwrite, reopen, truncation, argument
  validation, read-only handles tracking a writer, both granularities.
- **differential** — 120 random write/truncate/grow ops per seed checked
  byte-for-byte against an in-memory `bytearray`, then reopened and rechecked.
- **durability** — torn index record discarded, bad-CRC record stops replay,
  payload appended without its index record is invisible, a *referenced*
  torn payload is *reported* (not silently zeroed), repeated truncation round
  trips, header/index disagreement rejected.
- **crash** — a real forked writer is killed with `os._exit` between payload
  write and index commit; the parent reopens the same files. Covers append,
  in-place overwrite with torn new bytes, six kill/commit cycles, and crash
  into a hole.
- **concurrency** — up to 6 lock-free reader *processes* plus 1 writer process
  append 4 KiB-patterned chunks; every reader must observe a whole number of
  internally consistent chunks. Plus writer-exclusion and in-process
  write/read alternation.

## Benchmark

```bash
python3 -m bench.bench
```

8 MiB file, 4 KiB chunk, 300 overwrites of each size, one fresh file per size
on real disk.  Representative run (Linux/WSL2, `ext4` under Docker):

```
overwrite | block write amp   segment write amp |  block read   segment read | block units  segment units
        8 |        512.00x                1.00x |       4,088        182,140 |       2,048            608
       64 |         65.71x                1.00x |       4,141        168,015 |       2,048            605
      512 |          8.93x                1.00x |       4,062        176,600 |       2,048            603
    4,096 |          2.00x                1.00x |       4,096        166,105 |       2,048            572
```

Readings:

- **Local rewrite amplification.**  A single 8-byte patch costs a 4 KiB block
  write (512×) in block mode and 8 bytes (1×) in segment mode.  The crossover
  is the chunk size: block pays `chunk_size` per RMW, segment pays exactly the
  patched length.  The flip side: segment pays a *read* of its whole unit to
  re-checksum the survivors (182 KB for an 8-byte patch into a 1 MiB fresh
  segment; block re-reads 4 KiB or less).
- **Descriptor growth / fragmentation.**  Block stays at 2048 units no matter
  how many overwrites.  Segment goes 1 → 608 units over 300 patches, each
  split adding a record; that index cost is the price of 1× writes.
- **Error localisation.**  On a fresh segment file the checksum can only point
  at a 1 MiB unit (256× coarser than block's 4 KiB); after fragmentation the
  median segment unit is 239 B and the targeted check is correspondingly cheap
  (27 µs vs 1.8 µs, both far below a full verify).  Block's localisation window
  is constant.
- **Verification.**  Full verify is 4.3 ms (2048 units) for block vs 2.3 ms
  (8 units) for segment on a fresh file; after fragmentation segment's verify
  grows toward block's as units proliferate.

Summary: **block favors bounded unit count, constant localisation, and cheap
survivor re-checksumming at the cost of a chunk-sized RMW per patch; segment
favors minimal write amplification and honest byte-exact units at the cost of
large read-modify work and index fragmentation.**

## Limits

- Payload is append-only; superseded bytes stay in the data file until the
  caller rewrites it.  `superseded_bytes()` reports them.  Automatic
  compaction is deliberately omitted because a background rewrite would race
  lock-free cross-process readers.
- Index log grows with transactions; it is the source of truth on reopen.
- No multi-writer support; one writer per file, enforced with `flock`.
- The data file is not `ftruncate`d down when truncation removes trailing
  payload (old bytes remain, unreferenced, past the high-water mark).
