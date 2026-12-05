"""Benchmark block vs. segment checksum granularity on real files.

Measured per granularity, on real files in a temp directory:

* **rewrite amplification** -- new payload bytes written per overwrite of
  ``k`` bytes.  Block granularity pays a read-modify-write of up to two
  aligned chunks; segment granularity writes exactly ``k`` new bytes.
* **read amplification** -- bytes re-read to re-checksum the surviving parts
  of a unit a partial overwrite split.  Block pays at most two chunks;
  segment pays the prefix/suffix of whatever unit it hit, which can be huge
  for a freshly written file.
* **descriptor growth** -- checksum units (and thus index records) after a
  run of overwrites.  Block is bounded by the number of chunks; segment grows
  by two per split.
* **error localisation** -- flip one payload byte, see how large a window the
  checksum can point at, and how much work a targeted ``check_ranges`` does
  versus a full ``verify``.  Measured both on a fresh file (segment units are
  large) and after fragmentation (segment units are small and block is
  unchanged).
* **verification cost** -- time for a full ``verify()`` of the final state.

Each overwrite size is measured on a fresh file so the numbers are not
conflated.  Run::

    python3 -m bench.bench
    python3 -m bench.bench --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import tempfile
import time

from sparsefile import SparseFile

CHUNK = 4096
FILE_SIZE = 8 * 1024 * 1024          # 8 MiB = 2048 chunks
BUILD_BLOCK = 1 << 20
OVERWRITES = 300
OVERWRITE_SIZES = [8, 64, 512, 4096]
FILL_BYTE = 0xA5


def _allocated(path: str) -> int:
    return os.stat(path).st_blocks * 512


def _timeit(fn, repeat=3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _build(f: SparseFile) -> None:
    for off in range(0, FILE_SIZE, BUILD_BLOCK):
        f.write(off, bytes([FILL_BYTE]) * BUILD_BLOCK)


def _overwrite_run(f: SparseFile, rng: random.Random, size: int, count: int) -> dict:
    written = []
    read_amp = []
    units_at = []
    for i in range(count):
        off = rng.randrange(0, FILE_SIZE - size)
        data = bytes([rng.randrange(1, 256)]) * size
        s0 = f.stats()
        f.write(off, data)
        s1 = f.stats()
        written.append(s1["high_water"] - s0["high_water"])
        read_amp.append(s1["checksum_read_bytes"] - s0["checksum_read_bytes"])
        if i in (0, 9, 49, 99, 199, count - 1):
            units_at.append((i + 1, s1["checksum_units"]))
    return {
        "payload_written_mean": statistics.mean(written),
        "payload_written_max": max(written),
        "payload_amplification": statistics.mean(written) / size,
        "read_amplification": statistics.mean(read_amp) / size,
        "read_mean": statistics.mean(read_amp),
        "read_max": max(read_amp),
        "units_after": f.stats()["checksum_units"],
        "units_growth": units_at,
    }


def _localise(f: SparseFile, rng: random.Random) -> dict:
    """Flip one payload byte; report how precisely the checksum localises it."""
    extents = list(f.units())
    target = rng.randrange(len(extents))
    start, end, data_off, _crc = extents[target]
    victim = data_off + max(0, (end - start) // 2 - 1)
    fd = os.open(f.path, os.O_RDWR)
    try:
        orig = os.pread(fd, 1, victim)
        os.pwrite(fd, bytes([orig[0] ^ 0x01]), victim)
    finally:
        os.close(fd)

    full = f.verify()
    assert not full.ok, "flip should be detected"
    bad = full.bad[0]

    # A targeted range around the damage must find exactly that unit and
    # nothing outside it.
    targeted = f.check_ranges(bad.start, bad.end)
    assert len(targeted) == 1 and targeted[0].start == bad.start
    before = f.check_ranges(0, bad.start) if bad.start else []
    after = f.check_ranges(bad.end, f.size) if bad.end < f.size else []
    assert not before and not after, (before, after)

    fd = os.open(f.path, os.O_RDWR)
    try:
        os.pwrite(fd, orig, victim)
    finally:
        os.close(fd)
    assert f.verify().ok, "restore should clear the damage"

    units = [e.end - e.start for e in f.view.extents]
    units.sort()
    return {
        "unit_length": bad.length,
        "unit_fraction": bad.length / f.size,
        "unit_count": len(units),
        "unit_min": units[0],
        "unit_median": units[len(units) // 2],
        "unit_p90": units[int(len(units) * 0.9)],
        "unit_max": units[-1],
        "full_verify_units": full.units,
        "targeted_bytes": bad.length,
        "targeted_us": _timeit(lambda: f.check_ranges(bad.start, bad.end), 20) * 1e6,
    }


def run_variant(granularity: str, workdir: str) -> dict:
    out = {"granularity": granularity, "chunk_size": CHUNK,
           "file_size": FILE_SIZE, "overwrites": OVERWRITES}

    # 1. Fresh file: error localisation while segment units are still large.
    path = os.path.join(workdir, f"{granularity}-fresh")
    f = SparseFile.create(path, chunk_size=CHUNK, granularity=granularity)
    try:
        _build(f)
        out["fresh"] = {
            "units": f.stats()["checksum_units"],
            "allocated": _allocated(path),
            "verify_us": _timeit(f.verify) * 1e6,
            "read_us": _timeit(lambda: f.read(0, f.size)) * 1e6,
            "localisation": _localise(f, random.Random(7)),
        }
    finally:
        f.close()

    # 2. One overwrite size per fresh file, then localisation on the
    #    fragmented state.
    rng = random.Random(1234)
    out["overwrite"] = {}
    for size in OVERWRITE_SIZES:
        path = os.path.join(workdir, f"{granularity}-{size}")
        f = SparseFile.create(path, chunk_size=CHUNK, granularity=granularity)
        try:
            _build(f)
            run = _overwrite_run(f, random.Random(size), size, OVERWRITES)
            run["superseded"] = f.superseded_bytes()
            run["data_file_size"] = os.stat(path).st_size
            run["data_file_allocated"] = _allocated(path)
            run["index_file_size"] = os.stat(path + ".idx").st_size
            run["verify_us"] = _timeit(f.verify) * 1e6
            if size == 8:
                run["localisation_fragmented"] = _localise(f, random.Random(9))
            out["overwrite"][size] = run
        finally:
            f.close()
    return out


def print_table(results) -> None:
    for r in results:
        print(f"\n=== {r['granularity']} (chunk={r['chunk_size']}, "
              f"file={r['file_size']:,} B) ===")
        fresh = r["fresh"]
        print(f"  fresh: units {fresh['units']:,}, "
              f"allocated {fresh['allocated']:,} B, "
              f"verify {fresh['verify_us']/1000:.1f} ms, "
              f"full verified read {fresh['read_us']/1000:.1f} ms")
        loc = fresh["localisation"]
        print(f"  fresh localisation: damaged unit {loc['unit_length']:,} B "
              f"({loc['unit_fraction']:.3%} of file); units "
              f"min {loc['unit_min']:,} / median {loc['unit_median']:,} / "
              f"p90 {loc['unit_p90']:,} / max {loc['unit_max']:,}; "
              f"targeted check {loc['targeted_us']:.1f} us")
        print(f"  {'overwrite':>10} {'new payload':>12} {'amp':>7} "
              f"{'RMW read':>12} {'read amp':>9} {'units':>8} {'verify':>9}")
        for size, m in r["overwrite"].items():
            print(f"  {size:>10,} {m['payload_written_mean']:>12,.0f} "
                  f"{m['payload_amplification']:>6.2f}x "
                  f"{m['read_mean']:>12,.0f} "
                  f"{m['read_amplification']:>8.1f}x "
                  f"{m['units_after']:>8,} {m['verify_us']/1000:>7.1f}ms")
        frag = r["overwrite"][8].get("localisation_fragmented")
        if frag:
            print(f"  fragmented localisation: damaged unit {frag['unit_length']:,} B; "
                  f"units median {frag['unit_median']:,}; "
                  f"targeted check {frag['targeted_us']:.1f} us")
        print(f"  units growth (overwrites -> units): " + ", ".join(
            f"{i}->{u:,}" for i, u in r["overwrite"][8]["units_growth"]))


def compare(results) -> None:
    b = next(r for r in results if r["granularity"] == "block")
    s = next(r for r in results if r["granularity"] == "segment")
    print("\n=== comparison ===")
    header = (f"{'overwrite':>9} | {'block write amp':>15} {'segment write amp':>18} | "
              f"{'block read':>11} {'segment read':>13} | {'block units':>11} "
              f"{'segment units':>13}")
    print(header)
    for size in OVERWRITE_SIZES:
        mb, ms = b["overwrite"][size], s["overwrite"][size]
        print(f"{size:>9,} | {mb['payload_amplification']:>14.2f}x "
              f"{ms['payload_amplification']:>17.2f}x | "
              f"{mb['read_mean']:>11,.0f} {ms['read_mean']:>13,.0f} | "
              f"{mb['units_after']:>11,} {ms['units_after']:>13,}")
    print(f"\nsuperseded payload after 300 x 8 B overwrites: "
          f"block {b['overwrite'][8]['superseded']:,} B vs "
          f"segment {s['overwrite'][8]['superseded']:,} B "
          f"({b['overwrite'][8]['superseded'] / max(1, s['overwrite'][8]['superseded']):.1f}x)")
    print(f"data file allocated: block {b['overwrite'][8]['data_file_allocated']:,} B "
          f"vs segment {s['overwrite'][8]['data_file_allocated']:,} B")
    lf_b = b["fresh"]["localisation"]
    lf_s = s["fresh"]["localisation"]
    print(f"error localisation window on a fresh file: "
          f"block {lf_b['unit_length']:,} B vs segment {lf_s['unit_length']:,} B "
          f"({lf_s['unit_length'] / max(1, lf_b['unit_length']):.0f}x coarser)")
    ff_b = b["overwrite"][8]["localisation_fragmented"]
    ff_s = s["overwrite"][8]["localisation_fragmented"]
    print(f"error localisation window after fragmentation: "
          f"block {ff_b['unit_length']:,} B vs segment {ff_s['unit_length']:,} B; "
          f"median unit block {ff_b['unit_median']:,} vs segment {ff_s['unit_median']:,}")
    print(f"full verify: block {b['fresh']['verify_us']/1000:.1f} ms "
          f"({b['fresh']['units']:,} units) vs segment {s['fresh']['verify_us']/1000:.1f} ms "
          f"({s['fresh']['units']:,} units)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)
    workdir = tempfile.mkdtemp(prefix="sparsefile-bench-")
    try:
        results = [run_variant(g, workdir) for g in ("block", "segment")]
        print_table(results)
        compare(results)
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(results, fh, indent=2)
            print(f"\nwrote {args.json}")
        if args.keep:
            print(f"kept files in {workdir}")
        return 0
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
