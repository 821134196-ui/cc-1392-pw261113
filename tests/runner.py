"""A tiny, dependency-free test runner with the subset of pytest we use.

Test modules are ordinary functions decorated with ``@case`` and optionally
``@parametrize(...)``.  Fixtures ``make_file`` and ``tmp_path`` are injected by
parameter name.  ``raises`` is a context manager for expected exceptions.

    python3 -m tests.runner              # every test module
    python3 -m tests.runner test_core    # just one module
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import pathlib
import shutil
import sys
import tempfile
import traceback

_CASES = []
_HERE = os.path.dirname(os.path.abspath(__file__))


class raises:
    """Assert that the block raises ``exc`` (a class or tuple of classes)."""

    def __init__(self, exc) -> None:
        self.exc = exc
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            raise AssertionError(
                f"expected {getattr(self.exc, '__name__', self.exc)}, nothing raised")
        if issubclass(exc_type, self.exc):
            self.value = exc
            return True
        return False                      # unexpected exception propagates


def case(fn):
    """Mark a test function.  Registration happens at module-load time."""
    return fn


def parametrize(name, values):
    """Attach a parameter dimension.  Stacked decorators multiply out."""
    def decorate(fn):
        existing = getattr(fn, "_params", [{}])
        fn._params = [dict(base, **{name: v}) for base in existing for v in values]
        return fn
    return decorate


def reference(ops):
    """Apply ``(offset, bytes)`` and ``("truncate", n)`` ops to a bytearray."""
    buf = bytearray()
    for op in ops:
        if op[0] == "truncate":
            new = op[1]
            if new <= len(buf):
                del buf[new:]
            else:
                buf.extend(b"\x00" * (new - len(buf)))
            continue
        off, data = op
        end = off + len(data)
        if end > len(buf):
            buf.extend(b"\x00" * (end - len(buf)))
        buf[off:end] = data
    return bytes(buf)


class FileFactory:
    def __init__(self, root: str) -> None:
        self.root = root
        self.created = []

    def __call__(self, name="f", granularity="block", chunk_size=4096, fill=0):
        from sparsefile import SparseFile
        path = os.path.join(self.root, name)
        f = SparseFile.create(path, chunk_size=chunk_size,
                              granularity=granularity, fill=fill)
        self.created.append(f)
        return f

    def cleanup(self) -> None:
        for f in self.created:
            try:
                f.close()
            except Exception:             # noqa: BLE001 - best effort
                pass


def _run(fn, kwargs) -> None:
    root = tempfile.mkdtemp(prefix="sparsefile-test-")
    factory = FileFactory(root)
    provided = {"make_file": factory, "tmp_path": pathlib.Path(root), **kwargs}
    try:
        fn(**{name: provided[name] for name in inspect.signature(fn).parameters})
    finally:
        factory.cleanup()
        shutil.rmtree(root, ignore_errors=True)


def _load(modules) -> None:
    names = []
    if modules:
        names = [m if m.startswith("test_") else f"test_{m}" for m in modules]
        names = [n[:-3] if n.endswith(".py") else n for n in names]
    else:
        for entry in sorted(os.listdir(_HERE)):
            if entry.startswith("test_") and entry.endswith(".py"):
                names.append(entry[:-3])
    for name in names:
        spec = importlib.util.spec_from_file_location(
            f"tests.{name}", os.path.join(_HERE, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"tests.{name}"] = mod
        spec.loader.exec_module(mod)
        for attr, obj in vars(mod).items():
            if attr.startswith("test_") and callable(obj) and not isinstance(obj, type):
                for kwargs in getattr(obj, "_params", [{}]):
                    tag = (",".join(f"{k}={v}" for k, v in sorted(kwargs.items()))
                           or None)
                    _CASES.append((obj, dict(kwargs), tag))


def main(argv) -> int:
    _load(argv)
    failures = []
    seen = []
    for fn, kwargs, tag in _CASES:
        label = f"{fn.__module__.split('.')[-1]}::{fn.__name__}"
        if tag:
            label += f"[{tag}]"
        seen.append(label)
        try:
            _run(fn, kwargs)
        except Exception:                 # noqa: BLE001
            failures.append((label, traceback.format_exc()))
    if failures:
        for label, tb in failures:
            print(f"FAIL {label}\n{tb}")
        print(f"{len(failures)} failed, {len(seen) - len(failures)} passed")
        return 1
    print(f"{len(seen)} passed")
    return 0


if __name__ == "__main__":
    # Running via ``python -m tests.runner`` executes this file as ``__main__``
    # while the test modules import ``tests.runner``; re-enter through the
    # canonical module so @case/@parametrize register into a single list.
    import tests.runner as _canonical
    sys.exit(_canonical.main(sys.argv[1:]))
