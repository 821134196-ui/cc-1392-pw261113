"""Errors raised by :mod:`sparsefile`."""


class SparseFileError(Exception):
    """Base class for every error from this package."""


class OutOfRangeError(SparseFileError, ValueError):
    """A read range lies outside the logical file size."""


class InvalidArgumentError(SparseFileError, ValueError):
    """An argument is malformed (negative offsets, unknown granularity, ...)."""


class IndexCorruptError(SparseFileError):
    """The on-disk index failed its integrity check."""


class ChecksumError(SparseFileError):
    """A unit's bytes did not match its checksum."""


class StaleSnapshotError(SparseFileError):
    """A snapshot refers to data that is no longer readable."""
