"""In-memory per-date tensor storage."""
from __future__ import annotations

import numpy as np


class ChunkedTensor:
    """Read an arbitrary batch from per-date arrays without a full-window copy."""

    def __init__(self, chunks):
        self.chunks = tuple(chunks)
        self.ends = np.cumsum([len(chunk) for chunk in chunks], dtype=np.int64)
        self.starts = np.concatenate(([0], self.ends[:-1]))
        self.shape = (int(self.ends[-1]), *chunks[0].shape[1:])
        self.ndim = len(self.shape)
        self.dtype = chunks[0].dtype

    def __len__(self):
        return self.shape[0]

    @property
    def nbytes(self):
        return sum(chunk.nbytes for chunk in self.chunks)

    def __getitem__(self, rows):
        scalar = np.isscalar(rows)
        if isinstance(rows, slice):
            start, stop, step = rows.indices(len(self))
            if step == 1 and start < stop:
                chunk = np.searchsorted(self.ends, start, side="right")
                if stop <= self.ends[chunk]:
                    offset = self.starts[chunk]
                    return self.chunks[chunk][start - offset:stop - offset]
            rows = np.arange(start, stop, step)
        rows = np.atleast_1d(rows)
        if rows.dtype == bool:
            if len(rows) != len(self):
                raise IndexError("invalid tensor mask length")
            rows = np.flatnonzero(rows)
        rows = np.where(rows < 0, rows + len(self), rows).astype(np.int64, copy=False)
        if not len(rows):
            return np.empty((0, *self.shape[1:]), dtype=self.dtype)
        if rows.min() < 0 or rows.max() >= len(self):
            raise IndexError("tensor row index out of bounds")
        day_ids = np.searchsorted(self.ends, rows, side="right")
        if day_ids.min() == day_ids.max():
            index = day_ids[0]
            result = self.chunks[index][rows - self.starts[index]]
            return result[0] if scalar else result
        result = np.empty((len(rows), *self.shape[1:]), dtype=self.dtype)
        for index in np.unique(day_ids):
            selected = np.flatnonzero(day_ids == index)
            result[selected] = self.chunks[index][rows[selected] - self.starts[index]]
        return result


class MemoryTensorSpool:
    """Retain prepared date tensors in RAM for all epochs in the window."""

    def __init__(self, preserve_dtype=()):
        self.preserve_dtype = frozenset(preserve_dtype)
        self.chunks = {}
        self.maps = {}

    def append(self, tensors):
        if self.chunks and set(tensors) != set(self.chunks):
            raise ValueError("tensor branches changed within a bundle")
        for key, values in tensors.items():
            array = np.asarray(values, dtype=None if key in self.preserve_dtype else "float32")
            chunks = self.chunks.setdefault(key, [])
            if chunks and (chunks[0].shape[1:] != array.shape[1:] or chunks[0].dtype != array.dtype):
                raise ValueError(f"tensor shape or dtype changed for {key}")
            chunks.append(array)

    def finish(self):
        for key, chunks in self.chunks.items():
            self.maps[key] = chunks[0] if len(chunks) == 1 else ChunkedTensor(chunks)
        self.chunks.clear()
        return self.maps

    def close(self):
        self.chunks.clear()
        self.maps.clear()
