"""Append token boundaries to a materialized subchunk offsets file."""

from collections.abc import Iterable
from operator import index
from pathlib import Path

import numpy as np
from npy_append_array import NpyAppendArray, ensure_appendable


def append_subchunk_offsets(
    offsets_path: str | Path, token_counts: Iterable[int]
) -> int:
    """Append one boundary per new subchunk and return the final token count.

    The caller must serialize writes to the artifact and reopen any existing
    memory maps after updating its metadata.
    """
    path = Path(offsets_path).resolve(strict=True)
    offsets = np.load(path, mmap_mode="r", allow_pickle=False)
    dtype = offsets.dtype
    if (
        offsets.ndim != 1
        or dtype.kind != "i"
        or dtype.itemsize != 8
        or not offsets.size
    ):
        raise ValueError("expected a nonempty one-dimensional int64 offsets array")
    total = int(offsets[-1])
    if (
        offsets[0] != 0
        or total < 0
        or path.stat().st_size != offsets.offset + offsets.nbytes
    ):
        raise ValueError("invalid subchunk offsets file")
    del offsets

    boundaries = []
    for count in token_counts:
        if isinstance(count, (bool, np.bool_)):
            raise TypeError("token counts must be integers")
        count = index(count)
        if count < 0:
            raise ValueError("token counts must be nonnegative")
        total += count
        boundaries.append(total)
    if boundaries:
        new_offsets = np.asarray(boundaries, dtype=dtype)
        ensure_appendable(path)
        with NpyAppendArray(path) as writer:
            writer.append(new_offsets)
    return total
