"""Чтение и запись формата NPUD (см. src/data.rs).

    "NPUD" | version:u32=1 | count:u32 | dim:u32 | count*dim f32 (LE) | count u8 labels
"""
import struct

import numpy as np


def write_npud(path, x, y):
    x = np.ascontiguousarray(x, dtype="<f4")
    y = np.asarray(y, dtype=np.uint8)
    assert x.ndim == 2 and len(x) == len(y)
    with open(path, "wb") as f:
        f.write(b"NPUD")
        f.write(struct.pack("<III", 1, x.shape[0], x.shape[1]))
        f.write(x.tobytes())
        f.write(y.tobytes())


def read_npud(path):
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != b"NPUD":
        raise ValueError(f"{path}: not an NPUD file")
    version, count, dim = struct.unpack_from("<III", buf, 4)
    if version != 1:
        raise ValueError(f"{path}: unsupported version {version}")
    off = 16
    x = np.frombuffer(buf, dtype="<f4", count=count * dim, offset=off).reshape(count, dim)
    y = np.frombuffer(buf, dtype=np.uint8, count=count, offset=off + 4 * count * dim)
    return x.copy(), y.copy()
