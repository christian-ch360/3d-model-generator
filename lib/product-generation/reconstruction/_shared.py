"""Shared bit-packing helpers for the reconstruction pipeline's mask grids.

Not vendored -- new code, factored out once a third script
(detect_components.py) needed the same unpack routine already duplicated
between extract_silhouette.py and build_hull_descriptor.py.
"""

from __future__ import annotations

import base64


def pack_bits(bits: list[bool]) -> str:
    byte_values = bytearray((len(bits) + 7) // 8)
    for i, bit in enumerate(bits):
        if bit:
            byte_values[i // 8] |= 1 << (i % 8)
    return base64.b64encode(bytes(byte_values)).decode("ascii")


def unpack_bits(data_b64: str, width: int, height: int) -> list[list[bool]]:
    raw = base64.b64decode(data_b64)
    grid: list[list[bool]] = []
    for gy in range(height):
        row: list[bool] = []
        for gx in range(width):
            index = gy * width + gx
            on = (raw[index // 8] >> (index % 8)) & 1 == 1
            row.append(on)
        grid.append(row)
    return grid
