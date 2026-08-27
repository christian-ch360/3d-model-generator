"""Shared bit-packing and small numeric helpers for the reconstruction
pipeline.

Not vendored -- new code, factored out once a third script
(detect_components.py) needed the same unpack routine already duplicated
between extract_silhouette.py and build_hull_descriptor.py.

Phase 19: `relative_delta`/`confidence_from_delta` moved here from
align_views.py/build_hull_descriptor.py respectively for the same reason --
depth_calibration.py needs the identical relative-disagreement-to-confidence
conversion those two modules already used, and duplicating a three-line
formula across a third file is exactly the kind of drift this module exists
to prevent. Neither function's behavior changed in the move.
"""

from __future__ import annotations

import base64

DEFAULT_CONFIDENCE = 0.7


def relative_delta(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / denom


def confidence_from_delta(delta: float | None) -> float:
    if delta is None:
        return DEFAULT_CONFIDENCE
    return round(max(0.0, 1.0 - min(1.0, delta * 2)), 4)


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
