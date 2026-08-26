#!/usr/bin/env python3
"""Phase 4 (part 1) of the deterministic multi-view reconstruction
pipeline: turn Phase 2 silhouettes + Phase 3 dimensions into a
`visualHull` descriptor that the VENDORED, unmodified
forge/stage3_build/visual_hull.py can carve.

Not vendored -- new code. It does no carving itself; it only builds the
input `carve_visual_hull` already knows how to consume (see that module's
docstring for the carve algorithm and its documented limitations).

SCOPE, STATED PLAINLY: visual_hull.py's descriptor takes at most one mask
per world axis (front/side/top -- see VALID_VISUAL_HULL_AXES). This
pipeline collects four required side views (front/back/left/right) plus
optional top/bottom, which is one MORE view per axis pair than the hull
carver accepts. Rather than inventing an unverified mirror-and-merge
scheme for combining front+back (or left+right) into a single mask --
which, if the assumed chirality were wrong, would silently corrupt every
carve with no way to detect it from the data alone -- this first pass uses
exactly one view per axis:

    front -> "front" axis (world X/Y)
    left  -> "side"  axis (world Z/Y)
    top   -> "top"   axis (world X/Z), only if provided

back/right/bottom are not discarded: Phase 3 already used them for
cross-view consistency checks (frontBackHeightDelta, leftRightHeightDelta,
topRatioVsDerivedRatioDelta), and that consistency score becomes each
axis's `confidence` here. Fusing both sides of each axis into a tighter
single mask is exactly the kind of refinement later phases can add without
changing this descriptor's shape.

Each contributing view's mask is built by cropping its Phase 2 mask grid
to its own bounding box (already computed) and resampling that crop to a
fixed square -- since the shared `bounds` box handed to the carver is
itself sized from Phase 3's dimensions, which were derived from these same
per-view bounding boxes, a bbox-cropped mask fills that shared box by
construction (up to the averaging Phase 3 does between paired axes).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

MASK_SIZE = 48
HULL_RESOLUTION = 24
DEFAULT_CONFIDENCE = 0.7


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


def crop_and_resample_mask(record: dict[str, Any], mask_size: int) -> list[str]:
    grid_info = record["grid"]
    grid_w, grid_h = grid_info["width"], grid_info["height"]
    grid = unpack_bits(grid_info["data"], grid_w, grid_h)

    bbox = record["bboxNormalized"]
    x0 = max(0, int(bbox["x"] * grid_w))
    y0 = max(0, int(bbox["y"] * grid_h))
    crop_w = max(1, int(bbox["width"] * grid_w))
    crop_h = max(1, int(bbox["height"] * grid_h))

    rows: list[str] = []
    for out_y in range(mask_size):
        source_y = min(grid_h - 1, y0 + int((out_y + 0.5) * crop_h / mask_size))
        chars = []
        for out_x in range(mask_size):
            source_x = min(grid_w - 1, x0 + int((out_x + 0.5) * crop_w / mask_size))
            chars.append("1" if grid[source_y][source_x] else "0")
        rows.append("".join(chars))
    return rows


def confidence_from_delta(delta: float | None) -> float:
    if delta is None:
        return DEFAULT_CONFIDENCE
    return round(max(0.0, 1.0 - min(1.0, delta * 2)), 4)


def build_descriptor(
    front: dict[str, Any],
    left: dict[str, Any],
    top: dict[str, Any] | None,
    dimensions: dict[str, Any],
    consistency: dict[str, float],
    mask_size: int,
    resolution: int,
) -> dict[str, Any]:
    half_w = dimensions["width"] / 2
    half_h = dimensions["height"] / 2
    half_d = dimensions["depth"] / 2

    views = [
        {
            "axis": "front",
            "confidence": confidence_from_delta(consistency.get("frontBackHeightDelta")),
            "mask": crop_and_resample_mask(front, mask_size),
        },
        {
            "axis": "side",
            "confidence": confidence_from_delta(consistency.get("leftRightHeightDelta")),
            "mask": crop_and_resample_mask(left, mask_size),
        },
    ]
    if top is not None:
        views.append(
            {
                "axis": "top",
                "confidence": confidence_from_delta(consistency.get("topRatioVsDerivedRatioDelta")),
                "mask": crop_and_resample_mask(top, mask_size),
            }
        )

    return {
        "projection": "orthographic",
        "boundsSpace": "component-local",
        "bounds": {"min": [-half_w, -half_h, -half_d], "max": [half_w, half_h, half_d]},
        "resolution": resolution,
        "triangleBudget": resolution**3 * 12,
        "views": views,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True, help="Phase 2 silhouette JSON for the front view")
    parser.add_argument("--left", type=Path, required=True, help="Phase 2 silhouette JSON for the left view")
    parser.add_argument("--top", type=Path, default=None, help="Phase 2 silhouette JSON for the top view, if provided")
    parser.add_argument("--alignment", type=Path, required=True, help="Phase 3 alignment.json")
    parser.add_argument("--mask-size", type=int, default=MASK_SIZE)
    parser.add_argument("--resolution", type=int, default=HULL_RESOLUTION)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        front = json.loads(args.front.read_text())
        left = json.loads(args.left.read_text())
        top = json.loads(args.top.read_text()) if args.top else None
        alignment = json.loads(args.alignment.read_text())
        descriptor = build_descriptor(
            front,
            left,
            top,
            alignment["dimensions"],
            alignment["consistency"],
            args.mask_size,
            args.resolution,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(descriptor, indent=2, ensure_ascii=False))

    if args.json:
        print(json.dumps(descriptor, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
