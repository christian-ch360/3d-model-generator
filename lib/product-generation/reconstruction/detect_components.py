#!/usr/bin/env python3
"""Phase 5 of the deterministic multi-view reconstruction pipeline:
structural component candidate detection.

Not vendored -- new code, operating on a single view's Phase 2 silhouette
mask grid. No image decoding, no semantic classification.

WHAT THIS DOES NOT CLAIM: it does not know what a detected region IS. It
cannot say "this is a handle" or "this is a strap" -- that would require
either a labeled model or genuine object understanding, neither of which
this deterministic pipeline has. What it CAN do, with plain morphology, is
notice that some parts of a silhouette are thin/protruding relative to the
object's main mass and report those as unlabeled "structural component
candidates" -- geometry a later, more capable phase (or a human) could
classify, position as separate sub-meshes, or ignore.

METHOD (classical morphological opening, applied to the boolean mask):
  1. Erode the mask by `radius` grid cells: a cell survives only if every
     cell in a (2*radius+1)-square around it is also foreground. This
     shrinks the whole silhouette and, at a big enough radius, erases
     anything narrower than ~2*radius cells outright -- typically straps,
     handles, thin hardware -- while a solid main body survives as a
     smaller copy of itself.
  2. Dilate that eroded result by the same radius (a cell is foreground if
     ANY cell in the same neighborhood was foreground after erosion). This
     restores the surviving main body to roughly its original size and
     shape. Erode-then-dilate is the standard "opening" operation; the net
     effect is "the main body, with thin protrusions removed."
  3. residual = original AND NOT opened. What's left is exactly the thin
     protrusions that didn't survive step 1 -- the component candidates.
  4. Label residual's 4-connected blobs. Blobs smaller than
     `min_area_fraction` of the view's own foreground area are treated as
     mask noise (a jagged silhouette edge, not a real appendage) and
     dropped.

`radius` is a blunt, single-parameter knob: too small and real appendages
survive the opening (nothing detected); too large and part of the main
body itself gets shaved off (false detections, or a legitimate protrusion
merged into "the body"). The default is tuned as a fraction of the mask's
own bounding-box size specifically so it scales with how zoomed-in the
photo is, not a fixed pixel count.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import unpack_bits  # noqa: E402

DEFAULT_RADIUS_FRACTION = 0.06  # of the mask's own bbox short side
MIN_RADIUS = 1
MAX_RADIUS = 6
MIN_AREA_FRACTION = 0.005  # of the view's own foreground pixel count


def erode(mask: list[list[bool]], radius: int) -> list[list[bool]]:
    height = len(mask)
    width = len(mask[0]) if height else 0
    out = [[False] * width for _ in range(height)]
    for y in range(height):
        y0, y1 = max(0, y - radius), min(height - 1, y + radius)
        for x in range(width):
            if not mask[y][x]:
                continue
            x0, x1 = max(0, x - radius), min(width - 1, x + radius)
            survives = True
            for ny in range(y0, y1 + 1):
                row = mask[ny]
                for nx in range(x0, x1 + 1):
                    if not row[nx]:
                        survives = False
                        break
                if not survives:
                    break
            out[y][x] = survives
    return out


def dilate(mask: list[list[bool]], radius: int) -> list[list[bool]]:
    height = len(mask)
    width = len(mask[0]) if height else 0
    out = [[False] * width for _ in range(height)]
    for y in range(height):
        y0, y1 = max(0, y - radius), min(height - 1, y + radius)
        for x in range(width):
            hit = False
            for ny in range(y0, y1 + 1):
                row = mask[ny]
                for nx in range(max(0, x - radius), min(width - 1, x + radius) + 1):
                    if row[nx]:
                        hit = True
                        break
                if hit:
                    break
            out[y][x] = hit
    return out


def connected_components(mask: list[list[bool]]) -> list[list[tuple[int, int]]]:
    height = len(mask)
    width = len(mask[0]) if height else 0
    seen = [[False] * width for _ in range(height)]
    components: list[list[tuple[int, int]]] = []
    for sy in range(height):
        for sx in range(width):
            if not mask[sy][sx] or seen[sy][sx]:
                continue
            stack = [(sy, sx)]
            seen[sy][sx] = True
            cells: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                cells.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and mask[ny][nx] and not seen[ny][nx]:
                        seen[ny][nx] = True
                        stack.append((ny, nx))
            components.append(cells)
    return components


def detect(record: dict[str, Any]) -> dict[str, Any]:
    grid_info = record["grid"]
    width, height = grid_info["width"], grid_info["height"]
    mask = unpack_bits(grid_info["data"], width, height)

    bbox_px = record["bbox"]
    source_w, source_h = record["sourceWidth"], record["sourceHeight"]
    bbox_short_side_cells = min(bbox_px["width"] / source_w * width, bbox_px["height"] / source_h * height)
    radius = max(MIN_RADIUS, min(MAX_RADIUS, round(bbox_short_side_cells * DEFAULT_RADIUS_FRACTION)))

    opened = dilate(erode(mask, radius), radius)
    residual = [[mask[y][x] and not opened[y][x] for x in range(width)] for y in range(height)]

    total_foreground = sum(1 for row in mask for on in row if on)
    min_area = max(1, round(total_foreground * MIN_AREA_FRACTION))

    components = []
    for cells in connected_components(residual):
        if len(cells) < min_area:
            continue
        ys = [c[0] for c in cells]
        xs = [c[1] for c in cells]
        y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
        components.append(
            {
                "areaFraction": round(len(cells) / max(1, total_foreground), 4),
                "bboxNormalized": {
                    "x": round(x0 / width, 4),
                    "y": round(y0 / height, 4),
                    "width": round((x1 - x0 + 1) / width, 4),
                    "height": round((y1 - y0 + 1) / height, 4),
                },
                "centroidNormalized": {
                    "x": round((sum(xs) / len(xs) + 0.5) / width, 4),
                    "y": round((sum(ys) / len(ys) + 0.5) / height, 4),
                },
            }
        )
    components.sort(key=lambda c: c["areaFraction"], reverse=True)

    return {
        "slot": record["slot"],
        "openingRadiusGridCells": radius,
        "componentCandidates": components,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("silhouette", type=Path, help="Phase 2 silhouette JSON record")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        record = json.loads(args.silhouette.read_text())
        result = detect(record)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    if args.json:
        print(json.dumps(result, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
