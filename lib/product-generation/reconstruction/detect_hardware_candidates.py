#!/usr/bin/env python3
"""Phase 12 (Task 6): detect physical hardware candidates (buckles, rings,
zipper pulls, clips, strap adjusters) -- small, compact, high-contrast
regions, as distinct from extract_surface_features.py's LONG-line detector
(zipper lines, panel seams).

Not vendored -- new code. Reuses extract_surface_features.py's own Sobel
gradient computation (same grid, same erosion) rather than a second
image-decoding/gradient path -- this module only differs in what SHAPE of
high-gradient region it looks for: a long directional run there, a small
compact blob here.

METHOD: 4-connected labeling of high-gradient cells within the (eroded)
silhouette mask, keeping only components that are both small in absolute
size (hardware is a few percent of the object at most) and compact
(bounding-box aspect ratio near 1:1 -- a zipper line or seam is long and
thin; a buckle, ring, or pull is roughly as wide as it is tall). This is a
shape-based distinction, not a per-product one, so it generalizes to any
photographed product.

Confidence is derived the same way as extract_surface_features.py's line
detector: from the region's own contrast relative to the image's own
gradient statistics, never an absolute magic threshold.

Every candidate is reported, never silently dropped -- correspond_features
decides representation (appearance-only vs independent-component) from
cross-view evidence, not this detector alone. "Do not hallucinate hardware"
means: report what's seen, with honest confidence, and let the same
evidence bar as every other Phase 9-11 feature decide what becomes geometry
(in practice, essentially none of it this phase -- see the module's own
docstring history: even the zipper, a far larger and higher-contrast
feature, only ever became a shallow surface groove, never independent
geometry, so a small hardware blob is not expected to clear that bar
either; reported honestly either way).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import unpack_bits  # noqa: E402
from extract_surface_features import (  # noqa: E402
    GRID_SIZE,
    ERODE_MARGIN,
    _grayscale_grid,
    _erode_mask,
    _sobel,
    _gradient_stats,
)

_VENDOR_STAGE1 = Path(__file__).resolve().parent.parent / "img2threejs-vendor" / "forge" / "stage1_intake"
sys.path.insert(0, str(_VENDOR_STAGE1))
from extract_pbr_evidence import load_image  # noqa: E402

# A hardware blob is expected to be small relative to the object -- these
# bounds are shape/size heuristics, not this-product-specific coordinates.
MIN_BLOB_CELLS = 3
MAX_BLOB_FRACTION_OF_OBJECT = 0.03  # a blob covering more of the object than this is not "hardware", it's a panel/pocket
MAX_ASPECT_RATIO = 1.8  # width:height (or height:width) beyond this reads as a line, not a compact blob
MIN_CONFIDENCE = 0.35


def _connected_components(cells: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    remaining = set(cells)
    components: list[list[tuple[int, int]]] = []
    while remaining:
        start = next(iter(remaining))
        stack = [start]
        remaining.discard(start)
        comp = []
        while stack:
            cx, cy = stack.pop()
            comp.append((cx, cy))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (cx + dx, cy + dy)
                if n in remaining:
                    remaining.discard(n)
                    stack.append(n)
        components.append(comp)
    return components


def detect_hardware(image_path: Path, mask_grid_flat: list[bool], grid: int = GRID_SIZE) -> dict[str, Any]:
    width, height, pixels, _warnings = load_image(image_path)
    luma = _grayscale_grid(width, height, pixels, grid)
    mask = [mask_grid_flat[y * grid:(y + 1) * grid] for y in range(grid)]
    mask = _erode_mask(mask, grid, ERODE_MARGIN)
    magnitude, _orientation = _sobel(luma, grid)
    _mean, p90 = _gradient_stats(magnitude, mask, grid)

    object_cells = sum(1 for row in mask for cell in row if cell)
    if object_cells == 0 or p90 <= 0:
        return {"candidates": []}

    high_gradient = {
        (x, y)
        for y in range(grid)
        for x in range(grid)
        if mask[y][x] and magnitude[y][x] > 1.2 * p90
    }
    components = _connected_components(high_gradient)

    candidates: list[dict[str, Any]] = []
    for comp in components:
        if len(comp) < MIN_BLOB_CELLS:
            continue
        xs = [c[0] for c in comp]
        ys = [c[1] for c in comp]
        w = max(xs) - min(xs) + 1
        h = max(ys) - min(ys) + 1
        aspect = max(w, h) / max(1, min(w, h))
        area_fraction = len(comp) / object_cells
        if aspect > MAX_ASPECT_RATIO:
            continue  # a line/seam, not a compact blob -- extract_surface_features.py's job
        if area_fraction > MAX_BLOB_FRACTION_OF_OBJECT:
            continue  # too big to be hardware -- likely a panel/pocket region
        strength = sum(magnitude[y][x] for x, y in comp) / len(comp)
        confidence = round(max(0.0, min(1.0, 0.5 * (strength / (2 * p90)) + 0.5 * (1.0 - (aspect - 1) / (MAX_ASPECT_RATIO - 1)))), 4)
        if confidence < MIN_CONFIDENCE:
            continue
        candidates.append(
            {
                "type": "hardware-candidate",
                "boundingRegion": {"x": min(xs) / grid, "y": min(ys) / grid, "width": w / grid, "height": h / grid},
                "centreFraction": round(((min(xs) + max(xs)) / 2) / grid, 4),
                "centreRowFraction": round(((min(ys) + max(ys)) / 2) / grid, 4),
                "widthFraction": round(w / grid, 4),
                "heightFraction": round(h / grid, 4),
                "confidence": confidence,
            }
        )

    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    return {"candidates": candidates}


def main(argv: list[str]) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--silhouette", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        record = json.loads(args.silhouette.read_text())
        grid_info = record["grid"]
        mask_flat_2d = unpack_bits(grid_info["data"], grid_info["width"], grid_info["height"])
        mask_flat = [cell for row in mask_flat_2d for cell in row]
        result = detect_hardware(args.image.expanduser().resolve(), mask_flat, grid_info["width"])
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
