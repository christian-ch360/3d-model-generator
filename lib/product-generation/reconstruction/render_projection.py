#!/usr/bin/env python3
"""Phase 9: project the final mesh orthographically back into each supplied
camera view and compare against that view's own real photographed
silhouette. This is the ground-truth check for reconstruction fidelity --
"mesh validity" (watertight, no self-intersection) says nothing about
whether the mesh looks like the photographed product; this does.

Not vendored -- new code, but reuses the vendored/pipeline building blocks
already used to build the same masks in the first place:
`crop_and_resample_bool_grid`, `iou`, `flip_h`, `flip_v` (build_hull_descriptor.py)
and `_VIEW_AXES` (vendored visual_hull.py) -- so "does the mesh match the
photo" is measured with the exact same axis/crop conventions used to carve
it, not a fresh, potentially-inconsistent projection model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_RECON_ROOT = Path(__file__).resolve().parent
_VENDOR_STAGE3 = _RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "stage3_build"
sys.path.insert(0, str(_VENDOR_STAGE3))
sys.path.insert(0, str(_RECON_ROOT))
from visual_hull import _VIEW_AXES  # noqa: E402
from build_hull_descriptor import crop_and_resample_bool_grid, iou, flip_h, flip_v  # noqa: E402

BoolGrid = list[list[bool]]

# front/left/top are each the PRIMARY view of their axis (build_hull_descriptor.py
# never flips a primary view), so they can be compared directly. back/right/bottom
# are each fused against their primary via a best-of-4-transforms search -- to fairly
# score them without assuming which transform the original fusion happened to pick,
# this module searches the same 4 transforms itself and reports the best IoU.
_SLOT_AXIS = {"front": "front", "back": "front", "left": "side", "right": "side", "top": "top", "bottom": "top"}
_PRIMARY_SLOT = {"front": "front", "back": "front", "left": "side", "right": "side", "top": "top", "bottom": "top"}
_IS_PRIMARY = {"front": True, "back": False, "left": True, "right": False, "top": True, "bottom": False}


def _triangle_rasterize(grid: list[list[bool]], size: int, pts: list[tuple[float, float]]) -> None:
    """Marks `grid` cells whose centre falls inside the 2D triangle `pts`
    (each in [0,1]^2) True. Iterates only the triangle's own pixel bbox."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(min(xs) * size))
    x1 = min(size - 1, int(max(xs) * size))
    y0 = max(0, int(min(ys) * size))
    y1 = min(size - 1, int(max(ys) * size))
    (ax, ay), (bx, by), (cx, cy) = pts
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(denom) < 1e-15:
        return
    for gy in range(y0, y1 + 1):
        py = (gy + 0.5) / size
        for gx in range(x0, x1 + 1):
            px = (gx + 0.5) / size
            w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
            w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
            w3 = 1 - w1 - w2
            if w1 >= -1e-9 and w2 >= -1e-9 and w3 >= -1e-9:
                grid[gy][gx] = True


def project_mesh_to_mask(
    vertices: list[list[float]], indices: list[int], bounds: dict[str, list[float]], axis: str, size: int
) -> BoolGrid:
    """Renders the mesh's silhouette along `axis` ("front"/"side"/"top"),
    in the SAME object-local bounds frame the carve/masks already use, at
    `size`x`size` resolution -- matching _VIEW_AXES's own column/row/flip
    convention exactly so the result lines up with a real photo mask."""
    column_axis, column_flip, row_axis, row_flip = _VIEW_AXES[axis]
    low = bounds["min"]
    high = bounds["max"]
    span_c = high[column_axis] - low[column_axis]
    span_r = high[row_axis] - low[row_axis]

    def to_uv(v: list[float]) -> tuple[float, float]:
        u = (v[column_axis] - low[column_axis]) / span_c if span_c else 0.5
        r = (v[row_axis] - low[row_axis]) / span_r if span_r else 0.5
        if column_flip:
            u = 1.0 - u
        if row_flip:
            r = 1.0 - r
        return u, r

    grid = [[False] * size for _ in range(size)]
    uv = [to_uv(v) for v in vertices]
    for i in range(0, len(indices), 3):
        a, b, c = indices[i], indices[i + 1], indices[i + 2]
        _triangle_rasterize(grid, size, [uv[a], uv[b], uv[c]])
    return grid


def best_iou_against_photo(mesh_mask: BoolGrid, silhouette_record: dict[str, Any], mask_size: int, is_primary: bool) -> dict[str, Any]:
    photo_mask = crop_and_resample_bool_grid(silhouette_record, mask_size)
    if is_primary:
        return {"iou": iou(mesh_mask, photo_mask), "transform": "identity"}
    candidates = {
        "identity": photo_mask,
        "flip-h": flip_h(photo_mask),
        "flip-v": flip_v(photo_mask),
        "flip-both": flip_h(flip_v(photo_mask)),
    }
    best_name, best_score = "identity", -1.0
    for name, candidate in candidates.items():
        score = iou(mesh_mask, candidate)
        if score > best_score:
            best_name, best_score = name, score
    return {"iou": round(best_score, 4), "transform": best_name}


def render_and_compare(
    mesh: dict[str, Any],
    bounds: dict[str, list[float]],
    silhouette_records: dict[str, dict[str, Any]],
    mask_size: int = 48,
) -> dict[str, Any]:
    """`silhouette_records`: {slot: parsed front.json/back.json/... contents}.
    Any missing slot is skipped, not padded with a fabricated score."""
    vertices, indices = mesh["vertices"], mesh["indices"]
    axis_cache: dict[str, BoolGrid] = {}
    per_view: dict[str, Any] = {}
    for slot, record in silhouette_records.items():
        axis = _SLOT_AXIS.get(slot)
        if axis is None:
            continue
        if axis not in axis_cache:
            axis_cache[axis] = project_mesh_to_mask(vertices, indices, bounds, axis, mask_size)
        result = best_iou_against_photo(axis_cache[axis], record, mask_size, _IS_PRIMARY[slot])
        per_view[slot] = {"axis": axis, "iou": result["iou"], "matchedTransform": result["transform"]}

    mean_iou = round(sum(v["iou"] for v in per_view.values()) / len(per_view), 4) if per_view else 0.0
    return {"perView": per_view, "meanIoU": mean_iou, "viewsCompared": list(per_view.keys())}


def main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--descriptor", type=Path, required=True, help="hull descriptor JSON, for object-local bounds")
    parser.add_argument("--silhouettes-dir", type=Path, required=True, help="directory containing <slot>.json silhouette records")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        descriptor = json.loads(args.descriptor.read_text())
        records = {}
        for slot in ("front", "back", "left", "right", "top", "bottom"):
            path = args.silhouettes_dir / f"{slot}.json"
            if path.exists():
                records[slot] = json.loads(path.read_text())
        result = render_and_compare(mesh, descriptor["bounds"], records)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"mean silhouette IoU across {len(result['viewsCompared'])} view(s): {result['meanIoU']}")
        for slot, v in result["perView"].items():
            print(f"  {slot}: IoU={v['iou']} (matched transform: {v['matchedTransform']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
