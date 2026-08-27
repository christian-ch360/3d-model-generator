#!/usr/bin/env python3
"""Phase 4 (part 1) of the deterministic multi-view reconstruction
pipeline: turn Phase 2 silhouettes + Phase 3 dimensions into a
`visualHull` descriptor that the VENDORED, unmodified
forge/stage3_build/visual_hull.py can carve.

Not vendored -- new code. It does no carving itself; it only builds the
input `carve_visual_hull` already knows how to consume (see that module's
docstring for the carve algorithm and its documented limitations).

SCOPE: visual_hull.py's descriptor takes at most one mask per world axis
(front/side/top -- see VALID_VISUAL_HULL_AXES). This pipeline collects
four required side views (front/back/left/right) plus optional top/
bottom, one MORE view per axis pair than the hull carver accepts. Each
axis's mask is therefore a FUSION of both opposing views on that axis
(front+back, left+right, and top+bottom when both are present) rather
than just picking one and discarding the other.

FUSION METHOD (Phase 8 -- this replaced an earlier version that used only
front/left/top and left back/right/bottom as consistency-only): combining
front+back requires knowing how the two photos' horizontal axes relate --
whoever photographed "back" was standing on the opposite side and facing
the opposite direction, so if the shots aren't both taken with a
consistent "which way is the object's own +X" convention, naively
overlaying them mirrors the silhouette wrong and produces a corrupted
fusion with no obvious symptom other than a worse carve. Rather than
hard-coding an assumed convention that could be silently wrong, this
tries all four candidate transforms of the secondary view (identity,
horizontal flip, vertical flip, both) and keeps whichever one has the
highest IoU (intersection over union) against the primary view's own
mask -- i.e., it empirically finds the alignment that makes the two
photos agree, rather than assuming one. The fused mask is the
(transform-corrected) AND of both views: a true silhouette point must
appear as foreground in both, and disagreement is treated as segmentation
noise, not signal (this mirrors carve_visual_hull's own semantics of
ANDing every supplied view together).

Each contributing view's mask is built by cropping its Phase 2 mask grid
to its own bounding box (already computed) and resampling that crop to a
fixed square -- since the shared `bounds` box handed to the carver is
itself sized from Phase 3's dimensions, which were derived from these same
per-view bounding boxes, a bbox-cropped mask fills that shared box by
construction (up to the averaging Phase 3 does between paired axes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import unpack_bits, confidence_from_delta, DEFAULT_CONFIDENCE  # noqa: E402

MASK_SIZE = 48
HULL_RESOLUTION = 48
"""Phase 9: raised from 24. A controlled resolution sweep (24/48/64) against
a real six-view backpack test showed occupied-voxel fraction and overall
proportions essentially unchanged across all three (~52-54%, same w/h/d to
within 2%) -- resolution alone does not recover missing silhouette-invisible
features, confirming the root cause is informational, not a sampling-rate
problem. What resolution DOES change: blocky axis-aligned steps become
visibly smoother curves, and thin disconnected structural fragments (straps)
are represented with more voxels (633/577 at res48 vs ~90 at res24), giving
carve_hull.py's island-bridging more shape to work with. 48 was chosen over
64 as the new default: carve+repair completes in ~0.6s (vs ~1.4s at 64) for
a visibly smoother result, keeping triangle count (~27k) far more modest
than 64's ~49k for a proportionally small further gain. See
EXTENDED_MAX_RESOLUTION in carve_hull.py for why resolutions above the
vendored 32-cap are accepted at all."""
BoolGrid = list[list[bool]]


def crop_and_resample_bool_grid(record: dict[str, Any], mask_size: int) -> BoolGrid:
    grid_info = record["grid"]
    grid_w, grid_h = grid_info["width"], grid_info["height"]
    grid = unpack_bits(grid_info["data"], grid_w, grid_h)

    bbox = record["bboxNormalized"]
    x0 = max(0, int(bbox["x"] * grid_w))
    y0 = max(0, int(bbox["y"] * grid_h))
    crop_w = max(1, int(bbox["width"] * grid_w))
    crop_h = max(1, int(bbox["height"] * grid_h))

    out: BoolGrid = []
    for out_y in range(mask_size):
        source_y = min(grid_h - 1, y0 + int((out_y + 0.5) * crop_h / mask_size))
        row: list[bool] = []
        for out_x in range(mask_size):
            source_x = min(grid_w - 1, x0 + int((out_x + 0.5) * crop_w / mask_size))
            row.append(grid[source_y][source_x])
        out.append(row)
    return out


def grid_to_rows(grid: BoolGrid) -> list[str]:
    return ["".join("1" if v else "0" for v in row) for row in grid]


def flip_h(grid: BoolGrid) -> BoolGrid:
    return [list(reversed(row)) for row in grid]


def flip_v(grid: BoolGrid) -> BoolGrid:
    return list(reversed(grid))


def iou(a: BoolGrid, b: BoolGrid) -> float:
    intersection = 0
    union = 0
    for row_a, row_b in zip(a, b):
        for va, vb in zip(row_a, row_b):
            if va or vb:
                union += 1
                if va and vb:
                    intersection += 1
    return intersection / union if union else 0.0


def fuse_opposing(primary: BoolGrid, secondary: BoolGrid) -> tuple[BoolGrid, str, float]:
    """Find whichever of the four axis-aligned transforms of `secondary`
    best agrees (by IoU) with `primary`, then AND them together. Returns
    (fused_grid, transform_name, achieved_iou) so the caller can report
    which alignment was picked and how well the two views actually agreed
    -- a low IoU even at the best transform is itself useful information
    (inconsistent framing, or a genuinely asymmetric object)."""
    candidates: dict[str, BoolGrid] = {
        "identity": secondary,
        "flip-h": flip_h(secondary),
        "flip-v": flip_v(secondary),
        "flip-both": flip_h(flip_v(secondary)),
    }
    best_name = "identity"
    best_grid = candidates["identity"]
    best_iou = -1.0
    for name, candidate in candidates.items():
        score = iou(primary, candidate)
        if score > best_iou:
            best_name, best_grid, best_iou = name, candidate, score

    fused = [[a and b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(primary, best_grid)]
    return fused, best_name, round(best_iou, 4)


def _canonical_primary(a_grid: BoolGrid, b_grid: BoolGrid) -> bool:
    """Phase 25: decides which of the two opposing-view masks should play
    fuse_opposing's PRIMARY (canonical, un-transformed) role -- a
    deterministic function of the two masks' own CONTENT (lexicographic
    comparison of their row-major boolean sequence), never of which one
    happened to be uploaded first or assigned to which canonical slot
    name.

    WHY THIS IS NECESSARY (Phase 24's own finding): fuse_opposing always
    keeps its `primary` argument's own orientation as the canonical frame
    and only transforms `secondary` to match it. For an axis whose two
    views naturally align via a non-identity transform (left/right's own
    best match here is flip-h), swapping which argument is passed as
    primary produces a genuine MIRROR IMAGE of the fused result -- proven
    algebraically, not just observed: if flip_T(secondary) best matches
    primary, then by flip_T's own involution property (flip_h/flip_v/
    flip_both applied twice each return the original, and IoU is
    flip-invariant: iou(A, flip_T(B)) == iou(flip_T(A), B)), swapping the
    call also swaps which mask gets flip_T applied, and
    flip_T(fuse_opposing(B, A)) == fuse_opposing(A, B) EXACTLY. The two
    orderings are therefore the SAME physical geometry expressed in two
    different (mirror-related) coordinate frames -- a representation
    difference, not a geometry difference (see the Phase 25 report's own
    Task 2/3 analysis) -- but classify_views.py's own within-pair slot
    assignment (which photo becomes canonical "left" vs "right") is
    upload-order-based, so which FRAME got used varied with upload order,
    which then genuinely mismatched against the other axes' own frames
    (front, top) when combined into one 3D occupancy.

    THE FIX: since the frame choice is fundamentally arbitrary (no
    external ground truth says which mirror convention is "true"), make
    it a pure function of the CONTENT of the pair -- entirely
    independent of upload order or slot labeling. Both `[X, Y]` and
    `[Y, X]` calls therefore always designate the SAME physical mask as
    primary, so the fused output is IDENTICAL regardless of which one the
    caller happened to label "primary". This generalizes to all three
    axis pairs uniformly (front/back, left/right, top/bottom), not a
    left/right-specific patch.

    Verified (not merely assumed) on the real six-view fixture: for all
    three axis pairs, this rule happens to already select the SAME member
    as today's own front/left/top-is-always-primary convention (front/
    back and top/bottom's own natural alignment is "identity" regardless
    of which one is primary, so their choice never actually mattered
    before; left/right's own content happens to sort this way for this
    product) -- a real, disclosed coincidence for this fixture, not a
    designed guarantee for every possible product, but it means this fix
    introduces ZERO behavior change for the fixture this whole project has
    been validated against."""
    return a_grid < b_grid


def axis_grid(
    primary: dict[str, Any] | None,
    secondary: dict[str, Any] | None,
    mask_size: int,
) -> tuple[BoolGrid | None, dict[str, Any]]:
    """Build one axis's mask from its primary view and (if present) its
    opposing secondary view, fusing them when both exist. Falls back to
    the secondary alone (no fusion possible) if only it was provided.

    Phase 25: `primary`/`secondary` are the CALLER's argument order, not
    necessarily which mask actually plays fuse_opposing's primary role --
    see _canonical_primary for why that role is now decided by content,
    making the fused result independent of which one the caller passes
    first (fixing the left/right mirroring Phase 24 root-caused)."""
    if primary is None and secondary is None:
        return None, {"fused": False}
    if primary is not None and secondary is not None:
        primary_grid = crop_and_resample_bool_grid(primary, mask_size)
        secondary_grid = crop_and_resample_bool_grid(secondary, mask_size)
        if _canonical_primary(primary_grid, secondary_grid):
            fused, transform, score = fuse_opposing(primary_grid, secondary_grid)
            canonical_role = "primary"
        else:
            fused, transform, score = fuse_opposing(secondary_grid, primary_grid)
            canonical_role = "secondary"
        return fused, {"fused": True, "secondaryTransform": transform, "iou": score, "canonicalRole": canonical_role}
    single = primary if primary is not None else secondary
    return crop_and_resample_bool_grid(single, mask_size), {"fused": False}


def build_descriptor(
    front: dict[str, Any],
    back: dict[str, Any] | None,
    left: dict[str, Any],
    right: dict[str, Any] | None,
    top: dict[str, Any] | None,
    bottom: dict[str, Any] | None,
    dimensions: dict[str, Any],
    consistency: dict[str, float],
    mask_size: int,
    resolution: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    half_w = dimensions["width"] / 2
    half_h = dimensions["height"] / 2
    half_d = dimensions["depth"] / 2

    front_grid, front_fusion = axis_grid(front, back, mask_size)
    side_grid, side_fusion = axis_grid(left, right, mask_size)
    top_grid, top_fusion = axis_grid(top, bottom, mask_size)

    views = [
        {
            "axis": "front",
            "confidence": confidence_from_delta(consistency.get("frontBackHeightDelta")),
            "mask": grid_to_rows(front_grid),
        },
        {
            "axis": "side",
            "confidence": confidence_from_delta(consistency.get("leftRightHeightDelta")),
            "mask": grid_to_rows(side_grid),
        },
    ]
    fusion = {"front": front_fusion, "side": side_fusion}
    if top_grid is not None:
        views.append(
            {
                "axis": "top",
                "confidence": confidence_from_delta(consistency.get("topRatioVsDerivedRatioDelta")),
                "mask": grid_to_rows(top_grid),
            }
        )
        fusion["top"] = top_fusion

    descriptor = {
        "projection": "orthographic",
        "boundsSpace": "component-local",
        "bounds": {"min": [-half_w, -half_h, -half_d], "max": [half_w, half_h, half_d]},
        "resolution": resolution,
        "triangleBudget": resolution**3 * 12,
        "views": views,
    }
    return descriptor, fusion


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True, help="Phase 2 silhouette JSON for the front view")
    parser.add_argument("--back", type=Path, default=None, help="Phase 2 silhouette JSON for the back view, if provided")
    parser.add_argument("--left", type=Path, required=True, help="Phase 2 silhouette JSON for the left view")
    parser.add_argument("--right", type=Path, default=None, help="Phase 2 silhouette JSON for the right view, if provided")
    parser.add_argument("--top", type=Path, default=None, help="Phase 2 silhouette JSON for the top view, if provided")
    parser.add_argument("--bottom", type=Path, default=None, help="Phase 2 silhouette JSON for the bottom view, if provided")
    parser.add_argument("--alignment", type=Path, required=True, help="Phase 3 alignment.json")
    parser.add_argument("--mask-size", type=int, default=MASK_SIZE)
    parser.add_argument("--resolution", type=int, default=HULL_RESOLUTION)
    parser.add_argument("--out", type=Path, required=True, help="path to write the pure visualHull descriptor JSON")
    parser.add_argument("--json", action="store_true", help="print {descriptor, fusion} to stdout")
    args = parser.parse_args(argv)

    try:
        front = json.loads(args.front.read_text())
        back = json.loads(args.back.read_text()) if args.back else None
        left = json.loads(args.left.read_text())
        right = json.loads(args.right.read_text()) if args.right else None
        top = json.loads(args.top.read_text()) if args.top else None
        bottom = json.loads(args.bottom.read_text()) if args.bottom else None
        alignment = json.loads(args.alignment.read_text())
        descriptor, fusion = build_descriptor(
            front,
            back,
            left,
            right,
            top,
            bottom,
            alignment["dimensions"],
            alignment["consistency"],
            args.mask_size,
            args.resolution,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # The descriptor written to --out must stay exactly the shape
    # validate_visual_hull_descriptor accepts -- fusion diagnostics live
    # only in the --json stdout payload, never in this file.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(descriptor, indent=2, ensure_ascii=False))

    if args.json:
        print(json.dumps({"descriptor": descriptor, "fusion": fusion}, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
