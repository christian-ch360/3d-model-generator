#!/usr/bin/env python3
"""Phase 19: physical depth calibration.

Phase 18's full-pipeline audit found that align_views.py's legacy width:depth
derivation (mean front/back bbox width vs. mean left/right bbox width)
disagrees IN DIRECTION with two independent measurements of the same
physical quantity on the real test fixture: the top/bottom views' own
direct footprint ratio (1.50 / 1.98, both "wider than deep"), and the
voxel-occupancy footprint the fused masks actually produce (1.06-1.43,
also "wider than deep") -- while the legacy method claims 0.925 ("deeper
than wide"). Crucially, per-axis silhouette IoU cannot detect this: both
the photo-crop and the mesh-projection normalize each axis to [0,1]
independently of the physical bounds, so the metric this project has used
throughout is mathematically blind to a wrong width:depth ratio (see
Phase 18's own diagnostic-only experiment, where correcting depth by 38%
left every per-view IoU byte-identical).

This module estimates a calibrated depth from the strongest available
evidence, in a principled hierarchy, and refuses to trust it blindly:

    PRIMARY:   top-view direct footprint
    SECONDARY: bottom-view direct footprint (combined with top via a
               robust estimator when both are present)
    TERTIARY:  voxel-occupancy footprint (only when neither top nor
               bottom is available -- computed BEFORE any calibrated
               bounds exist, which is possible because the ratio it
               measures is bounds-invariant; see _voxel_footprint_ratio)
    FALLBACK:  the legacy front/back-vs-left/right derivation

Whatever candidate the hierarchy picks (except the voxel tier itself) is
cross-checked against the voxel-occupancy footprint before being trusted;
if the two disagree by more than CALIBRATION_SANITY_THRESHOLD, this
module falls back to the legacy value and reports why, rather than
forcing an inconsistent correction into production (Phase 19's own
explicit instruction: "do not make the system fragile").

Reuses, never duplicates, the existing geometry pipeline: build_hull_
descriptor.axis_grid/grid_to_rows (per-axis opposing-view fusion),
carve_hull.compute_occupancy/resolve_diagonal_ambiguities (voxel
occupancy), reconstruct_components.find_connected_components (body-vs-
island separation) -- the same functions carve_hull.py itself calls in
production, just run once, cheaply, at a lower probe resolution, against
a NOMINAL unit bounding box (see _voxel_footprint_ratio's docstring for
why the box's absolute size doesn't matter for this measurement).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import relative_delta, confidence_from_delta, DEFAULT_CONFIDENCE  # noqa: E402
from build_hull_descriptor import MASK_SIZE, axis_grid, grid_to_rows  # noqa: E402
from carve_hull import compute_occupancy, resolve_diagonal_ambiguities  # noqa: E402
from reconstruct_components import find_connected_components  # noqa: E402

# Same physical quantity, same justified bound as align_views.py's own
# FOOTPRINT_RATIO_WARNING_THRESHOLD (top/bottom-vs-derived-ratio disagreement)
# -- kept as its own constant here (rather than imported) because align_views
# imports FROM this module; duplicating one float literal, with this comment
# pointing at its sibling, is preferable to a real import cycle.
CALIBRATION_SANITY_THRESHOLD = 0.35

# A voxel-tier estimate is real evidence but weaker than a direct photograph
# (it is an indirect consequence of the SAME front/back/left/right masks the
# legacy method already uses, just combined differently) -- discounted
# relative to DEFAULT_CONFIDENCE rather than treated as equally strong.
VOXEL_TIER_CONFIDENCE_FACTOR = 0.8

# Cheap probe resolution for the bounds-invariant voxel-footprint estimate --
# independent of (and far below) the production carve resolution (48); this
# only needs a stable width:depth voxel-count ratio, not a good mesh.
PROBE_RESOLUTION = 24

# A degenerate (near-zero-area) foreground bbox -- an empty/malformed mask,
# or admission having failed upstream -- is not usable evidence: below this,
# view_footprint returns None rather than a ratio computed from a division
# floored at 1e-9, which would otherwise produce a wildly out-of-range
# "valid-looking" number (e.g. depth_raw in the billions) instead of
# honestly reporting that this view has nothing to offer.
_MIN_FOOTPRINT_DIMENSION = 1e-3


def view_footprint(record: dict[str, Any]) -> dict[str, float] | None:
    """Width/depth/ratio from the view's own ACTUAL foreground bbox
    (bboxNormalized, computed in extract_silhouette.py straight from the
    pixel-space foreground mask) -- deliberately NOT the 48x48 fusion-square
    mask (crop_and_resample_bool_grid), which stretches every view to fill
    a square and would hide the very aspect-ratio signal being measured
    here. For a top/bottom shot, the image's own width axis is the object's
    width and the image's own height axis is the object's depth. Returns
    None for a degenerate (near-zero-area) bbox rather than a nonsensical
    ratio -- see _MIN_FOOTPRINT_DIMENSION."""
    bbox = record["bboxNormalized"]
    width = bbox["width"]
    depth = bbox["height"]
    if width < _MIN_FOOTPRINT_DIMENSION or depth < _MIN_FOOTPRINT_DIMENSION:
        return None
    return {"width": round(width, 4), "depth": round(depth, 4), "ratio": round(width / depth, 4)}


def estimate_depth_ratio_from_top_bottom(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """PRIMARY/SECONDARY tiers. Combines top+bottom with a GEOMETRIC mean
    (not arithmetic): a width:depth ratio is a multiplicative quantity (it
    is width/depth, not width-depth), and the geometric mean is the
    standard, scale-symmetric way to combine two independent estimates of a
    ratio -- averaging 1.50 and 1.98 arithmetically (1.74) vs. geometrically
    (sqrt(1.50*1.98)=1.72) barely differs here, but the geometric mean is
    the principled choice regardless of how close the two happen to be on
    any one fixture. Confidence is penalized by how much top and bottom
    disagree (reusing the same relative-delta-to-confidence conversion
    align_views.py already uses for its own consistency warnings) --
    genuine disagreement (perspective, a rounded body, or real shape
    difference between the top and bottom surfaces) should lower trust in
    the combined estimate, not be silently averaged away."""
    top = records.get("top")
    bottom = records.get("bottom")
    top_fp = view_footprint(top) if top is not None else None
    bottom_fp = view_footprint(bottom) if bottom is not None else None

    result: dict[str, Any] = {
        "topFootprint": top_fp,
        "bottomFootprint": bottom_fp,
        "combinedRatio": None,
        "disagreement": None,
        "confidence": 0.0,
        "source": None,
    }
    if top_fp and bottom_fp:
        disagreement = relative_delta(top_fp["ratio"], bottom_fp["ratio"])
        combined = math.sqrt(top_fp["ratio"] * bottom_fp["ratio"])
        result.update(
            {
                "combinedRatio": round(combined, 4),
                "disagreement": round(disagreement, 4),
                "confidence": confidence_from_delta(disagreement),
                "source": "top_bottom",
            }
        )
    elif top_fp:
        result.update({"combinedRatio": top_fp["ratio"], "confidence": DEFAULT_CONFIDENCE, "source": "top"})
    elif bottom_fp:
        result.update({"combinedRatio": bottom_fp["ratio"], "confidence": DEFAULT_CONFIDENCE, "source": "bottom"})
    return result


def _voxel_footprint_ratio(
    records: dict[str, dict[str, Any]], mask_size: int = MASK_SIZE, resolution: int = PROBE_RESOLUTION
) -> dict[str, Any] | None:
    """TERTIARY tier, and the sanity check for every other tier.

    WHY THIS IS BOUNDS-INVARIANT (and so computable before any calibrated
    depth exists, with zero circularity): compute_occupancy samples each
    candidate voxel's world-space centre, then re-normalizes it back to
    [0,1] per axis (`u = (point[axis]-low[axis])/span`) before testing it
    against a view's mask. Which voxels end up occupied therefore depends
    only on the MASKS (front/back and left/right, already fused the same
    way carve_hull.py fuses them in production), never on the absolute
    physical size of the bounding box passed in -- a voxel that is
    "occupied" under a unit cube is occupied under any other box shape at
    the same resolution too. This lets the width:depth voxel-INDEX ratio be
    measured directly from the photographed masks alone, with a nominal
    [-0.5,0.5]^3 box standing in for whatever the real bounds turn out to
    be, at a cheap probe resolution independent of the production carve."""
    front, back = records.get("front"), records.get("back")
    left, right = records.get("left"), records.get("right")
    if front is None or left is None:
        return None

    front_grid, _ = axis_grid(front, back, mask_size)
    side_grid, _ = axis_grid(left, right, mask_size)
    if front_grid is None or side_grid is None:
        return None

    views = [
        {"axis": "front", "mask": grid_to_rows(front_grid)},
        {"axis": "side", "mask": grid_to_rows(side_grid)},
    ]
    top, bottom = records.get("top"), records.get("bottom")
    if top is not None or bottom is not None:
        top_grid, _ = axis_grid(top, bottom, mask_size)
        if top_grid is not None:
            views.append({"axis": "top", "mask": grid_to_rows(top_grid)})

    descriptor = {
        "bounds": {"min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]},
        "resolution": resolution,
        "views": views,
    }
    occupied, low, step, res = compute_occupancy(descriptor)
    if not occupied:
        return None
    occupied, _added = resolve_diagonal_ambiguities(occupied, res)
    components = find_connected_components(occupied)
    if not components:
        return None
    body = components[0]
    xs = [v[0] for v in body]
    zs = [v[2] for v in body]
    width_voxels = max(xs) - min(xs) + 1
    depth_voxels = max(zs) - min(zs) + 1
    if depth_voxels <= 0:
        return None
    return {
        "ratio": round(width_voxels / depth_voxels, 4),
        "widthVoxels": width_voxels,
        "depthVoxels": depth_voxels,
        "resolution": res,
    }


def calibrate_depth(
    records: dict[str, dict[str, Any]],
    width_raw: float,
    depth_raw_legacy: float,
    mode: str = "auto",
    mask_size: int = MASK_SIZE,
    sanity_threshold: float = CALIBRATION_SANITY_THRESHOLD,
) -> tuple[float, dict[str, Any]]:
    """Returns (finalDepthRaw, diagnostics). `mode`: "auto" (full hierarchy,
    sanity-checked, falls back safely), "legacy" (always the pre-Phase-19
    value, no evidence gathered beyond diagnostics), "top" (force the
    top-view tier if available, still sanity-checked), "top_bottom" (force
    the combined top+bottom tier if available, still sanity-checked)."""
    legacy_ratio = round(width_raw / max(depth_raw_legacy, 1e-9), 4)
    top_bottom = estimate_depth_ratio_from_top_bottom(records)
    voxel = _voxel_footprint_ratio(records, mask_size)

    diagnostics: dict[str, Any] = {
        "topViewWidthDepthRatio": top_bottom["topFootprint"]["ratio"] if top_bottom["topFootprint"] else None,
        "bottomViewWidthDepthRatio": top_bottom["bottomFootprint"]["ratio"] if top_bottom["bottomFootprint"] else None,
        "topBottomRatioDisagreement": top_bottom["disagreement"],
        "voxelWidthDepthRatio": voxel["ratio"] if voxel else None,
        "legacyWidthDepthRatio": legacy_ratio,
        "calibratedWidthDepthRatio": None,
        "physicalWidthDepthRatio": legacy_ratio,
        "depthCalibrationSource": "legacy",
        "depthCalibrationConfidence": 1.0,
        "depthCalibrationMode": mode,
        "fallback": False,
        "fallbackReason": None,
    }

    if mode == "legacy":
        diagnostics["fallbackReason"] = "depth-calibration-mode=legacy (explicit opt-out, no evidence applied)"
        return depth_raw_legacy, diagnostics

    candidate_ratio: float | None = None
    candidate_source: str | None = None
    candidate_confidence = 0.0

    if mode in ("auto", "top_bottom") and top_bottom["source"] in ("top_bottom", "top", "bottom"):
        candidate_ratio = top_bottom["combinedRatio"]
        candidate_source = top_bottom["source"]
        candidate_confidence = top_bottom["confidence"]
    elif mode == "top" and top_bottom["topFootprint"] is not None:
        candidate_ratio = top_bottom["topFootprint"]["ratio"]
        candidate_source = "top"
        candidate_confidence = DEFAULT_CONFIDENCE

    if candidate_ratio is None and mode == "auto" and voxel is not None:
        # TERTIARY: only reached when neither top nor bottom evidence exists
        # at all -- see module docstring for the full hierarchy ordering.
        candidate_ratio = voxel["ratio"]
        candidate_source = "voxel"
        candidate_confidence = round(DEFAULT_CONFIDENCE * VOXEL_TIER_CONFIDENCE_FACTOR, 4)

    if candidate_ratio is None:
        diagnostics["fallbackReason"] = (
            f"no usable evidence for depth-calibration-mode={mode!r} (top/bottom views absent or unusable"
            f"{', voxel probe also unavailable' if voxel is None else ''}) -- reproducing the legacy derivation"
        )
        return depth_raw_legacy, diagnostics

    diagnostics["calibratedWidthDepthRatio"] = candidate_ratio

    if candidate_source != "voxel" and voxel is not None:
        disagreement = relative_delta(candidate_ratio, voxel["ratio"])
        if disagreement > sanity_threshold:
            diagnostics["fallback"] = True
            diagnostics["fallbackReason"] = (
                f"calibrated ratio {candidate_ratio} (source={candidate_source}) vs. voxel-occupancy ratio "
                f"{voxel['ratio']} disagree by {disagreement:.1%}, exceeding the {sanity_threshold:.0%} sanity "
                "threshold -- falling back to the legacy derivation rather than trusting an inconsistent correction"
            )
            return depth_raw_legacy, diagnostics

    final_depth_raw = round(width_raw / max(candidate_ratio, 1e-9), 4)
    diagnostics["depthCalibrationSource"] = candidate_source
    diagnostics["depthCalibrationConfidence"] = candidate_confidence
    diagnostics["physicalWidthDepthRatio"] = candidate_ratio
    return final_depth_raw, diagnostics
