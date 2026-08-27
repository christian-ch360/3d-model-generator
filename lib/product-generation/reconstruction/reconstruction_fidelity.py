#!/usr/bin/env python3
"""Phase 9/10: a reconstruction-fidelity score, separate from and never a
substitute for mesh validity. Mesh validity (watertight, no self-
intersection) says the geometry is well-formed; this says whether it looks
like the photographed product. Every component below is a real, measurable
comparison against data this pipeline already produces -- no term is an
invented or assumed number.

Not vendored -- new code.

PHASE 10 REWEIGHTING: Phase 9's version weighted silhouette+proportion at
45% combined, and both are near-tautological -- the hull is carved FROM the
same silhouettes it's later compared against, so a high score there mostly
confirms the carve ran, not that the reconstruction resembles the specific
photographed product. Weight is shifted onto the two terms that actually
distinguish "this backpack" from "a generic backpack-shaped blob":
component recovery and surface-feature recovery.

  Silhouette fidelity        15%  -- mean IoU, mesh projection vs. photo (render_projection.py)
  Proportion fidelity        20%  -- global width:height:depth vs. alignment.json's derived ratios,
                                     PLUS per-height-band width:depth AND depth/z per band vs. the
                                     photographed left/right silhouette (not one global number)
  Component recovery         25%  -- structural components (straps/handle) actually bridged,
                                     weighted by each one's own confidence, not a bare boolean
  Surface-feature recovery   25%  -- Phase 10: expected high-confidence surface features
                                     (zipper, panel/flap seam) actually detected AND converted
                                     to geometry, weighted by confidence
  Multi-view consistency     15%  -- reuses alignment.json's own consistency deltas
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
from build_hull_descriptor import crop_and_resample_bool_grid  # noqa: E402
from render_projection import render_and_compare  # noqa: E402

HEIGHT_BANDS: tuple[tuple[float, float], ...] = ((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0))
EXPECTED_COMPONENTS = {"leftStrap", "rightStrap", "handle"}
EXPECTED_SURFACE_FEATURES = {"zipper", "panel-boundary"}

WEIGHTS = {
    "silhouette": 0.15,
    "proportion": 0.20,
    "componentRecovery": 0.25,
    "surfaceFeatureRecovery": 0.25,
    "consistency": 0.15,
}


def _mesh_bbox(vertices: list[list[float]]) -> tuple[list[float], list[float]]:
    lo = [min(v[k] for v in vertices) for k in range(3)]
    hi = [max(v[k] for v in vertices) for k in range(3)]
    return lo, hi


def _photo_extent_for_band(
    record: dict[str, Any], axis: str, band_lo: float, band_hi: float, mask_size: int
) -> float | None:
    """Real foreground-column extent (as a fraction of that view's own
    crop width) within a world-height band, read directly from the
    photographed silhouette mask -- not derived from the mesh."""
    grid = crop_and_resample_bool_grid(record, mask_size)
    _column_axis, _column_flip, _row_axis, row_flip = _VIEW_AXES[axis]

    def frac_to_row(height_frac: float) -> int:
        r = (1 - height_frac) if row_flip else height_frac
        return max(0, min(mask_size - 1, int(round(r * mask_size))))

    row_a, row_b = frac_to_row(band_lo), frac_to_row(band_hi)
    row_lo, row_hi = min(row_a, row_b), max(row_a, row_b)

    min_col, max_col = None, None
    for row in range(row_lo, row_hi + 1):
        for col, on in enumerate(grid[row]):
            if on:
                min_col = col if min_col is None else min(min_col, col)
                max_col = col if max_col is None else max(max_col, col)
    if min_col is None:
        return None
    return (max_col - min_col + 1) / mask_size


def _mesh_extent_for_band(
    vertices: list[list[float]], axis: int, height_axis: int, lo: list[float], hi: list[float], band_lo: float, band_hi: float
) -> float | None:
    y_lo = lo[height_axis] + band_lo * (hi[height_axis] - lo[height_axis])
    y_hi = lo[height_axis] + band_hi * (hi[height_axis] - lo[height_axis])
    values = [v[axis] for v in vertices if y_lo <= v[height_axis] <= y_hi]
    if not values:
        return None
    span = hi[axis] - lo[axis]
    return (max(values) - min(values)) / span if span else None


def score_proportion(mesh: dict[str, Any], alignment: dict[str, Any], depth_shape: dict[str, Any]) -> dict[str, Any]:
    """Global width:height:depth PLUS per-height-band width:depth taper --
    the user's explicit instruction not to rely on one global number. The
    depth/shape check (mesh depth per band vs. the photographed left/right
    silhouette's own depth per band) is folded in here as a sub-detail
    rather than kept as a separate top-level score, since both measure the
    same underlying thing -- whether the body's real proportions, not just
    its overall bbox, were preserved."""
    vertices = mesh["vertices"]
    lo, hi = _mesh_bbox(vertices)
    mesh_dims = {"width": hi[0] - lo[0], "height": hi[1] - lo[1], "depth": hi[2] - lo[2]}
    largest = max(mesh_dims.values()) or 1.0
    mesh_norm = {k: v / largest for k, v in mesh_dims.items()}

    expected = alignment.get("dimensions", {})
    expected_norm = {k: expected.get(k, mesh_norm[k]) for k in ("width", "height", "depth")}

    deltas = [abs(mesh_norm[k] - expected_norm[k]) for k in ("width", "height", "depth")]
    global_score = max(0.0, 1.0 - (sum(deltas) / len(deltas)) / 0.5)

    band_deltas: list[float] = []
    band_reports: list[dict[str, Any]] = []
    for band_lo, band_hi in HEIGHT_BANDS:
        mesh_wd = _mesh_extent_for_band(vertices, 0, 1, lo, hi, band_lo, band_hi)
        mesh_dd = _mesh_extent_for_band(vertices, 2, 1, lo, hi, band_lo, band_hi)
        if mesh_wd is None or mesh_dd is None or mesh_wd == 0:
            continue
        band_ratio = mesh_dd / mesh_wd
        global_ratio = mesh_dims["depth"] / mesh_dims["width"] if mesh_dims["width"] else 0
        rel_delta = abs(band_ratio - global_ratio) / global_ratio if global_ratio else 0
        band_deltas.append(rel_delta)
        band_reports.append({"band": [round(band_lo, 3), round(band_hi, 3)], "widthDepthRatio": round(band_ratio, 4)})

    taper_variation = round(sum(band_deltas) / len(band_deltas), 4) if band_deltas else 0.0
    depth_shape_score = depth_shape.get("score")
    combined_score = 0.6 * global_score + 0.4 * depth_shape_score if depth_shape_score is not None else global_score
    return {
        "meshDimsNormalized": {k: round(v, 4) for k, v in mesh_norm.items()},
        "expectedDimsNormalized": {k: round(v, 4) for k, v in expected_norm.items()},
        "globalScore": round(global_score, 4),
        "heightBands": band_reports,
        "taperVariation": taper_variation,
        "depthShape": depth_shape,
        "score": round(combined_score, 4),
    }


def score_consistency(alignment: dict[str, Any]) -> dict[str, Any]:
    consistency = alignment.get("consistency", {})
    # front/back and left/right height deltas are held to a strict bar (this
    # is the SAME real dimension seen twice); top/bottom footprint-ratio
    # delta is inherently noisier (acknowledged by align_views.py's own,
    # looser threshold for it) so it counts for less here.
    fb = consistency.get("frontBackHeightDelta", 0.0)
    lr = consistency.get("leftRightHeightDelta", 0.0)
    top_delta = consistency.get("topRatioVsDerivedRatioDelta", 0.0)
    bottom_delta = consistency.get("bottomRatioVsDerivedRatioDelta", 0.0)
    strict_score = max(0.0, 1.0 - (fb + lr) / 2 / 0.3)
    loose_score = max(0.0, 1.0 - (top_delta + bottom_delta) / 2 / 0.75)
    score = 0.7 * strict_score + 0.3 * loose_score
    return {
        "frontBackHeightDelta": fb,
        "leftRightHeightDelta": lr,
        "topRatioVsDerivedRatioDelta": top_delta,
        "bottomRatioVsDerivedRatioDelta": bottom_delta,
        "score": round(score, 4),
    }


def score_component_recovery(carve_summary: dict[str, Any]) -> dict[str, Any]:
    """Fraction of the expected structural components (straps, handle) that
    were bridged into the main body, weighted by each one's own confidence
    -- a component bridged across a hair's-width gap counts for more than
    one bridged at the edge of the gap threshold, not a bare yes/no."""
    components = [c for c in carve_summary.get("components", []) if c.get("geometricRepresentation") == "voxel-bridge"]
    bridged_by_label: dict[str, float] = {}
    for c in components:
        bridged_by_label[c["label"]] = max(bridged_by_label.get(c["label"], 0.0), c.get("confidence", 1.0 if c.get("bridged") else 0.0))
    unresolved = [c for c in carve_summary.get("components", []) if c.get("geometricRepresentation") == "unresolved"]

    weighted_sum = sum(bridged_by_label.get(label, 0.0) for label in EXPECTED_COMPONENTS)
    score = weighted_sum / len(EXPECTED_COMPONENTS)
    labels_found = set(bridged_by_label)
    return {
        "expected": sorted(EXPECTED_COMPONENTS),
        "bridged": sorted(labels_found & EXPECTED_COMPONENTS),
        "confidenceByComponent": {k: round(v, 4) for k, v in bridged_by_label.items()},
        "unresolved": [{"label": c.get("label"), "reason": c.get("reason")} for c in unresolved],
        "missingEntirely": sorted(EXPECTED_COMPONENTS - labels_found - {c.get("label") for c in unresolved}),
        "score": round(score, 4),
    }


def score_handle_recovery(carve_summary: dict[str, Any]) -> dict[str, Any]:
    """Phase 11: the handle, reported on its own -- not folded into
    componentRecovery -- since it was explicitly the highest-priority,
    previously-missing component. A handle entry with
    geometricRepresentation == "voxel-bridge" was actually built as a
    parametric 3D component; anything else (unresolved, or absent
    entirely) scores 0 with the reason preserved, never silently hidden."""
    handle = next((c for c in carve_summary.get("components", []) if c.get("label") == "handle"), None)
    if handle is None:
        return {"detected": False, "reconstructed": False, "confidence": 0.0, "score": 0.0, "reason": "no handle evidence found in any view"}
    reconstructed = handle.get("geometricRepresentation") == "voxel-bridge"
    return {
        "detected": True,
        "reconstructed": reconstructed,
        "confidence": handle.get("confidence", 0.0),
        "sourceViews": handle.get("sourceViews", []),
        "estimatedDimensions": handle.get("estimatedDimensions"),
        "attachmentPoints": handle.get("attachmentPoints"),
        "score": round(handle.get("confidence", 0.0), 4) if reconstructed else 0.0,
        "reason": handle.get("reason"),
    }


def score_strap_recovery(carve_summary: dict[str, Any]) -> dict[str, Any]:
    """Straps, reported on their own. Phase 11 audited (not rebuilt) the
    existing Phase 9 bridging: a direct width comparison against each raw
    photo's own silhouette (detect_structural_protrusions.py) found the
    carved strap width within ~2 percentage points of the photographed
    width, so no rebuild was made -- this score reflects that audited
    confidence, not just "was it bridged"."""
    straps = [c for c in carve_summary.get("components", []) if c.get("label") in ("leftStrap", "rightStrap")]
    by_label = {c["label"]: c for c in straps}
    confidences = [c.get("confidence", 0.0) for c in straps if c.get("geometricRepresentation") == "voxel-bridge"]
    score = sum(confidences) / 2 if confidences else 0.0
    return {
        "leftStrap": {"bridged": "leftStrap" in by_label, "confidence": by_label.get("leftStrap", {}).get("confidence", 0.0)},
        "rightStrap": {"bridged": "rightStrap" in by_label, "confidence": by_label.get("rightStrap", {}).get("confidence", 0.0)},
        "score": round(score, 4),
    }


def score_front_structure_recovery(carve_summary: dict[str, Any]) -> dict[str, Any]:
    """The front-facing structural elements specifically (zipper, flap/
    pocket panel seam) -- separate from the general surfaceFeatureRecovery
    score so the front panel's own recognizability can be tracked on its
    own, per the user's explicit request."""
    components = carve_summary.get("components", [])
    front_labels = {"zipper", "panel-boundary"}
    applied = [
        c for c in components
        if c.get("label") in front_labels and c.get("geometricRepresentation") == "surface-displacement" and "front" in (c.get("sourceViews") or [])
    ]
    best_by_label: dict[str, float] = {}
    for c in applied:
        best_by_label[c["label"]] = max(best_by_label.get(c["label"], 0.0), c.get("confidence", 0.0))
    score = sum(best_by_label.get(label, 0.0) for label in front_labels) / len(front_labels)
    return {
        "expected": sorted(front_labels),
        "recovered": sorted(best_by_label.keys()),
        "confidenceByFeature": {k: round(v, 4) for k, v in best_by_label.items()},
        "score": round(score, 4),
    }


def score_handle_shape_fidelity(carve_summary: dict[str, Any]) -> dict[str, Any]:
    """Phase 13 (Task 11): does the BUILT handle geometry's own height
    match what was actually measured, not just whether a handle was found
    across enough views at high enough confidence (handleRecovery already
    reports that). The height clamp fixed in this phase (Task 1-2) means
    the as-built height can legitimately fall short of the as-measured
    estimate when there isn't real headroom for it -- that gap is exactly
    what this metric surfaces, honestly, rather than hiding it behind a
    detection-confidence number that never looked at the built shape."""
    handle = next((c for c in carve_summary.get("components", []) if c.get("label") == "handle"), None)
    if handle is None or handle.get("geometricRepresentation") != "voxel-bridge":
        return {"score": 0.0, "reason": "no reconstructed handle geometry to compare against measured evidence"}
    measured = handle.get("measuredEstimate") or {}
    built = handle.get("estimatedDimensions") or {}
    resolution = handle.get("resolution")
    if not measured or not resolution:
        return {"score": None, "reason": "no measured estimate recorded alongside the built geometry"}
    measured_height_voxels = measured.get("heightAboveBodyFraction", 0.0) * resolution
    built_height_voxels = built.get("height", 0.0)
    if measured_height_voxels <= 0:
        return {"score": None, "reason": "measured height was zero"}
    rel_error = abs(built_height_voxels - measured_height_voxels) / measured_height_voxels
    score = max(0.0, 1.0 - rel_error)
    return {
        "measuredHeightVoxels": round(measured_height_voxels, 3),
        "builtHeightVoxels": round(built_height_voxels, 3),
        "relativeError": round(rel_error, 4),
        "score": round(score, 4),
    }


def score_handle_contour_breakdown(
    carve_summary: dict[str, Any], negative_space_fidelity: dict[str, Any], assembly_fidelity: dict[str, Any]
) -> dict[str, Any]:
    """Phase 17 (Task 9/12): decomposes WHERE handleShapeFidelity's own low
    score actually comes from -- outer contour (width), thickness/height,
    negative-space boundary, or attachment geometry -- quantitatively,
    reusing already-validated measurements rather than inventing new ones:

    - widthError: built material width (2 * assembly's own centreHalfT *
      the strap-to-strap span) vs measured (materialWidthFraction *
      resolution) -- the handle's own material width, distinct from the
      strap-to-strap span already reported as estimatedDimensions.width.
    - heightError: identical to score_handle_shape_fidelity's own
      relativeError (not recomputed independently -- restated here so all
      of a single handle's error components sit in one place).
    - negativeSpaceWidthError / negativeSpaceHeightError: 1 - each view's
      own handleNegativeSpaceFidelity sub-score (front used for "width"
      since front's own gap sits along the width axis; back used for
      "height" only in the sense of being the second independent
      measurement -- both are the SAME underlying wrongly-filled-pixel
      fraction, just attributed to whichever view produced it).
    - attachmentError: 1 - the average of the two strap tips' own
      realization ratio from handleAssemblyFidelity's perLobe breakdown
      (does the built attachment reach as high as the strap's own
      measured tip, within real headroom).
    """
    handle = next((c for c in carve_summary.get("components", []) if c.get("label") == "handle"), None)
    if handle is None or handle.get("geometricRepresentation") != "voxel-bridge":
        return {"score": None, "reason": "no reconstructed handle geometry to decompose"}
    assembly = handle.get("assembly")
    measured = handle.get("measuredEstimate") or {}
    resolution = handle.get("resolution")

    width_error = None
    if assembly and resolution and measured.get("materialWidthFraction") is not None:
        p1, p2 = handle.get("attachmentPoints", [None, None])
        if p1 is not None and p2 is not None:
            span_voxels = ((p2[0] - p1[0]) ** 2 + (p2[2] - p1[2]) ** 2) ** 0.5
            built_material_width = 2 * assembly.get("centreHalfT", 0.0) * span_voxels
            measured_material_width = measured["materialWidthFraction"] * resolution
            if measured_material_width > 0:
                width_error = round(abs(built_material_width - measured_material_width) / measured_material_width, 4)

    height_shape = score_handle_shape_fidelity(carve_summary)
    height_error = height_shape.get("relativeError")

    neg_space_by_view = (negative_space_fidelity or {}).get("perView") or {}
    neg_space_width_error = round(1.0 - neg_space_by_view["front"]["score"], 4) if "front" in neg_space_by_view else None
    neg_space_height_error = round(1.0 - neg_space_by_view["back"]["score"], 4) if "back" in neg_space_by_view else None

    attachment_error = None
    per_lobe = (assembly_fidelity or {}).get("perLobe") or {}
    strap_ratios = [v["ratio"] for k, v in per_lobe.items() if k in ("leftStrap", "rightStrap")]
    if strap_ratios:
        attachment_error = round(1.0 - sum(strap_ratios) / len(strap_ratios), 4)

    components = {
        "outerContourWidth": width_error,
        "thicknessHeight": height_error,
        "negativeSpaceWidth": neg_space_width_error,
        "negativeSpaceHeight": neg_space_height_error,
        "attachmentGeometry": attachment_error,
    }
    available = {k: v for k, v in components.items() if v is not None}
    dominant = max(available, key=available.get) if available else None
    return {
        "components": components,
        "dominantErrorSource": dominant,
        "reason": None if available else "insufficient data to decompose handleShapeFidelity's error",
    }


def score_handle_negative_space_fidelity(silhouette_comparison: dict[str, Any]) -> dict[str, Any]:
    """Phase 13 (Task 6): the negative space beside/under the handle loop
    -- background in the real photo -- as its own first-class measurement,
    independent from whether a handle was detected at all. Reuses the
    existing per-view diff masks (render_projection.py, called with
    include_masks=True by the caller): within the photo's own TOP region
    band, of the pixels the photo shows as background, what fraction did
    the mesh wrongly fill in (excess)? A solid-slab handle that ignores
    real negative space scores low here even if handleRecovery's own
    confidence is high, since that confidence only reflects cross-view
    agreement on the handle's presence, never its shape."""
    per_view_scores: dict[str, Any] = {}
    for slot in ("front", "back"):
        view = silhouette_comparison["perView"].get(slot)
        if view is None or "masks" not in view:
            continue
        photo = view["masks"]["photo"]
        excess = view["masks"]["excess"]
        top_rows = max(1, round(len(photo) * REGION_ROW_BANDS_TOP_FRACTION))
        background_count = 0
        excess_count = 0
        for row in range(top_rows):
            for col in range(len(photo[row])):
                if not photo[row][col]:
                    background_count += 1
                    if excess[row][col]:
                        excess_count += 1
        if background_count == 0:
            continue
        per_view_scores[slot] = {
            "backgroundPixels": background_count,
            "wronglyFilledPixels": excess_count,
            "score": round(1.0 - excess_count / background_count, 4),
        }
    if not per_view_scores:
        return {"score": None, "reason": "no front/back photo evidence available"}
    overall = sum(v["score"] for v in per_view_scores.values()) / len(per_view_scores)
    return {"perView": per_view_scores, "score": round(overall, 4)}


REGION_ROW_BANDS_TOP_FRACTION = 0.15


def score_strap_shape_fidelity(carve_summary: dict[str, Any]) -> dict[str, Any]:
    """Phase 13 (Task 7): does each strap's BUILT geometry (post
    extension) match its OWN measured tip height/width, separate from
    strapRecovery's existing confidence (which only says the strap was
    corroborated across views, never whether its final shape matches)."""
    straps = {c["label"]: c for c in carve_summary.get("components", []) if c.get("label") in ("leftStrap", "rightStrap")}
    if not straps:
        return {"score": 0.0, "reason": "no strap components found"}
    per_side: dict[str, Any] = {}
    for label, strap in straps.items():
        measured = strap.get("measuredTip") or {}
        if not measured:
            continue
        resolution = measured.get("resolution")
        measured_height = measured.get("tipHeightAboveBodyFraction", 0.0) * resolution if resolution else None
        built_top_y = strap.get("bboxMax", [0, 0, 0])[1]
        base_top_y = measured.get("preExtensionBboxMaxY")
        if measured_height is None or base_top_y is None:
            continue
        built_extra = built_top_y - base_top_y
        available = measured.get("availableHeadroom", built_extra)
        expected_extra = min(measured_height, available) if available is not None else measured_height
        if expected_extra <= 0:
            per_side[label] = {"score": 1.0, "note": "no headroom was available to extend into"}
            continue
        rel_error = abs(built_extra - expected_extra) / expected_extra
        per_side[label] = {
            "expectedExtraVoxels": round(expected_extra, 3),
            "builtExtraVoxels": built_extra,
            "score": round(max(0.0, 1.0 - rel_error), 4),
        }
    if not per_side:
        return {"score": None, "reason": "no measured tip evidence recorded alongside the built straps"}
    overall = sum(v["score"] for v in per_side.values()) / len(per_side)
    return {"perSide": per_side, "score": round(overall, 4)}


def score_top_structure_fidelity(diagnostic: dict[str, Any] | None) -> dict[str, Any]:
    """Phase 13 (Task 11): the top-region regional error from the
    six-view diagnostic (render_projection.py's regional_error), restricted
    to front/back -- the views this pipeline already trusts as reliable
    geometry signal (left/right/top/bottom are camera-uncertain, not true
    orthographic -- see diagnose_reconstruction.py) -- turned into a
    fidelity score so this phase's own core objective (closing the
    front/back top-region discrepancy) has a persistent, independently
    reported metric, not just a one-off diagnostic printout."""
    if diagnostic is None:
        return {"score": None, "reason": "no diagnostic supplied"}
    per_view = diagnostic.get("perView", {})
    errors = {}
    for slot in ("front", "back"):
        view = per_view.get(slot)
        if view is None:
            continue
        errors[slot] = view.get("regionalError", {}).get("top")
    errors = {k: v for k, v in errors.items() if v is not None}
    if not errors:
        return {"score": None, "reason": "no front/back regional error available"}
    avg_error = sum(errors.values()) / len(errors)
    return {"topRegionErrorByView": {k: round(v, 4) for k, v in errors.items()}, "score": round(max(0.0, 1.0 - avg_error), 4)}


def score_handle_assembly_fidelity(
    carve_summary: dict[str, Any], negative_space_fidelity: dict[str, Any]
) -> dict[str, Any]:
    """Phase 14 (Task 11): evaluates the COMPLETE strap/handle/attachment
    system as one thing, not just the handle alone -- a model can detect
    the right components (high handleRecovery/strapRecovery confidence)
    while still building their combined geometry wrong (Phase 13's own
    handleShapeFidelity=0.127 on an otherwise "detected, reconstructed"
    handle is exactly that case). Combines two independently-measured
    halves: (a) how much of EACH lobe's own measured target height (left
    strap tip, handle centre, right strap tip) actually got built, capped
    at 1.0 so realizing MORE than measured doesn't inflate the score, and
    (b) the existing negative-space fidelity (is the real background
    between the lobes still background, not filled solid). Neither half
    is handle-detection confidence -- both ask "does the built shape
    match the evidence", the same standard the other Phase 13/14 shape
    metrics use."""
    handle = next((c for c in carve_summary.get("components", []) if c.get("label") == "handle"), None)
    if handle is None or handle.get("geometricRepresentation") != "voxel-bridge":
        return {"score": 0.0, "reason": "no reconstructed handle/strap assembly to evaluate"}
    assembly = handle.get("assembly")
    if not assembly:
        return {"score": None, "reason": "handle was built by the single-lobe path, not the Phase 14 assembly"}

    straps = {c["label"]: c for c in carve_summary.get("components", []) if c.get("label") in ("leftStrap", "rightStrap")}
    realization_ratios: list[float] = []
    per_lobe: dict[str, Any] = {}
    for label, built_key in (("leftStrap", "leftTipHeightVoxels"), ("rightStrap", "rightTipHeightVoxels")):
        strap = straps.get(label)
        measured_tip = (strap or {}).get("measuredTip") or {}
        measured_fraction = measured_tip.get("tipHeightAboveBodyFraction")
        resolution = measured_tip.get("resolution")
        built_height = assembly.get(built_key)
        if measured_fraction is None or not resolution or built_height is None:
            continue
        measured_height = measured_fraction * resolution
        ratio = min(1.0, built_height / measured_height) if measured_height > 0 else 1.0
        realization_ratios.append(ratio)
        per_lobe[label] = {"measuredHeightVoxels": round(measured_height, 3), "builtHeightVoxels": built_height, "ratio": round(ratio, 4)}

    handle_measured = handle.get("measuredEstimate") or {}
    handle_resolution = handle.get("resolution")
    handle_built = assembly.get("handleHeightVoxels")
    if handle_measured.get("heightAboveBodyFraction") is not None and handle_resolution and handle_built is not None:
        measured_height = handle_measured["heightAboveBodyFraction"] * handle_resolution
        ratio = min(1.0, handle_built / measured_height) if measured_height > 0 else 1.0
        realization_ratios.append(ratio)
        per_lobe["handle"] = {"measuredHeightVoxels": round(measured_height, 3), "builtHeightVoxels": handle_built, "ratio": round(ratio, 4)}

    if not realization_ratios:
        return {"score": None, "reason": "no lobe had both a measured target and a built height to compare"}
    shape_realization = sum(realization_ratios) / len(realization_ratios)
    neg_space_score = negative_space_fidelity.get("score")
    if neg_space_score is None:
        overall = shape_realization
    else:
        overall = 0.5 * shape_realization + 0.5 * neg_space_score
    return {
        "perLobe": per_lobe,
        "shapeRealization": round(shape_realization, 4),
        "negativeSpaceScore": neg_space_score,
        "score": round(overall, 4),
    }


def score_evidence_weighted_assembly_fidelity(carve_summary: dict[str, Any]) -> dict[str, Any]:
    """Phase 15 (Task 12): measures whether confidence-weighted evidence
    was successfully converted into geometry -- a DIFFERENT question from
    handleAssemblyFidelity's "did the build match the raw measured ideal".
    That raw ideal (heightAboveBodyFraction) is not always something the
    real 3D geometry can or should reach (Phase 15's own Task 1 experiment
    found the available headroom is a genuine, resolution-independent
    photographic constraint, not a defect to engineer around) -- this
    metric instead compares the built height against the REALISTICALLY
    ACHIEVABLE target for that lobe: min(measured, available headroom),
    the same ceiling build_strap_handle_assembly() itself clamps to. A
    build that correctly reaches everything the evidence AND the real
    geometry allow scores high here even when handleAssemblyFidelity
    (compared against the uncapped ideal) stays low -- the two together
    tell you whether a low handleAssemblyFidelity reflects a genuine
    build shortfall or a physically-unreachable target."""
    handle = next((c for c in carve_summary.get("components", []) if c.get("label") == "handle"), None)
    if handle is None or handle.get("geometricRepresentation") != "voxel-bridge":
        return {"score": 0.0, "reason": "no reconstructed handle/strap assembly to evaluate"}
    assembly = handle.get("assembly")
    if not assembly or "centreHeadroom" not in assembly:
        return {"score": None, "reason": "no per-lobe headroom recorded alongside the built assembly"}

    straps = {c["label"]: c for c in carve_summary.get("components", []) if c.get("label") in ("leftStrap", "rightStrap")}
    ratios: list[float] = []
    per_lobe: dict[str, Any] = {}
    for label, built_key, headroom_key in (
        ("leftStrap", "leftTipHeightVoxels", "leftHeadroom"),
        ("rightStrap", "rightTipHeightVoxels", "rightHeadroom"),
    ):
        strap = straps.get(label)
        measured_tip = (strap or {}).get("measuredTip") or {}
        measured_fraction = measured_tip.get("tipHeightAboveBodyFraction")
        resolution = measured_tip.get("resolution")
        built_height = assembly.get(built_key)
        headroom = assembly.get(headroom_key)
        if measured_fraction is None or not resolution or built_height is None or headroom is None:
            continue
        achievable = min(measured_fraction * resolution, headroom)
        ratio = min(1.0, built_height / achievable) if achievable > 0 else 1.0
        ratios.append(ratio)
        per_lobe[label] = {"achievableHeightVoxels": round(achievable, 3), "builtHeightVoxels": built_height, "ratio": round(ratio, 4)}

    handle_measured = handle.get("measuredEstimate") or {}
    handle_resolution = handle.get("resolution")
    handle_built = assembly.get("handleHeightVoxels")
    handle_headroom = assembly.get("centreHeadroom")
    if handle_measured.get("heightAboveBodyFraction") is not None and handle_resolution and handle_built is not None and handle_headroom is not None:
        achievable = min(handle_measured["heightAboveBodyFraction"] * handle_resolution, handle_headroom)
        ratio = min(1.0, handle_built / achievable) if achievable > 0 else 1.0
        ratios.append(ratio)
        per_lobe["handle"] = {"achievableHeightVoxels": round(achievable, 3), "builtHeightVoxels": handle_built, "ratio": round(ratio, 4)}

    if not ratios:
        return {"score": None, "reason": "no lobe had both an achievable target and a built height to compare"}
    score = sum(ratios) / len(ratios)
    return {"perLobe": per_lobe, "score": round(score, 4)}


def score_top_resolution_gain(resolution_experiment: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Phase 15 (Task 1/12): whether increasing voxel resolution actually
    buys more real headroom for the top structure, measured directly
    rather than assumed. Takes a list of {resolution, headroomFraction}
    readings (from an actual controlled sweep, e.g. 24/48/64) and reports
    the headroom fraction's own relative change across them -- near zero
    means resolution is NOT the bottleneck (this pipeline's own finding on
    the real six-view fixture: ~4.2%-4.7% at every resolution tested), a
    large positive change would mean it genuinely is."""
    if not resolution_experiment or len(resolution_experiment) < 2:
        return {"score": None, "reason": "need at least two resolutions to measure a gain"}
    ordered = sorted(resolution_experiment, key=lambda r: r["resolution"])
    fractions = [r.get("headroomFraction") for r in ordered]
    if any(f is None for f in fractions):
        return {"score": None, "reason": "missing headroomFraction in the supplied resolution experiment"}
    lowest, highest = fractions[0], fractions[-1]
    gain = (highest - lowest) / lowest if lowest else 0.0
    return {
        "resolutions": [r["resolution"] for r in ordered],
        "headroomFractionByResolution": {str(r["resolution"]): r["headroomFraction"] for r in ordered},
        "relativeGain": round(gain, 4),
        "score": round(max(0.0, min(1.0, gain)), 4),
    }


def score_surface_feature_recovery(carve_summary: dict[str, Any]) -> dict[str, Any]:
    """Fraction of the expected high-confidence surface features (zipper,
    flap/pocket panel seam) that extract_surface_features.py detected AND
    correlate_surface_features/apply_surface_displacement actually converted
    to geometry, weighted by confidence. A feature detected but left as
    appearance-only (below the geometry-conversion confidence bar) counts as
    partial evidence, not full credit -- it was seen, but not confidently
    enough to become geometry."""
    components = carve_summary.get("components", [])
    best_by_type: dict[str, tuple[float, str]] = {}
    for c in components:
        rep = c.get("geometricRepresentation")
        if rep not in ("surface-displacement", "appearance-only"):
            continue
        label = c.get("label")
        confidence = c.get("confidence", 0.0)
        weighted = confidence if rep == "surface-displacement" else confidence * 0.3
        if label not in best_by_type or weighted > best_by_type[label][0]:
            best_by_type[label] = (weighted, rep)

    weighted_sum = sum(best_by_type.get(label, (0.0, None))[0] for label in EXPECTED_SURFACE_FEATURES)
    score = min(1.0, weighted_sum / len(EXPECTED_SURFACE_FEATURES))
    applied = [label for label, (_w, rep) in best_by_type.items() if rep == "surface-displacement" and label in EXPECTED_SURFACE_FEATURES]
    detected_only = [
        label for label, (_w, rep) in best_by_type.items() if rep == "appearance-only" and label in EXPECTED_SURFACE_FEATURES
    ]
    return {
        "expected": sorted(EXPECTED_SURFACE_FEATURES),
        "appliedAsGeometry": sorted(applied),
        "detectedButNotApplied": sorted(detected_only),
        "missingEntirely": sorted(EXPECTED_SURFACE_FEATURES - set(applied) - set(detected_only)),
        "score": round(score, 4),
    }


def score_depth_shape(mesh: dict[str, Any], silhouette_records: dict[str, Any], mask_size: int = 48) -> dict[str, Any]:
    vertices = mesh["vertices"]
    lo, hi = _mesh_bbox(vertices)
    left_record = silhouette_records.get("left") or silhouette_records.get("right")
    if left_record is None:
        return {"score": None, "reason": "no left/right silhouette available for depth comparison"}

    deltas: list[float] = []
    bands: list[dict[str, Any]] = []
    for band_lo, band_hi in HEIGHT_BANDS:
        mesh_depth = _mesh_extent_for_band(vertices, 2, 1, lo, hi, band_lo, band_hi)
        photo_depth_fraction = _photo_extent_for_band(left_record, "side", band_lo, band_hi, mask_size)
        if mesh_depth is None or photo_depth_fraction is None:
            continue
        mesh_depth_fraction = mesh_depth  # already normalized to that band's own view-local span in _mesh_extent_for_band
        rel_delta = abs(mesh_depth_fraction - photo_depth_fraction)
        deltas.append(rel_delta)
        bands.append(
            {
                "band": [round(band_lo, 3), round(band_hi, 3)],
                "meshDepthFraction": round(mesh_depth_fraction, 4),
                "photoDepthFraction": round(photo_depth_fraction, 4),
            }
        )
    if not deltas:
        return {"score": None, "reason": "no overlapping band data"}
    score = max(0.0, 1.0 - (sum(deltas) / len(deltas)) / 0.5)
    return {"bands": bands, "score": round(score, 4)}


def compute_fidelity(
    mesh: dict[str, Any],
    descriptor: dict[str, Any],
    carve_summary: dict[str, Any],
    alignment: dict[str, Any],
    silhouette_records: dict[str, Any],
    resolution_experiment: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    silhouette = render_and_compare(mesh, descriptor["bounds"], silhouette_records, include_masks=True)
    depth_shape = score_depth_shape(mesh, silhouette_records)
    proportion = score_proportion(mesh, alignment, depth_shape)
    consistency = score_consistency(alignment)
    component_recovery = score_component_recovery(carve_summary)
    surface_feature_recovery = score_surface_feature_recovery(carve_summary)
    # Phase 11: reported independently, NOT folded into the composite or
    # used to adjust WEIGHTS -- the user was explicit that weights must not
    # be manipulated to produce a better score, and that component-level
    # results (these) matter more than the composite number.
    handle_recovery = score_handle_recovery(carve_summary)
    strap_recovery = score_strap_recovery(carve_summary)
    front_structure_recovery = score_front_structure_recovery(carve_summary)
    # Phase 13 (Task 6/7/11): also independent of the composite and of the
    # WEIGHTS above, for the same reason -- these ask "does the built shape
    # match what was measured", a different question from "was it detected
    # with enough cross-view confidence" (handleRecovery/strapRecovery) or
    # "does the projected silhouette match" (silhouetteFidelity).
    handle_shape_fidelity = score_handle_shape_fidelity(carve_summary)
    handle_negative_space_fidelity = score_handle_negative_space_fidelity(silhouette)
    strap_shape_fidelity = score_strap_shape_fidelity(carve_summary)
    top_structure_fidelity = score_top_structure_fidelity(silhouette)
    handle_assembly_fidelity = score_handle_assembly_fidelity(carve_summary, handle_negative_space_fidelity)
    evidence_weighted_assembly_fidelity = score_evidence_weighted_assembly_fidelity(carve_summary)
    top_resolution_gain = score_top_resolution_gain(resolution_experiment)
    handle_contour_breakdown = score_handle_contour_breakdown(carve_summary, handle_negative_space_fidelity, handle_assembly_fidelity)

    composite = (
        WEIGHTS["silhouette"] * silhouette["meanIoU"]
        + WEIGHTS["proportion"] * proportion["score"]
        + WEIGHTS["componentRecovery"] * component_recovery["score"]
        + WEIGHTS["surfaceFeatureRecovery"] * surface_feature_recovery["score"]
        + WEIGHTS["consistency"] * consistency["score"]
    )

    return {
        "weights": WEIGHTS,
        "silhouetteFidelity": silhouette,
        "proportionFidelity": proportion,
        "componentRecovery": component_recovery,
        "surfaceFeatureRecovery": surface_feature_recovery,
        "handleRecovery": handle_recovery,
        "strapRecovery": strap_recovery,
        "frontStructureRecovery": front_structure_recovery,
        "handleShapeFidelity": handle_shape_fidelity,
        "handleNegativeSpaceFidelity": handle_negative_space_fidelity,
        "strapShapeFidelity": strap_shape_fidelity,
        "topStructureFidelity": top_structure_fidelity,
        "handleAssemblyFidelity": handle_assembly_fidelity,
        "evidenceWeightedAssemblyFidelity": evidence_weighted_assembly_fidelity,
        "topResolutionGain": top_resolution_gain,
        "handleContourBreakdown": handle_contour_breakdown,
        "multiViewConsistency": consistency,
        "compositeScore": round(composite * 100, 1),
    }


def main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--carve-summary", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--silhouettes-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        descriptor = json.loads(args.descriptor.read_text())
        carve_summary = json.loads(args.carve_summary.read_text())
        alignment = json.loads(args.alignment.read_text())
        records = {}
        for slot in ("front", "back", "left", "right", "top", "bottom"):
            path = args.silhouettes_dir / f"{slot}.json"
            if path.exists():
                records[slot] = json.loads(path.read_text())
        result = compute_fidelity(mesh, descriptor, carve_summary, alignment, records)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Reconstruction Fidelity: {result['compositeScore']}/100")
        print(f"  silhouette:              {result['silhouetteFidelity']['meanIoU']:.4f} (weight {WEIGHTS['silhouette']})")
        print(f"  proportions:             {result['proportionFidelity']['score']:.4f} (weight {WEIGHTS['proportion']})")
        print(f"  component recovery:      {result['componentRecovery']['score']:.4f} (weight {WEIGHTS['componentRecovery']})")
        print(
            f"  surface-feature recovery:{result['surfaceFeatureRecovery']['score']:.4f} "
            f"(weight {WEIGHTS['surfaceFeatureRecovery']})"
        )
        print(f"  multi-view consistency:  {result['multiViewConsistency']['score']:.4f} (weight {WEIGHTS['consistency']})")
        print("  --- reported independently, not part of the composite ---")
        print(f"  handle recovery:         {result['handleRecovery']['score']:.4f}")
        print(f"  strap recovery:          {result['strapRecovery']['score']:.4f}")
        print(f"  front-structure recovery:{result['frontStructureRecovery']['score']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
