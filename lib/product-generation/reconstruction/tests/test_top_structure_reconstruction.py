#!/usr/bin/env python3
"""Phase 13 regression tests: (1) top-region difference localization,
(2) handle contour/material-width extraction, (3) handle negative-space
measurement, (4) handle shape fidelity, (5) strap shape fidelity,
(6) handle/strap attachment after strap-tip extension, (7) top-body
geometry (height clamped to the real body top, not the raw grid
boundary), (8) controlled geometry optimization (measured material width
narrows the raised region vs the old flat-topped fallback), (9) six-view
top-structure regression.

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_top_structure_reconstruction.py

FIXTURES: hand-built, evidence-shaped silhouette/voxel data (the same
pattern test_component_insertion_mesh_validity.py and
test_strap_and_front_structure_audit.py already use), not the real product
photos (untracked, not a portable CI fixture) -- these are deliberately
generic shapes (a narrow central blob above two wider off-centre blobs,
with a gap between), not tuned to any one product.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from _shared import pack_bits  # noqa: E402
from detect_structural_protrusions import detect_protrusions  # noqa: E402
from correspond_features import correspond_handle, correspond_straps  # noqa: E402
from reconstruct_components import (  # noqa: E402
    bridge_islands,
    classify_components,
    build_handle_geometry,
    extend_strap_tips,
    find_connected_components,
)
from carve_hull import carve, resolve_diagonal_ambiguities  # noqa: E402
from repair_mesh import repair  # noqa: E402
from smooth_mesh import smooth  # noqa: E402
from validate_mesh import validate  # noqa: E402
from render_projection import regional_error, diff_masks  # noqa: E402
from reconstruction_fidelity import (  # noqa: E402
    compute_fidelity,
    score_handle_shape_fidelity,
    score_handle_negative_space_fidelity,
    score_strap_shape_fidelity,
    score_top_structure_fidelity,
)

GRID = 32
RESOLUTION = 24


def _mask_rows(bits: list[list[bool]]) -> list[str]:
    return ["".join("1" if v else "0" for v in row) for row in bits]


def narrow_tip_over_two_straps_mask() -> list[list[bool]]:
    """Rows 0-1: THREE blobs -- the two straps' own narrow starting tips
    (off-centre) plus a separate narrow near-centre blob (the loop tip),
    all visible from the very top edge, matching the real product's own
    evidence (straps AND the loop tip are both visible starting within the
    first couple of rows). Rows 2-7: the loop tip is gone (closed/merged),
    the two straps widen toward each other, with a genuine gap between them
    that closes by the row the body starts. Rows 8+: solid (the body)."""
    rows: list[list[bool]] = []
    for y in range(GRID):
        row = [False] * GRID
        if y < 2:
            for x in range(4, 7):
                row[x] = True
            for x in range(14, 18):
                row[x] = True
            for x in range(25, 28):
                row[x] = True
        elif y < 8:
            widen = y - 2
            for x in range(4, 11 + widen):
                row[x] = True
            for x in range(21 - widen, 28):
                row[x] = True
        else:
            for x in range(2, GRID - 2):
                row[x] = True
        rows.append(row)
    return rows


def _silhouette_record(mask_rows: list[list[bool]], grid: int = GRID) -> dict:
    bits = [v for row in mask_rows for v in row]
    return {
        "slot": "front",
        "sourceWidth": grid, "sourceHeight": grid, "foregroundCoverage": 0.5,
        "bbox": {"x": 0, "y": 0, "width": grid, "height": grid},
        "bboxNormalized": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "centroidNormalized": {"x": 0.5, "y": 0.5}, "aspectRatio": 1.0,
        "grid": {"width": grid, "height": grid, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
        "warnings": [],
    }


def solid_mask_rows(grid: int = GRID) -> list[list[bool]]:
    return [[2 <= x < grid - 2 for x in range(grid)] for _ in range(grid)]


# ---------------------------------------------------------------------------
# (1) top-region difference localization
# ---------------------------------------------------------------------------

def test_top_region_localizes_a_top_only_discrepancy() -> None:
    size = 20
    mesh_mask = [[True] * size for _ in range(size)]
    photo_mask = [[True] * size for _ in range(size)]
    for x in range(size):
        photo_mask[0][x] = False  # photo has nothing at the very top -- pure excess there
    diff = diff_masks(mesh_mask, photo_mask)
    err = regional_error(mesh_mask, photo_mask)
    assert err["top"] > 0.2, f"a top-only discrepancy must show up strongly in the top band: {err}"
    assert err["lower-body"] == 0.0, f"a top-only discrepancy must not leak into unrelated bands: {err}"
    assert any(diff["excess"][0]), "the top row's excess pixels must be flagged"
    print(f"  [confirmed] a top-only discrepancy localizes to the top band only: {err}")


# ---------------------------------------------------------------------------
# (2) handle contour / material-width extraction
# ---------------------------------------------------------------------------

def test_handle_material_width_distinct_from_gap_width() -> None:
    record = _silhouette_record(narrow_tip_over_two_straps_mask())
    result = detect_protrusions(record)
    assert len(result["straps"]) == 2, f"expected two strap threads: {result['straps']}"
    handle = result["handle"]
    assert handle is not None, "expected a handle (gap) to be detected"
    assert handle["materialWidthFraction"] is not None, "expected the loop-tip's own material thread to be found"
    assert handle["materialWidthFraction"] < handle["widthFraction"], (
        f"the loop-tip's own material width must be narrower than the strap-to-strap GAP width, "
        f"not assumed equal to it: {handle}"
    )
    assert abs(handle["materialCentreFraction"] - 0.5) < 0.15, f"expected the loop tip near centre: {handle}"
    print(f"  [confirmed] materialWidthFraction ({handle['materialWidthFraction']}) is distinct from "
          f"and narrower than the gap widthFraction ({handle['widthFraction']})")


# ---------------------------------------------------------------------------
# (3) handle negative-space measurement / fidelity
# ---------------------------------------------------------------------------

def test_negative_space_fidelity_penalizes_a_solid_slab() -> None:
    def make_comparison(fill_gaps: bool) -> dict:
        size = 12
        photo = [[False] * size for _ in range(size)]
        for x in range(2, 5):
            photo[0][x] = True
        for x in range(7, 10):
            photo[0][x] = True
        # a genuine gap at cols 5-6 the photo shows as background
        mesh = [[False] * size for _ in range(size)]
        for x in range(2, 10) if fill_gaps else range(2, 5):
            mesh[0][x] = True
        if not fill_gaps:
            for x in range(7, 10):
                mesh[0][x] = True
        diff = diff_masks(mesh, photo)
        entry = {"iou": 1.0, "matchedTransform": "identity", "regionalError": {}, "masks": {"mesh": mesh, "photo": photo, **diff}}
        return {"perView": {"front": entry, "back": entry}, "meanIoU": 1.0, "viewsCompared": ["front", "back"]}

    faithful = score_handle_negative_space_fidelity(make_comparison(fill_gaps=False))
    solid_slab = score_handle_negative_space_fidelity(make_comparison(fill_gaps=True))
    assert faithful["score"] > solid_slab["score"], (
        f"a reconstruction preserving real negative space must score higher than one that fills it solid: "
        f"faithful={faithful} solid={solid_slab}"
    )
    assert solid_slab["score"] < 1.0
    print(f"  [confirmed] negative-space fidelity: faithful={faithful['score']} > solid-slab={solid_slab['score']}")


# ---------------------------------------------------------------------------
# (4) handle shape fidelity
# ---------------------------------------------------------------------------

def test_handle_shape_fidelity_reflects_the_height_clamp() -> None:
    carve_summary_clamped = {
        "components": [
            {
                "label": "handle", "geometricRepresentation": "voxel-bridge",
                "estimatedDimensions": {"width": 10.0, "height": 1.0, "depth": 2.0},
                "measuredEstimate": {"heightAboveBodyFraction": 0.2}, "resolution": 40,
            }
        ]
    }
    carve_summary_unclamped = {
        "components": [
            {
                "label": "handle", "geometricRepresentation": "voxel-bridge",
                "estimatedDimensions": {"width": 10.0, "height": 8.0, "depth": 2.0},
                "measuredEstimate": {"heightAboveBodyFraction": 0.2}, "resolution": 40,
            }
        ]
    }
    clamped = score_handle_shape_fidelity(carve_summary_clamped)
    unclamped = score_handle_shape_fidelity(carve_summary_unclamped)
    assert clamped["score"] < unclamped["score"], f"a heavily clamped build must score lower: {clamped} vs {unclamped}"
    assert unclamped["score"] > 0.9, f"a build matching its own measured estimate should score near 1.0: {unclamped}"
    print(f"  [confirmed] handle shape fidelity: clamped={clamped['score']}, matching={unclamped['score']}")


# ---------------------------------------------------------------------------
# (5)/(6)/(7) strap shape fidelity + attachment + top-body height clamp,
# exercised together via the real bridge->extend->attach pipeline
# ---------------------------------------------------------------------------

def _build_body_with_disconnected_straps() -> tuple[set[tuple[int, int, int]], int]:
    resolution = RESOLUTION
    body = {(x, y, z) for x in range(4, resolution - 4) for y in range(2, 14) for z in range(2, resolution - 2)}
    left_strap = {(x, y, z) for x in range(6, 9) for y in range(15, 19) for z in range(8, 12)}
    right_strap = {(x, y, z) for x in range(15, 18) for y in range(15, 19) for z in range(8, 12)}
    occupied = body | left_strap | right_strap
    return occupied, resolution


def test_strap_extension_and_handle_attachment_stay_connected_and_valid() -> None:
    occupied, resolution = _build_body_with_disconnected_straps()
    assert len(find_connected_components(occupied)) == 3, "fixture should start with 3 disconnected pieces"

    bridged, reports = bridge_islands(occupied, resolution, max_gap_voxels=6.0)
    bridged, _ = resolve_diagonal_ambiguities(bridged, resolution)
    labeled = classify_components(reports, [0.0] * 3, [float(resolution)] * 3, [1.0] * 3)
    left = next(c for c in labeled if c["label"] == "leftStrap")
    right = next(c for c in labeled if c["label"] == "rightStrap")
    pre_extension_top = left["bboxMax"][1]

    # generous headroom above the straps' own top -- matches the real
    # product's own top-edge remnant (see build_handle_geometry's docstring
    # on body_max_y), passed directly here rather than engineered into the
    # fixture's own occupancy shape. Deliberately more than the straps'
    # own (small) requested extension will consume, so there's genuine
    # room left over for the handle -- otherwise the handle's own
    # guaranteed-minimum-height floor (max(1.0, ...)) can legitimately
    # push its own stamp radius past an already fully-consumed ceiling,
    # which is a separate, known trade-off, not what this check targets.
    body_max_y = max(v[1] for v in bridged) + 8
    strap_estimate = {
        "sides": [
            {"label": "leftStrap", "tipHeightAboveBodyFraction": 0.1},
            {"label": "rightStrap", "tipHeightAboveBodyFraction": 0.1},
        ]
    }
    extra = extend_strap_tips(left, right, strap_estimate, resolution, body_max_y)
    assert extra, "expected the strap tips to actually extend upward"
    assert left["bboxMax"][1] > pre_extension_top, "left strap's own bboxMax must reflect the extension"
    bridged |= extra
    bridged, _ = resolve_diagonal_ambiguities(bridged, resolution)

    handle_estimate = {
        "widthFraction": 0.15, "heightAboveBodyFraction": 0.2, "centreFraction": 0.5,
        "materialWidthFraction": 0.06, "materialCentreFraction": 0.5,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }
    new_body_max_y = max(v[1] for v in bridged)
    handle_voxels, handle_report = build_handle_geometry(handle_estimate, left, right, resolution, body_max_y=new_body_max_y)
    assert handle_voxels, "expected handle geometry to be generated"
    bridged |= handle_voxels
    bridged, _ = resolve_diagonal_ambiguities(bridged, resolution)

    assert len(find_connected_components(bridged)) == 1, "body+straps+handle must end up as one connected piece"

    from carve_hull import _boundary_surface  # noqa: E402
    vertices, indices = _boundary_surface(bridged, [0.0] * 3, [1.0 / resolution] * 3, resolution)
    repaired = repair({"vertices": vertices, "indices": indices})
    result = validate(repaired, resolution=resolution)
    assert result["watertight"] and result["boundaryEdges"] == 0 and result["nonManifoldEdges"] == 0
    assert not result["selfIntersecting"]
    print(f"  [confirmed] strap extension + handle attachment: 1 connected piece, "
          f"{result['triangleCount']} triangles, watertight={result['watertight']}, "
          f"selfIntersecting={result['selfIntersecting']}")

    strap_fidelity = score_strap_shape_fidelity({"components": [left, right]})
    assert strap_fidelity["score"] is not None and strap_fidelity["score"] > 0.75, (
        f"a strap extension that matches its own measured evidence should score near 1.0: {strap_fidelity}"
    )
    print(f"  [confirmed] strapShapeFidelity for a well-matched extension: {strap_fidelity['score']}")


def test_handle_height_clamped_to_real_body_top_not_grid_boundary() -> None:
    """(7) top-body geometry: with genuine headroom BELOW the raw grid
    boundary (body_max_y well under resolution-1), the handle's own peak
    (including its own cross-section radius) must respect that real
    ceiling, not silently clip at the grid's own edge instead."""
    resolution = RESOLUTION
    left = {"bboxMin": [6, 15, 9], "bboxMax": [8, 17, 11]}
    right = {"bboxMin": [15, 15, 9], "bboxMax": [17, 17, 11]}
    body_max_y = 20  # well under resolution-1 (23), with clear headroom above attachment (17)
    estimate = {
        "widthFraction": 0.15, "heightAboveBodyFraction": 0.6, "centreFraction": 0.5,
        "materialWidthFraction": None, "materialCentreFraction": None,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }
    voxels, _report = build_handle_geometry(estimate, left, right, resolution, body_max_y=body_max_y)
    assert voxels, "expected handle geometry to be generated"
    peak_y = max(v[1] for v in voxels)
    assert peak_y <= body_max_y, (
        f"a large requested height must clamp to the real body top ({body_max_y}), not resolution-1 "
        f"({resolution - 1}): got peak_y={peak_y}"
    )
    print(f"  [confirmed] handle peak ({peak_y}) respects the real body top ({body_max_y}) despite "
          f"resolution-1 ({resolution - 1}) allowing more")


# ---------------------------------------------------------------------------
# (8) controlled geometry optimization: measured material width narrows
# the raised region vs the old flat-topped (no-evidence) fallback
# ---------------------------------------------------------------------------

def test_measured_material_width_narrows_raised_region_vs_fallback() -> None:
    resolution = RESOLUTION
    left = {"bboxMin": [6, 15, 8], "bboxMax": [9, 19, 12]}
    right = {"bboxMin": [15, 15, 8], "bboxMax": [18, 19, 12]}

    def raised_x_span(estimate: dict) -> int:
        voxels, _report = build_handle_geometry(estimate, left, right, resolution, body_max_y=resolution - 1)
        peak_y = max(v[1] for v in voxels)
        xs = [v[0] for v in voxels if v[1] >= peak_y - 1]
        return max(xs) - min(xs) if xs else 0

    with_evidence = raised_x_span({
        "widthFraction": 0.15, "heightAboveBodyFraction": 0.3, "centreFraction": 0.5,
        "materialWidthFraction": 0.05, "materialCentreFraction": 0.5,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    })
    without_evidence = raised_x_span({
        "widthFraction": 0.15, "heightAboveBodyFraction": 0.3, "centreFraction": 0.5,
        "materialWidthFraction": None, "materialCentreFraction": None,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    })
    assert with_evidence < without_evidence, (
        f"measured material-width evidence should narrow the raised region relative to the old "
        f"flat-topped-across-the-whole-span fallback: with_evidence={with_evidence}, fallback={without_evidence}"
    )
    print(f"  [confirmed] raised-region span with measured evidence ({with_evidence}) "
          f"< fallback flat-topped span ({without_evidence})")


# ---------------------------------------------------------------------------
# (9) six-view top-structure regression
# ---------------------------------------------------------------------------

def build_six_view_descriptor() -> dict:
    front_rows = narrow_tip_over_two_straps_mask()
    solid_rows = solid_mask_rows()
    return {
        "projection": "orthographic",
        "boundsSpace": "component-local",
        "bounds": {"min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]},
        "resolution": RESOLUTION,
        "triangleBudget": RESOLUTION**3 * 12,
        "views": [
            {"axis": "front", "confidence": 0.9, "mask": _mask_rows(front_rows)},
            {"axis": "side", "confidence": 0.9, "mask": _mask_rows(solid_rows)},
            {"axis": "top", "confidence": 0.9, "mask": _mask_rows(solid_rows)},
        ],
    }


def test_six_view_top_structure_regression_end_to_end() -> None:
    descriptor = build_six_view_descriptor()
    front_record = _silhouette_record(narrow_tip_over_two_straps_mask())
    solid_record = _silhouette_record(solid_mask_rows())
    silhouette_records = {
        "front": front_record, "back": front_record,
        "left": solid_record, "right": solid_record,
        "top": solid_record, "bottom": solid_record,
    }

    result = carve(descriptor, None, silhouette_records)
    repaired = repair({"vertices": result["vertices"], "indices": result["indices"]})
    smoothed = smooth(repaired, 2, 0.3)

    mesh_validity = validate(smoothed, resolution=RESOLUTION)
    assert mesh_validity["watertight"] and not mesh_validity["selfIntersecting"], (
        f"the six-view top-structure regression fixture must still produce a valid mesh: {mesh_validity}"
    )

    alignment = {
        "dimensions": {"width": 1.0, "height": 1.0, "depth": 1.0},
        "consistency": {"widthDeltaFraction": 0.0, "heightDeltaFraction": 0.0, "depthDeltaFraction": 0.0},
    }
    fidelity = compute_fidelity(smoothed, descriptor, result, alignment, silhouette_records)
    for key in ("handleShapeFidelity", "handleNegativeSpaceFidelity", "strapShapeFidelity", "topStructureFidelity"):
        assert key in fidelity, f"expected {key} to be reported"
        score = fidelity[key].get("score")
        assert score is None or 0.0 <= score <= 1.0, f"{key} score out of range: {fidelity[key]}"
    print(f"  [confirmed] six-view top-structure regression: mesh valid "
          f"({mesh_validity['triangleCount']} triangles), all Phase 13 fidelity metrics present and in range: "
          f"handleShape={fidelity['handleShapeFidelity'].get('score')}, "
          f"negSpace={fidelity['handleNegativeSpaceFidelity'].get('score')}, "
          f"strapShape={fidelity['strapShapeFidelity'].get('score')}, "
          f"topStructure={fidelity['topStructureFidelity'].get('score')}")


def main() -> int:
    tests = [
        test_top_region_localizes_a_top_only_discrepancy,
        test_handle_material_width_distinct_from_gap_width,
        test_negative_space_fidelity_penalizes_a_solid_slab,
        test_handle_shape_fidelity_reflects_the_height_clamp,
        test_strap_extension_and_handle_attachment_stay_connected_and_valid,
        test_handle_height_clamped_to_real_body_top_not_grid_boundary,
        test_measured_material_width_narrows_raised_region_vs_fallback,
        test_six_view_top_structure_regression_end_to_end,
    ]
    try:
        for t in tests:
            t()
        print("PASS: top structure reconstruction test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
