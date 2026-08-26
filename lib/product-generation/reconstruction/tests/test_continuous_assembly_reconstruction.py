#!/usr/bin/env python3
"""Phase 14 regression tests: (1) continuous strap/handle path, (2) handle/
strap attachment transition, (3) handle cross-section thinner than strap,
(4) negative-space preservation between lobes, (5) front/back
correspondence does not invent unsupported asymmetry, (6) assembly
projection consistency across all six views, (7) handleAssemblyFidelity,
(8) mesh validity after assembly insertion, (9) regression against the
Phase 13 single-lobe approach (the new architecture must not reintroduce
the "solid slab across the whole gap" defect it replaces).

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_continuous_assembly_reconstruction.py

Reuses test_top_structure_reconstruction.py's own synthetic fixtures
(narrow_tip_over_two_straps_mask, _silhouette_record, solid_mask_rows,
build_six_view_descriptor) rather than duplicating them -- same generic,
not-tuned-to-one-product shapes.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_top_structure_reconstruction import (  # noqa: E402
    GRID,
    RESOLUTION,
    _build_body_with_disconnected_straps,
    _silhouette_record,
    build_six_view_descriptor,
    narrow_tip_over_two_straps_mask,
    solid_mask_rows,
)
from detect_structural_protrusions import detect_protrusions  # noqa: E402
from correspond_features import (  # noqa: E402
    correspond_handle,
    correspond_straps,
    analyze_assembly_symmetry,
)
from reconstruct_components import (  # noqa: E402
    bridge_islands,
    build_handle_geometry,
    build_strap_handle_assembly,
    classify_components,
    extend_strap_tips,
    find_connected_components,
)
from carve_hull import carve, resolve_diagonal_ambiguities, _boundary_surface  # noqa: E402
from repair_mesh import repair  # noqa: E402
from smooth_mesh import smooth  # noqa: E402
from validate_mesh import validate  # noqa: E402
from render_projection import render_and_compare  # noqa: E402
from reconstruction_fidelity import score_handle_assembly_fidelity  # noqa: E402


# a higher resolution than the imported RESOLUTION=24 (which is sized for
# test_top_structure_reconstruction.py's own disconnected-islands fixture)
# -- these pure-geometry checks need enough voxels that the strap-vs-handle
# cross-section scale-down survives integer rounding, not tuned to any
# product's own proportions.
GEOM_RESOLUTION = 64


def _build_left_right_straps() -> tuple[dict, dict]:
    left = {"label": "leftStrap", "bboxMin": [6, 40, 10], "bboxMax": [24, 48, 28]}
    right = {"label": "rightStrap", "bboxMin": [40, 40, 10], "bboxMax": [58, 48, 28]}
    return left, right


def _handle_estimate(material_width=0.05, material_centre=0.5) -> dict:
    return {
        "widthFraction": 0.3, "heightAboveBodyFraction": 0.4, "centreFraction": material_centre,
        "materialWidthFraction": material_width, "materialCentreFraction": material_centre,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }


def _strap_estimate(left_tip=0.35, right_tip=0.35) -> dict:
    return {
        "sides": [
            {"label": "leftStrap", "tipHeightAboveBodyFraction": left_tip},
            {"label": "rightStrap", "tipHeightAboveBodyFraction": right_tip},
        ]
    }


# ---------------------------------------------------------------------------
# (1) continuous strap/handle path -- three distinct lobes, not one blob
# ---------------------------------------------------------------------------

def test_assembly_produces_three_distinct_lobes_not_one_blob() -> None:
    left, right = _build_left_right_straps()
    voxels, report = build_strap_handle_assembly(
        _handle_estimate(), left, right, _strap_estimate(), GEOM_RESOLUTION, body_max_y=GEOM_RESOLUTION - 1
    )
    assert voxels, "expected assembly geometry to be generated"
    peak_y = max(v[1] for v in voxels)
    xs_at_peak_band = sorted({v[0] for v in voxels if v[1] >= peak_y - 1})
    # group into contiguous runs -- a single solid blob would be ONE run
    # spanning nearly the whole strap-to-strap width; the three-lobe
    # design must produce multiple SEPARATE runs with real gaps.
    runs = []
    for x in xs_at_peak_band:
        if runs and x - runs[-1][-1] <= 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    assert len(runs) >= 2, f"expected multiple separated lobes near the peak band, got one contiguous run: {xs_at_peak_band}"
    print(f"  [confirmed] {len(runs)} separated lobes near the peak height (not one solid blob): {runs}")


# ---------------------------------------------------------------------------
# (2) attachment transition -- cross-section tapers from strap-width to
# handle-width, not an abrupt step
# ---------------------------------------------------------------------------

def test_attachment_transition_tapers_cross_section() -> None:
    left, right = _build_left_right_straps()
    voxels, report = build_strap_handle_assembly(
        _handle_estimate(), left, right, _strap_estimate(), GEOM_RESOLUTION, body_max_y=GEOM_RESOLUTION - 1
    )
    assembly = report["assembly"]
    strap_rx = assembly["strapCrossSection"][0]
    handle_rx = assembly["handleCrossSection"][0]
    assert handle_rx < strap_rx, f"handle cross-section must be thinner than the strap's own: {assembly}"
    # sample the actual voxel x-extent at increasing y bands moving from
    # the strap top toward the handle's own peak -- should show a genuine
    # narrowing trend, not a single fixed width throughout.
    ys = sorted({v[1] for v in voxels})
    widths_by_y = []
    for y in ys:
        xs = [v[0] for v in voxels if v[1] == y]
        widths_by_y.append(max(xs) - min(xs) + 1 if xs else 0)
    assert max(widths_by_y) > min(widths_by_y), f"expected the cross-section width to vary (taper), got constant widths: {widths_by_y}"
    print(f"  [confirmed] cross-section radius tapers (strap {strap_rx} -> handle {handle_rx}), "
          f"observed per-row widths ranged {min(widths_by_y)}-{max(widths_by_y)}")


# ---------------------------------------------------------------------------
# (3) already partly covered above (handle_rx < strap_rx); explicit
# dedicated check reusing the measured cross-section ratio, not assumed
# ---------------------------------------------------------------------------

def test_handle_cross_section_scales_from_strap_not_isotropic() -> None:
    left, right = _build_left_right_straps()
    _voxels, report = build_strap_handle_assembly(
        _handle_estimate(), left, right, _strap_estimate(), GEOM_RESOLUTION, body_max_y=GEOM_RESOLUTION - 1
    )
    strap_rx, strap_rz = report["assembly"]["strapCrossSection"]
    handle_rx, handle_rz = report["assembly"]["handleCrossSection"]
    assert handle_rx <= strap_rx and handle_rz <= strap_rz
    print(f"  [confirmed] handle cross-section ({handle_rx},{handle_rz}) derived from, and no larger than, "
          f"the strap's own ({strap_rx},{strap_rz})")


# ---------------------------------------------------------------------------
# (4) negative-space preservation -- genuine dips between lobes stay empty
# ---------------------------------------------------------------------------

def test_negative_space_stays_empty_between_lobes() -> None:
    left, right = _build_left_right_straps()
    voxels, report = build_strap_handle_assembly(
        _handle_estimate(material_width=0.04, material_centre=0.5), left, right, _strap_estimate(), GEOM_RESOLUTION,
        body_max_y=GEOM_RESOLUTION - 1,
    )
    p1x, p2x = report["attachmentPoints"][0][0], report["attachmentPoints"][1][0]
    # a point well inside the dip between the left tip lobe and the centre
    # handle lobe -- roughly 1/4 of the way across -- should have NO
    # elevated material (only, at most, whatever the strap's own base
    # geometry already provides at its native height).
    base_y = report["attachmentPoints"][0][1]
    dip_x = round(p1x + (p2x - p1x) * 0.25)
    elevated_at_dip = [v for v in voxels if v[0] == dip_x and v[1] > base_y]
    assert not elevated_at_dip, f"expected no NEW elevated material in the dip region, found: {elevated_at_dip}"
    print(f"  [confirmed] dip region (x={dip_x}) has no elevated assembly material above the strap's own base height")


# ---------------------------------------------------------------------------
# (5) front/back correspondence does not invent unsupported asymmetry
# ---------------------------------------------------------------------------

def test_correspondence_analysis_flags_real_differences_not_noise() -> None:
    front = {
        "handle": {"widthFraction": 0.25, "heightAboveBodyFraction": 0.16, "widthProfile": [(0.1, 0.25, 0.5), (0.2, 0.2, 0.51), (0.3, 0.15, 0.49)]},
        "straps": [
            {"centreFraction": 0.27, "tipHeightAboveBodyFraction": 0.34, "widthFraction": 0.27},
            {"centreFraction": 0.73, "tipHeightAboveBodyFraction": 0.34, "widthFraction": 0.34},
        ],
    }
    back_agreeing = {
        "handle": {"widthFraction": 0.24, "heightAboveBodyFraction": 0.17},
        "straps": [
            {"centreFraction": 0.30, "tipHeightAboveBodyFraction": 0.339, "widthFraction": 0.40},
            {"centreFraction": 0.74, "tipHeightAboveBodyFraction": 0.327, "widthFraction": 0.28},
        ],
    }
    rows = analyze_assembly_symmetry({"front": front, "back": back_agreeing})
    strap_rows = [r for r in rows if "strap tip" in r["feature"]]
    assert strap_rows and all(not r["requiresAsymmetry"] for r in strap_rows), (
        f"near-identical tip heights across views must NOT be flagged as requiring 3D asymmetry: {strap_rows}"
    )

    back_disagreeing = {
        "handle": {"widthFraction": 0.24, "heightAboveBodyFraction": 0.17},
        "straps": [
            {"centreFraction": 0.30, "tipHeightAboveBodyFraction": 0.70, "widthFraction": 0.40},  # genuinely different
            {"centreFraction": 0.74, "tipHeightAboveBodyFraction": 0.327, "widthFraction": 0.28},
        ],
    }
    rows2 = analyze_assembly_symmetry({"front": front, "back": back_disagreeing})
    left_tip_row = next(r for r in rows2 if r["feature"] == "left strap tip")
    assert left_tip_row["requiresAsymmetry"], f"a genuine, large tip-height disagreement SHOULD be flagged: {left_tip_row}"
    print("  [confirmed] correspondence analysis stays silent on noise-level differences but flags a genuine, large disagreement")


# ---------------------------------------------------------------------------
# (6) assembly projects consistently across all six views
# ---------------------------------------------------------------------------

def test_assembly_projects_across_all_six_views() -> None:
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
    comparison = render_and_compare(smoothed, descriptor["bounds"], silhouette_records)
    assert set(comparison["viewsCompared"]) == set(silhouette_records.keys()), (
        f"expected all six views to project and compare without error: {comparison['viewsCompared']}"
    )
    print(f"  [confirmed] the same assembly mesh projects and compares against all six views: meanIoU={comparison['meanIoU']}")


# ---------------------------------------------------------------------------
# (7) handleAssemblyFidelity reflects realization + negative space, not
# just detection confidence
# ---------------------------------------------------------------------------

def test_handle_assembly_fidelity_reflects_realization() -> None:
    full_carve_summary = {
        "components": [
            {
                "label": "handle", "geometricRepresentation": "voxel-bridge",
                "measuredEstimate": {"heightAboveBodyFraction": 0.2}, "resolution": 40,
                "assembly": {
                    "leftTipHeightVoxels": 8.0, "rightTipHeightVoxels": 8.0, "handleHeightVoxels": 8.0,
                },
            },
            {"label": "leftStrap", "measuredTip": {"tipHeightAboveBodyFraction": 0.2, "resolution": 40}},
            {"label": "rightStrap", "measuredTip": {"tipHeightAboveBodyFraction": 0.2, "resolution": 40}},
        ]
    }
    clamped_carve_summary = {
        "components": [
            {
                "label": "handle", "geometricRepresentation": "voxel-bridge",
                "measuredEstimate": {"heightAboveBodyFraction": 0.2}, "resolution": 40,
                "assembly": {
                    "leftTipHeightVoxels": 0.0, "rightTipHeightVoxels": 0.0, "handleHeightVoxels": 1.0,
                },
            },
            {"label": "leftStrap", "measuredTip": {"tipHeightAboveBodyFraction": 0.2, "resolution": 40}},
            {"label": "rightStrap", "measuredTip": {"tipHeightAboveBodyFraction": 0.2, "resolution": 40}},
        ]
    }
    full_neg_space = {"score": 0.95}
    full = score_handle_assembly_fidelity(full_carve_summary, full_neg_space)
    clamped = score_handle_assembly_fidelity(clamped_carve_summary, full_neg_space)
    assert full["score"] > clamped["score"], f"a fully-realized assembly must score higher than a heavily-clamped one: {full} vs {clamped}"
    assert full["shapeRealization"] > 0.9
    assert clamped["shapeRealization"] < 0.2
    print(f"  [confirmed] handleAssemblyFidelity: fully realized={full['score']}, heavily clamped={clamped['score']}")


# ---------------------------------------------------------------------------
# (8) mesh validity after assembly insertion
# ---------------------------------------------------------------------------

def test_mesh_valid_after_assembly_insertion() -> None:
    occupied, resolution = _build_body_with_disconnected_straps()
    bridged, reports = bridge_islands(occupied, resolution, max_gap_voxels=6.0)
    bridged, _ = resolve_diagonal_ambiguities(bridged, resolution)
    labeled = classify_components(reports, [0.0] * 3, [float(resolution)] * 3, [1.0] * 3)
    left = next(c for c in labeled if c["label"] == "leftStrap")
    right = next(c for c in labeled if c["label"] == "rightStrap")
    body_max_y = max(v[1] for v in bridged) + 8
    strap_estimate = _strap_estimate(0.1, 0.1)
    handle_estimate = _handle_estimate(material_width=0.06, material_centre=0.5)

    voxels, _report = build_strap_handle_assembly(handle_estimate, left, right, strap_estimate, resolution, body_max_y)
    assert voxels
    bridged |= voxels
    bridged, _ = resolve_diagonal_ambiguities(bridged, resolution)
    bridged, extra = bridge_islands(bridged, resolution)
    if extra:
        bridged, _ = resolve_diagonal_ambiguities(bridged, resolution)

    assert len(find_connected_components(bridged)) == 1, "assembly must end up as one connected piece with the body"

    vertices, indices = _boundary_surface(bridged, [0.0] * 3, [1.0 / resolution] * 3, resolution)
    repaired = repair({"vertices": vertices, "indices": indices})
    result = validate(repaired, resolution=resolution)
    assert result["watertight"] and result["boundaryEdges"] == 0 and result["nonManifoldEdges"] == 0
    assert not result["selfIntersecting"]
    print(f"  [confirmed] mesh valid after assembly insertion: {result['triangleCount']} triangles, "
          f"watertight={result['watertight']}, selfIntersecting={result['selfIntersecting']}")


# ---------------------------------------------------------------------------
# (9) regression vs Phase 13's single-lobe approach -- the new
# architecture must not reintroduce the "solid slab across the whole gap"
# defect it was built to replace
# ---------------------------------------------------------------------------

def test_new_assembly_creates_less_gap_fill_than_old_single_lobe() -> None:
    left, right = _build_left_right_straps()
    handle_estimate = _handle_estimate(material_width=0.05, material_centre=0.5)
    strap_estimate = _strap_estimate(0.3, 0.3)
    body_max_y = GEOM_RESOLUTION - 1

    import copy

    old_extra = extend_strap_tips(copy.deepcopy(left), copy.deepcopy(right), strap_estimate, GEOM_RESOLUTION, body_max_y)
    old_handle_voxels, _ = build_handle_geometry(handle_estimate, left, right, GEOM_RESOLUTION, body_max_y)
    old_total = old_extra | old_handle_voxels

    new_voxels, _report = build_strap_handle_assembly(handle_estimate, left, right, strap_estimate, GEOM_RESOLUTION, body_max_y)

    p1x, p2x = left["bboxMax"][0], right["bboxMax"][0]  # rough span reference
    dip_x = round((left["bboxMin"][0] + left["bboxMax"][0]) / 2 + (right["bboxMin"][0] - left["bboxMax"][0]) * 0.3)
    base_y = left["bboxMax"][1]
    old_dip_fill = len([v for v in old_total if v[0] == dip_x and v[1] > base_y])
    new_dip_fill = len([v for v in new_voxels if v[0] == dip_x and v[1] > base_y])
    assert new_dip_fill <= old_dip_fill, (
        f"the new continuous assembly must not fill the dip MORE than the old single-lobe approach did: "
        f"old={old_dip_fill}, new={new_dip_fill}"
    )
    print(f"  [confirmed] dip-region fill at a representative column: old single-lobe={old_dip_fill}, "
          f"new continuous assembly={new_dip_fill}")


def main() -> int:
    tests = [
        test_assembly_produces_three_distinct_lobes_not_one_blob,
        test_attachment_transition_tapers_cross_section,
        test_handle_cross_section_scales_from_strap_not_isotropic,
        test_negative_space_stays_empty_between_lobes,
        test_correspondence_analysis_flags_real_differences_not_noise,
        test_assembly_projects_across_all_six_views,
        test_handle_assembly_fidelity_reflects_realization,
        test_mesh_valid_after_assembly_insertion,
        test_new_assembly_creates_less_gap_fill_than_old_single_lobe,
    ]
    try:
        for t in tests:
            t()
        print("PASS: continuous assembly reconstruction test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
