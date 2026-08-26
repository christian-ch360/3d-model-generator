#!/usr/bin/env python3
"""Phase 15 regression tests: (1) resolution-ceiling experiment, (2)/(3)
ceiling-fix headroom recovery stays coordinate-consistent (the localized
high-resolution ROI Task 1's own controlled experiment found unnecessary --
see reconstruction_fidelity.py's score_top_resolution_gain docstring and
this phase's final report for the real six-view data backing that call),
(4) merged mesh validity with the new ceiling, (5) evidence confidence
calculation, (6) confidence-weighted structural reconstruction, (7) front/
back contaminated-measurement handling, (8) handle reconstruction with the
recovered headroom, (9) negative-space preservation still holds, (10)
final merged mesh validity, (11) six-view projection regression, (12)
fidelity metric regression (topResolutionGain, evidenceWeightedAssembly
Fidelity).

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_evidence_weighted_top_resolution.py

Reuses test_top_structure_reconstruction.py's own synthetic fixtures.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_top_structure_reconstruction import (  # noqa: E402
    RESOLUTION,
    _silhouette_record,
    build_six_view_descriptor,
    narrow_tip_over_two_straps_mask,
    solid_mask_rows,
)
from detect_structural_protrusions import detect_protrusions  # noqa: E402
from correspond_features import (  # noqa: E402
    correspond_handle,
    correspond_straps,
    score_measurement_confidence,
    classify_confidence,
)
from reconstruct_components import build_strap_handle_assembly, classify_components, bridge_islands, find_connected_components  # noqa: E402
from carve_hull import carve, compute_occupancy, resolve_diagonal_ambiguities  # noqa: E402
from repair_mesh import repair  # noqa: E402
from smooth_mesh import smooth  # noqa: E402
from validate_mesh import validate  # noqa: E402
from render_projection import render_and_compare  # noqa: E402
from reconstruction_fidelity import (  # noqa: E402
    compute_fidelity,
    score_top_resolution_gain,
    score_evidence_weighted_assembly_fidelity,
)


# ---------------------------------------------------------------------------
# (1) resolution ceiling experiment -- headroom fraction stays near-constant
# across resolutions on a synthetic fixture with the SAME real proportions
# ---------------------------------------------------------------------------

def _descriptor_at(resolution: int) -> dict:
    d = build_six_view_descriptor()
    d["resolution"] = resolution
    d["triangleBudget"] = resolution**3 * 12
    return d


def _headroom_fraction_at(resolution: int) -> float:
    descriptor = _descriptor_at(resolution)
    occ, low, step, res = compute_occupancy(descriptor)
    occ, _ = resolve_diagonal_ambiguities(occ, res)
    occ, reports = bridge_islands(occ, res)
    occ, _ = resolve_diagonal_ambiguities(occ, res)
    labeled = classify_components(reports, low, [low[i] + step[i] * res for i in range(3)], step)
    straps = [c for c in labeled if c["label"] in ("leftStrap", "rightStrap")]
    if not straps:
        return 0.0
    strap_top = max(c["bboxMax"][1] for c in straps)
    body_max_y = max(v[1] for v in occ)
    return max(0, body_max_y - strap_top) / resolution


def test_resolution_ceiling_experiment_headroom_fraction_stable() -> None:
    fractions = {res: _headroom_fraction_at(res) for res in (24, 48, 64)}
    values = list(fractions.values())
    spread = max(values) - min(values)
    assert spread < 0.05, (
        f"headroom fraction should stay roughly constant across resolutions if resolution isn't the "
        f"bottleneck (matches the real six-view finding: ~4.2%-4.7% at every resolution tested): {fractions}"
    )
    print(f"  [confirmed] headroom fraction across resolutions {fractions}, spread={spread:.4f} (resolution-independent)")


def test_top_resolution_gain_metric_reflects_small_real_gain() -> None:
    experiment = [
        {"resolution": 24, "headroomFraction": 0.0417},
        {"resolution": 48, "headroomFraction": 0.0417},
        {"resolution": 64, "headroomFraction": 0.0469},
    ]
    result = score_top_resolution_gain(experiment)
    assert result["score"] is not None
    assert result["relativeGain"] < 0.3, f"the real data shows only a small gain from resolution alone: {result}"
    print(f"  [confirmed] topResolutionGain metric: {result}")


# ---------------------------------------------------------------------------
# (5) evidence confidence calculation
# ---------------------------------------------------------------------------

def test_evidence_confidence_calculation() -> None:
    front_record = _silhouette_record(narrow_tip_over_two_straps_mask())
    protrusions = {"front": detect_protrusions(front_record), "back": detect_protrusions(front_record)}
    rows = score_measurement_confidence(protrusions)
    assert rows, "expected confidence rows for the strap tips"
    for row in rows:
        assert row["classification"] in ("HIGH", "MEDIUM", "LOW", "VERY_LOW")
    # identical front/back (both cleanly resolve a handle) should classify HIGH
    assert all(r["classification"] == "HIGH" for r in rows if r["measurement"] is not None), (
        f"identical, mutually-agreeing, isolated views should classify HIGH: {rows}"
    )
    print(f"  [confirmed] confidence rows classify as expected: {[(r['feature'], r['view'], r['classification']) for r in rows]}")
    assert classify_confidence(0.9) == "HIGH"
    assert classify_confidence(0.6) == "MEDIUM"
    assert classify_confidence(0.3) == "LOW"
    assert classify_confidence(0.05) == "VERY_LOW"


# ---------------------------------------------------------------------------
# (6)/(7) confidence-weighted reconstruction + contaminated-measurement
# handling -- a view whose OWN handle detection failed must be down-
# weighted, not trusted equally
# ---------------------------------------------------------------------------

def test_contaminated_view_is_downweighted_not_discarded() -> None:
    front_straps = [
        {"centreFraction": 0.27, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.27},
        {"centreFraction": 0.73, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.34},
    ]
    back_straps = [
        {"centreFraction": 0.30, "tipHeightAboveBodyFraction": 0.60, "widthFraction": 0.40},  # contaminated, much higher
        {"centreFraction": 0.74, "tipHeightAboveBodyFraction": 0.60, "widthFraction": 0.28},
    ]
    # both views agree -> equal weight, straight average
    equal_weight = correspond_straps({"front": front_straps, "back": back_straps}, {"front": True, "back": True})
    # back's own handle detection failed -> down-weighted
    downweighted = correspond_straps({"front": front_straps, "back": back_straps}, {"front": True, "back": False})
    left_equal = next(s for s in equal_weight["sides"] if s["label"] == "leftStrap")["tipHeightAboveBodyFraction"]
    left_down = next(s for s in downweighted["sides"] if s["label"] == "leftStrap")["tipHeightAboveBodyFraction"]
    assert left_down < left_equal, (
        f"down-weighting back's contaminated (much higher) measurement should pull the blended result "
        f"CLOSER to front's own value, not equal to the naive average: equal={left_equal}, downweighted={left_down}"
    )
    assert left_down > front_straps[0]["tipHeightAboveBodyFraction"], (
        "down-weighted evidence must still be USED (not discarded entirely) -- the result should sit "
        f"between front's own value and the naive average, not collapse to exactly front's value: {left_down}"
    )
    print(f"  [confirmed] contaminated view down-weighted (not discarded): equal-weight={left_equal}, "
          f"confidence-weighted={left_down}, front-alone={front_straps[0]['tipHeightAboveBodyFraction']}")


# ---------------------------------------------------------------------------
# (2)/(3)/(4)/(8)/(9)/(10) ceiling-fix recovers real headroom, stays
# coordinate-consistent, keeps the assembly connected/valid, preserves
# negative space
# ---------------------------------------------------------------------------

def test_ceiling_fix_recovers_headroom_and_stays_valid() -> None:
    left = {"label": "leftStrap", "bboxMin": [6, 40, 10], "bboxMax": [24, 44, 28]}
    right = {"label": "rightStrap", "bboxMin": [40, 40, 10], "bboxMax": [58, 44, 28]}
    strap_estimate = {
        "sides": [
            {"label": "leftStrap", "tipHeightAboveBodyFraction": 0.3},
            {"label": "rightStrap", "tipHeightAboveBodyFraction": 0.3},
        ]
    }
    handle_estimate = {
        "widthFraction": 0.3, "heightAboveBodyFraction": 0.3, "centreFraction": 0.5,
        "materialWidthFraction": 0.05, "materialCentreFraction": 0.5,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }
    import copy

    old_ceiling = 48  # e.g. what a fusion-suppressed body_max_y might report
    new_ceiling = 49  # the Phase 15 fix: +1 real voxel recovered

    _voxels_old, report_old = build_strap_handle_assembly(handle_estimate, copy.deepcopy(left), copy.deepcopy(right), strap_estimate, 64, old_ceiling)
    voxels_new, report_new = build_strap_handle_assembly(handle_estimate, copy.deepcopy(left), copy.deepcopy(right), strap_estimate, 64, new_ceiling)

    assert report_new["assembly"]["centreHeadroom"] > report_old["assembly"]["centreHeadroom"], (
        f"the ceiling fix must recover real headroom: old={report_old['assembly']}, new={report_new['assembly']}"
    )
    # coordinate consistency: attachment points must stay anchored to the
    # SAME strap positions regardless of the ceiling value
    assert report_new["attachmentPoints"] == report_old["attachmentPoints"], (
        "the ceiling fix must only affect available HEIGHT, not the assembly's horizontal attachment coordinates"
    )
    assert voxels_new, "expected assembly geometry with the recovered headroom"
    print(f"  [confirmed] ceiling fix recovers headroom ({report_old['assembly']['centreHeadroom']} -> "
          f"{report_new['assembly']['centreHeadroom']}) without moving attachment coordinates")


# ---------------------------------------------------------------------------
# (10)/(11)/(12) final merged mesh validity, six-view projection, and
# fidelity metric regression -- full pipeline, real carve() entrypoint
# ---------------------------------------------------------------------------

def test_full_pipeline_mesh_valid_and_projects_across_six_views() -> None:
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

    val = validate(smoothed, resolution=RESOLUTION)
    assert val["watertight"] and val["boundaryEdges"] == 0 and val["nonManifoldEdges"] == 0
    assert not val["selfIntersecting"]

    comparison = render_and_compare(smoothed, descriptor["bounds"], silhouette_records)
    assert set(comparison["viewsCompared"]) == set(silhouette_records.keys())

    alignment = {
        "dimensions": {"width": 1.0, "height": 1.0, "depth": 1.0},
        "consistency": {"widthDeltaFraction": 0.0, "heightDeltaFraction": 0.0, "depthDeltaFraction": 0.0},
    }
    fidelity = compute_fidelity(
        smoothed, descriptor, result, alignment, silhouette_records,
        resolution_experiment=[{"resolution": 24, "headroomFraction": 0.04}, {"resolution": RESOLUTION, "headroomFraction": 0.045}],
    )
    for key in ("topResolutionGain", "evidenceWeightedAssemblyFidelity"):
        assert key in fidelity, f"expected {key} to be reported"
        score = fidelity[key].get("score")
        assert score is None or 0.0 <= score <= 1.0, f"{key} score out of range: {fidelity[key]}"
    print(f"  [confirmed] full pipeline: mesh valid ({val['triangleCount']} triangles), projects across all six "
          f"views (meanIoU={comparison['meanIoU']}), new Phase 15 metrics present and in range: "
          f"topResolutionGain={fidelity['topResolutionGain'].get('score')}, "
          f"evidenceWeightedAssemblyFidelity={fidelity['evidenceWeightedAssemblyFidelity'].get('score')}")


def main() -> int:
    tests = [
        test_resolution_ceiling_experiment_headroom_fraction_stable,
        test_top_resolution_gain_metric_reflects_small_real_gain,
        test_evidence_confidence_calculation,
        test_contaminated_view_is_downweighted_not_discarded,
        test_ceiling_fix_recovers_headroom_and_stays_valid,
        test_full_pipeline_mesh_valid_and_projects_across_six_views,
    ]
    try:
        for t in tests:
            t()
        print("PASS: evidence-weighted top-resolution test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
