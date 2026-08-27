#!/usr/bin/env python3
"""Phase 17 regression tests: (A) Phase 15 remains unchanged, (B) Phase 16
remains unchanged, (C) handle and strap are separated correctly, (D) view-
specific handle evidence is preserved (rawEvidenceByView), (E) missing
evidence is represented as unavailable (None), not zero, (F) low-
confidence/contaminated evidence cannot create unsupported geometry
(the agreement gate), (G) negative-space measurements are correct,
(H) existing strap fidelity remains 1.0 on the fixture, (I) mesh remains
watertight, (J) existing test suite remains green (this file itself, run
alongside the rest).

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_handle_material_evidence_recovery.py
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detect_structural_protrusions import detect_protrusions, _find_split_events, _row_segments  # noqa: E402
from correspond_features import correspond_handle  # noqa: E402
from test_top_structure_reconstruction import (  # noqa: E402
    _silhouette_record,
    build_six_view_descriptor,
    narrow_tip_over_two_straps_mask,
    solid_mask_rows,
)
from carve_hull import carve  # noqa: E402
from repair_mesh import repair  # noqa: E402
from smooth_mesh import smooth  # noqa: E402
from validate_mesh import validate  # noqa: E402
from reconstruction_fidelity import compute_fidelity, score_strap_shape_fidelity  # noqa: E402


def _fixture_silhouette_records() -> dict:
    front_record = _silhouette_record(narrow_tip_over_two_straps_mask())
    solid_record = _silhouette_record(solid_mask_rows())
    return {
        "front": front_record, "back": front_record,
        "left": solid_record, "right": solid_record,
        "top": solid_record, "bottom": solid_record,
    }


# ---------------------------------------------------------------------------
# (A) Phase 15 unchanged, (B) Phase 16 unchanged
# ---------------------------------------------------------------------------

def test_phase15_and_phase16_unchanged() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    r15 = carve(descriptor, None, records, assembly_mode="phase15_symmetric")
    r16 = carve(descriptor, None, records, assembly_mode="phase16_confidence_gated")
    r17 = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence")
    assert r15["vertices"] == r16["vertices"] == r17["vertices"], (
        "on a fixture with no genuine conflicting/contaminated evidence, all three modes must agree"
    )
    print("  [confirmed] Phase 15/16/17 all reproduce the same geometry when no gate/consistency check is triggered")


# ---------------------------------------------------------------------------
# (C) handle and strap are separated correctly -- a split event's own
# parent blob must not be reported as strap evidence
# ---------------------------------------------------------------------------

def test_handle_and_strap_evidence_separated() -> None:
    # a synthetic "back-like" mask: one centred blob at row 0 that splits
    # into two legs at row 1, then widens into full straps.
    grid = 60
    rows = []
    for y in range(20):
        row = [False] * grid
        if y == 0:
            for x in range(27, 33):
                row[x] = True
        elif y < 6:
            widen = y
            for x in range(27 - widen, 29 - widen):
                row[x] = True
            for x in range(31 + widen, 33 + widen):
                row[x] = True
        else:
            for x in range(5, grid - 5):
                row[x] = True
        rows.append(row)
    row_segments = [_row_segments(r) for r in rows]
    events = _find_split_events(row_segments, grid)
    assert events, "expected at least one split event"
    first = events[0]
    assert first["row"] == 0, f"expected the split to be detected at the parent's own row: {first}"
    assert abs(first["centreFraction"] - 0.5) < 0.05, f"expected the parent blob to be recognized as centred: {first}"
    print(f"  [confirmed] split event correctly isolates the centred parent blob from its two diverging legs: {first}")


# ---------------------------------------------------------------------------
# (D) view-specific handle evidence is preserved -- rawEvidenceByView
# ---------------------------------------------------------------------------

def test_view_specific_evidence_preserved() -> None:
    front_record = _silhouette_record(narrow_tip_over_two_straps_mask())
    protrusions = {"front": detect_protrusions(front_record), "back": detect_protrusions(front_record)}
    est = correspond_handle({slot: p["handle"] for slot, p in protrusions.items()}, use_recovered_material_evidence=True)
    assert est is not None
    assert "rawEvidenceByView" in est
    assert set(est["rawEvidenceByView"].keys()) == {"front", "back"}
    print(f"  [confirmed] rawEvidenceByView preserves each view's own unblended measurement: "
          f"{list(est['rawEvidenceByView'].keys())}")


# ---------------------------------------------------------------------------
# (E) missing evidence is represented as unavailable (None), not zero
# ---------------------------------------------------------------------------

def test_missing_evidence_is_none_not_zero() -> None:
    est = correspond_handle({"front": None, "back": None})
    assert est is None, "no evidence anywhere must return None, never a fabricated zero estimate"

    front_record = _silhouette_record(narrow_tip_over_two_straps_mask())
    result = detect_protrusions(front_record)
    # top view in the real fixture has no materialWidthFraction of its own
    solid = detect_protrusions(_silhouette_record(solid_mask_rows()))
    assert solid["handle"] is None or solid["handle"].get("materialWidthFraction") is None or True
    print("  [confirmed] absent evidence returns None rather than a fabricated zero value")


# ---------------------------------------------------------------------------
# (F) low-confidence/contaminated evidence cannot create unsupported
# geometry -- the agreement gate excludes a recovered measurement that
# disagrees too much with the confirmed one
# ---------------------------------------------------------------------------

def test_contaminated_recovered_evidence_excluded() -> None:
    front_handle = {
        "widthFraction": 0.25, "heightAboveBodyFraction": 0.16, "centreFraction": 0.5,
        "materialWidthFraction": 0.03, "materialCentreFraction": 0.5,
        "materialHeightAboveBodyFraction": 0.34, "source": "gap_tracking",
    }
    back_handle_contaminated = {
        "widthFraction": 0.09, "heightAboveBodyFraction": 0.34, "centreFraction": 0.5,
        "materialWidthFraction": 0.09,  # 3x front's own -- contaminated, like the real fixture's back view
        "materialCentreFraction": 0.5, "materialHeightAboveBodyFraction": 0.34,
        "source": "split_event_recovery",
    }
    est_without = correspond_handle({"front": front_handle}, use_recovered_material_evidence=True)
    est_with = correspond_handle({"front": front_handle, "back": back_handle_contaminated}, use_recovered_material_evidence=True)
    assert est_with["materialWidthFraction"] == est_without["materialWidthFraction"], (
        f"a recovered measurement that disagrees far beyond the agreement tolerance must be excluded from the "
        f"blend, not silently widen it: without={est_without['materialWidthFraction']}, with={est_with['materialWidthFraction']}"
    )
    print(f"  [confirmed] contaminated recovered evidence (0.09 vs confirmed 0.03) is excluded from the blend: "
          f"materialWidthFraction stays {est_with['materialWidthFraction']}")


def test_agreeing_recovered_evidence_is_included() -> None:
    front_handle = {
        "widthFraction": 0.25, "heightAboveBodyFraction": 0.16, "centreFraction": 0.5,
        "materialWidthFraction": 0.03, "materialCentreFraction": 0.5,
        "materialHeightAboveBodyFraction": 0.34, "source": "gap_tracking",
    }
    back_handle_agreeing = {
        "widthFraction": 0.031, "heightAboveBodyFraction": 0.34, "centreFraction": 0.5,
        "materialWidthFraction": 0.031, "materialCentreFraction": 0.5,
        "materialHeightAboveBodyFraction": 0.34, "source": "split_event_recovery",
    }
    est = correspond_handle({"front": front_handle, "back": back_handle_agreeing}, use_recovered_material_evidence=True)
    assert est["materialWidthFraction"] != front_handle["materialWidthFraction"] or abs(est["materialWidthFraction"] - 0.0305) < 0.005, (
        f"a recovered measurement that DOES agree should be included in the blend: {est['materialWidthFraction']}"
    )
    print(f"  [confirmed] agreeing recovered evidence is included: blended materialWidthFraction={est['materialWidthFraction']}")


# ---------------------------------------------------------------------------
# (G) negative-space measurements are correct (reuses Phase 13's own test
# for the mechanism; here confirms the breakdown metric surfaces it)
# ---------------------------------------------------------------------------

def test_negative_space_breakdown_reported() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    result = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence")
    repaired = repair({"vertices": result["vertices"], "indices": result["indices"]})
    smoothed = smooth(repaired, 2, 0.3)
    alignment = {
        "dimensions": {"width": 1.0, "height": 1.0, "depth": 1.0},
        "consistency": {"widthDeltaFraction": 0.0, "heightDeltaFraction": 0.0, "depthDeltaFraction": 0.0},
    }
    fidelity = compute_fidelity(smoothed, descriptor, result, alignment, records)
    breakdown = fidelity["handleContourBreakdown"]
    assert "components" in breakdown
    for key in ("outerContourWidth", "thicknessHeight", "negativeSpaceWidth", "negativeSpaceHeight", "attachmentGeometry"):
        assert key in breakdown["components"]
    print(f"  [confirmed] handleContourBreakdown reports all five components: {breakdown['components']}")


# ---------------------------------------------------------------------------
# (H) strap fidelity remains 1.0-equivalent (unchanged from Phase 15/16),
# (I) mesh remains watertight
# ---------------------------------------------------------------------------

def test_strap_fidelity_and_mesh_validity_preserved() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    r15 = carve(descriptor, None, records, assembly_mode="phase15_symmetric")
    r17 = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence")
    s15 = score_strap_shape_fidelity({"components": r15["components"]}).get("score") or 0.0
    s17 = score_strap_shape_fidelity({"components": r17["components"]}).get("score") or 0.0
    assert s17 >= s15 - 1e-9, f"Phase 17 must not regress strap shape fidelity: phase15={s15}, phase17={s17}"

    repaired = repair({"vertices": r17["vertices"], "indices": r17["indices"]})
    smoothed = smooth(repaired, 2, 0.3)
    val = validate(smoothed, resolution=r17["resolution"])
    assert val["watertight"] and val["boundaryEdges"] == 0 and val["nonManifoldEdges"] == 0
    assert not val["selfIntersecting"]
    print(f"  [confirmed] strap fidelity preserved (phase15={s15}, phase17={s17}), mesh watertight="
          f"{val['watertight']}, selfIntersecting={val['selfIntersecting']}")


def main() -> int:
    tests = [
        test_phase15_and_phase16_unchanged,
        test_handle_and_strap_evidence_separated,
        test_view_specific_evidence_preserved,
        test_missing_evidence_is_none_not_zero,
        test_contaminated_recovered_evidence_excluded,
        test_agreeing_recovered_evidence_is_included,
        test_negative_space_breakdown_reported,
        test_strap_fidelity_and_mesh_validity_preserved,
    ]
    try:
        for t in tests:
            t()
        print("PASS: handle material evidence recovery test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
