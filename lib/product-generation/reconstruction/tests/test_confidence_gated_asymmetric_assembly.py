#!/usr/bin/env python3
"""Phase 16 regression tests: (A) Phase 15 baseline reproduced unchanged,
(B) high-confidence genuine disagreement activates asymmetry, (C) low-
confidence disagreement does not activate asymmetry, (D) high-confidence
agreement does not create unnecessary asymmetry, (E) maximum asymmetric
displacement is enforced, (F) strap fidelity is protected, (G) mesh
validity remains intact, (H) asymmetric diagnostics contain real values
and correct pass/fail states.

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_confidence_gated_asymmetric_assembly.py
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from correspond_features import (  # noqa: E402
    correspond_straps,
    apply_confidence_gated_correction,
    MIN_CONFIDENCE_FOR_ASYMMETRY,
    MIN_NORMALIZED_DISAGREEMENT_FOR_ASYMMETRY,
    MAX_ASYMMETRIC_DISPLACEMENT_FRACTION,
)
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
# (A) Phase 15 baseline reproduced unchanged
# ---------------------------------------------------------------------------

def test_phase15_baseline_unchanged() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    default_call = carve(descriptor, None, records)
    explicit_call = carve(descriptor, None, records, assembly_mode="phase15_symmetric")
    assert default_call["vertices"] == explicit_call["vertices"]
    assert default_call["indices"] == explicit_call["indices"]
    for c in default_call["components"]:
        if c.get("label") in ("leftStrap", "rightStrap"):
            assert "asymmetryDiagnostics" not in c, "Phase 15 mode must not attach Phase 16 diagnostics"
    print("  [confirmed] omitting assembly_mode reproduces phase15_symmetric exactly, no asymmetry diagnostics attached")


# ---------------------------------------------------------------------------
# (B) high-confidence genuine disagreement activates asymmetry
# ---------------------------------------------------------------------------

def test_high_confidence_disagreement_activates_asymmetry() -> None:
    # back's own silhouette mirrors left<->right relative to centre (0.5),
    # so back's own candidate matching front's LEFT strap (centre 0.27)
    # must itself sit near centre 0.73 (1 - 0.27).
    front_straps = [
        {"centreFraction": 0.27, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.27},
        {"centreFraction": 0.73, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.34},
    ]
    back_straps = [
        {"centreFraction": 0.73, "tipHeightAboveBodyFraction": 0.70, "widthFraction": 0.27},  # matches front's LEFT strap, genuinely different height, agrees on width
        {"centreFraction": 0.27, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.34},
    ]
    result = correspond_straps(
        {"front": front_straps, "back": back_straps},
        {"front": True, "back": True},  # both isolated -> both HIGH confidence
        assembly_mode="phase16_confidence_gated",
    )
    left = next(s for s in result["sides"] if s["label"] == "leftStrap")
    diag = left["asymmetryDiagnostics"]
    assert diag["asymmetryGate"] == "PASS", f"expected the gate to pass for a genuine, confident disagreement: {diag}"
    assert diag["normalizedDisagreement"] >= MIN_NORMALIZED_DISAGREEMENT_FOR_ASYMMETRY
    assert min(diag["frontConfidence"], diag["backConfidence"]) >= 0 and max(diag["frontConfidence"], diag["backConfidence"]) >= MIN_CONFIDENCE_FOR_ASYMMETRY
    print(f"  [confirmed] high-confidence genuine disagreement activates asymmetry: {diag}")


# ---------------------------------------------------------------------------
# (C) low-confidence disagreement does NOT activate asymmetry
# ---------------------------------------------------------------------------

def test_low_confidence_disagreement_does_not_activate() -> None:
    front_straps = [
        {"centreFraction": 0.27, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.27},
        {"centreFraction": 0.73, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.34},
    ]
    back_straps = [
        # width disagrees a lot -> confidence stays SINGLE_VIEW (low), even though heights differ a lot too
        {"centreFraction": 0.73, "tipHeightAboveBodyFraction": 0.70, "widthFraction": 0.10},
        {"centreFraction": 0.27, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.34},
    ]
    result = correspond_straps(
        {"front": front_straps, "back": back_straps},
        {"front": True, "back": False},  # back's own handle detection failed -> low isolation too
        assembly_mode="phase16_confidence_gated",
    )
    left = next(s for s in result["sides"] if s["label"] == "leftStrap")
    diag = left["asymmetryDiagnostics"]
    assert diag["asymmetryGate"] != "PASS", f"expected the gate to FAIL when confidence is too low despite disagreement: {diag}"
    print(f"  [confirmed] low-confidence disagreement does not activate asymmetry: {diag}")


# ---------------------------------------------------------------------------
# (D) high-confidence AGREEMENT does not create unnecessary asymmetry
# ---------------------------------------------------------------------------

def test_high_confidence_agreement_stays_symmetric() -> None:
    front_straps = [
        {"centreFraction": 0.27, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.27},
        {"centreFraction": 0.73, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.34},
    ]
    back_straps = [
        {"centreFraction": 0.73, "tipHeightAboveBodyFraction": 0.305, "widthFraction": 0.28},  # agrees closely
        {"centreFraction": 0.27, "tipHeightAboveBodyFraction": 0.30, "widthFraction": 0.34},
    ]
    result = correspond_straps(
        {"front": front_straps, "back": back_straps},
        {"front": True, "back": True},
        assembly_mode="phase16_confidence_gated",
    )
    left = next(s for s in result["sides"] if s["label"] == "leftStrap")
    diag = left["asymmetryDiagnostics"]
    assert diag["asymmetryGate"] == "FAIL_INSUFFICIENT_DISAGREEMENT", f"expected agreement to keep the gate closed: {diag}"
    assert diag["correction"] == {"front": 0.0, "back": 0.0}
    print(f"  [confirmed] high-confidence AGREEMENT does not trigger asymmetry (matches the real fixture's own result): {diag}")


# ---------------------------------------------------------------------------
# (E) maximum asymmetric displacement is enforced
# ---------------------------------------------------------------------------

def test_max_displacement_enforced() -> None:
    # an EXTREME confidence imbalance (front's confidence dwarfs back's) --
    # without the cap, the confidence-weighted average would sit almost
    # exactly at front's own value (displacement ~0.4, i.e. 0.5x the
    # spread); the cap cuts this to 0.3x the spread, a genuinely SMALLER
    # bound this test confirms actually binds, not just a restatement of
    # the weighted-average's own natural range.
    diag = apply_confidence_gated_correction("TEST_FEATURE", 0.10, 1.0, 0.90, 0.01)
    assert diag["asymmetryGate"] == "PASS"
    plain_average = (0.10 + 0.90) / 2
    max_allowed_move = MAX_ASYMMETRIC_DISPLACEMENT_FRACTION * abs(0.10 - 0.90)
    uncapped_confidence_weighted = (0.10 * 1.0 + 0.90 * 0.01) / 1.01
    uncapped_move = abs(uncapped_confidence_weighted - plain_average)
    assert uncapped_move > max_allowed_move, (
        f"test setup must actually exercise the cap (uncapped move {uncapped_move} must exceed the cap {max_allowed_move})"
    )
    actual_move = abs(diag["finalValue"] - plain_average)
    assert actual_move <= max_allowed_move + 1e-9, (
        f"the blend must never move further from the plain average than the configured cap: "
        f"moved {actual_move}, cap {max_allowed_move}: {diag}"
    )
    assert diag["finalValue"] != 0.10, "the correction must not simply discard the weaker view's evidence entirely"
    print(f"  [confirmed] max displacement enforced: uncapped would have moved {uncapped_move:.4f}, "
          f"actual capped move {actual_move:.4f} <= cap {max_allowed_move:.4f}: {diag}")


# ---------------------------------------------------------------------------
# (F) strap fidelity is protected -- Phase 16 mode must not regress
# strapShapeFidelity on the real-shaped fixture
# ---------------------------------------------------------------------------

def test_strap_fidelity_protected() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    alignment = {
        "dimensions": {"width": 1.0, "height": 1.0, "depth": 1.0},
        "consistency": {"widthDeltaFraction": 0.0, "heightDeltaFraction": 0.0, "depthDeltaFraction": 0.0},
    }
    result15 = carve(descriptor, None, records, assembly_mode="phase15_symmetric")
    result16 = carve(descriptor, None, records, assembly_mode="phase16_confidence_gated")
    strap_fidelity_15 = score_strap_shape_fidelity({"components": result15["components"]})
    strap_fidelity_16 = score_strap_shape_fidelity({"components": result16["components"]})
    s15 = strap_fidelity_15.get("score") or 0.0
    s16 = strap_fidelity_16.get("score") or 0.0
    assert s16 >= s15 - 1e-9, f"Phase 16 must not regress strapShapeFidelity: phase15={s15}, phase16={s16}"
    print(f"  [confirmed] strapShapeFidelity preserved: phase15={s15}, phase16={s16}")


# ---------------------------------------------------------------------------
# (G) mesh validity remains intact in Phase 16 mode
# ---------------------------------------------------------------------------

def test_mesh_valid_in_phase16_mode() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    result = carve(descriptor, None, records, assembly_mode="phase16_confidence_gated")
    repaired = repair({"vertices": result["vertices"], "indices": result["indices"]})
    smoothed = smooth(repaired, 2, 0.3)
    val = validate(smoothed, resolution=result["resolution"])
    assert val["watertight"] and val["boundaryEdges"] == 0 and val["nonManifoldEdges"] == 0
    assert not val["selfIntersecting"]
    print(f"  [confirmed] mesh valid in phase16_confidence_gated mode: {val['triangleCount']} triangles, "
          f"watertight={val['watertight']}, selfIntersecting={val['selfIntersecting']}")


# ---------------------------------------------------------------------------
# (H) asymmetric diagnostics contain real values and correct pass/fail states
# ---------------------------------------------------------------------------

def test_diagnostics_contain_real_values() -> None:
    diag_pass = apply_confidence_gated_correction("F", 0.2, 0.9, 0.8, 0.85)
    diag_fail_conf = apply_confidence_gated_correction("F", 0.2, 0.5, 0.8, 0.5)
    diag_fail_agree = apply_confidence_gated_correction("F", 0.5, 0.9, 0.51, 0.9)
    for d in (diag_pass, diag_fail_conf, diag_fail_agree):
        for key in ("feature", "frontConfidence", "backConfidence", "frontMeasurement", "backMeasurement",
                    "normalizedDisagreement", "asymmetryGate", "correction", "direction", "finalValue"):
            assert key in d, f"missing diagnostic field {key}: {d}"
    assert diag_pass["asymmetryGate"] == "PASS"
    assert diag_fail_conf["asymmetryGate"] == "FAIL_LOW_CONFIDENCE"
    assert diag_fail_agree["asymmetryGate"] == "FAIL_INSUFFICIENT_DISAGREEMENT"
    assert diag_pass["finalValue"] is not None and diag_pass["direction"] in ("toward_front", "toward_back")
    print(f"  [confirmed] diagnostics carry real values and correct gate states: "
          f"PASS={diag_pass['asymmetryGate']}, low-conf={diag_fail_conf['asymmetryGate']}, "
          f"agreement={diag_fail_agree['asymmetryGate']}")


def main() -> int:
    tests = [
        test_phase15_baseline_unchanged,
        test_high_confidence_disagreement_activates_asymmetry,
        test_low_confidence_disagreement_does_not_activate,
        test_high_confidence_agreement_stays_symmetric,
        test_max_displacement_enforced,
        test_strap_fidelity_protected,
        test_mesh_valid_in_phase16_mode,
        test_diagnostics_contain_real_values,
    ]
    try:
        for t in tests:
            t()
        print("PASS: confidence-gated asymmetric assembly test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
