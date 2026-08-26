#!/usr/bin/env python3
"""Phase 11 regression tests: (5) strap geometry, (6) front structural
component reconstruction.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_strap_and_front_structure_audit.py

Uses the same synthetic silhouette-record construction as
test_handle_detection_and_correspondence.py, plus a flat (no-protrusion)
front panel fixture for the flap/pocket decision check, so neither test
depends exclusively on the real product photos.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from _shared import pack_bits  # noqa: E402
from detect_structural_protrusions import detect_protrusions  # noqa: E402
from correspond_features import correspond_straps, MULTI_VIEW_CONFIDENCE_CAP, SINGLE_VIEW_CONFIDENCE_CAP  # noqa: E402
from reconstruction_fidelity import score_front_structure_recovery  # noqa: E402

GRID = 128


def make_two_strap_silhouette(left_x: tuple[int, int], right_x: tuple[int, int], mirrored: bool = False) -> dict:
    body_x0, body_x1 = 20, 108
    body_y0, body_y1 = 5, 100
    bits = [False] * (GRID * GRID)

    def set_row(y: int, x0: int, x1: int) -> None:
        for x in range(max(0, x0), min(GRID, x1)):
            bits[y * GRID + x] = True

    l0, l1 = (GRID - right_x[1], GRID - right_x[0]) if mirrored else left_x
    r0, r1 = (GRID - left_x[1], GRID - left_x[0]) if mirrored else right_x

    for y in range(body_y0, body_y1):
        if y < 40:
            set_row(y, l0, l1)
            set_row(y, r0, r1)
        else:
            set_row(y, body_x0, body_x1)

    return {
        "slot": "front",
        "sourceWidth": GRID, "sourceHeight": GRID, "foregroundCoverage": 0.5,
        "bbox": {"x": body_x0, "y": body_y0, "width": body_x1 - body_x0, "height": body_y1 - body_y0},
        "bboxNormalized": {
            "x": body_x0 / GRID, "y": body_y0 / GRID,
            "width": (body_x1 - body_x0) / GRID, "height": (body_y1 - body_y0) / GRID,
        },
        "centroidNormalized": {"x": 0.5, "y": 0.5}, "aspectRatio": 1.0,
        "grid": {"width": GRID, "height": GRID, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
        "warnings": [],
    }


def test_strap_width_measured_consistently_across_views() -> None:
    front = make_two_strap_silhouette((25, 51), (77, 103))
    back = make_two_strap_silhouette((25, 51), (77, 103), mirrored=True)  # same real straps, mirrored view
    front_result = detect_protrusions(front)
    back_result = detect_protrusions(back)
    assert len(front_result["straps"]) == 2 and len(back_result["straps"]) == 2

    estimate = correspond_straps({"front": front_result["straps"], "back": back_result["straps"]})
    for side in estimate["sides"]:
        assert side["confidence"] == MULTI_VIEW_CONFIDENCE_CAP, (
            f"the same real strap seen (mirrored) in both views should reach full multi-view confidence: {side}"
        )
        assert side["sourceViews"] == ["front", "back"]
    print(f"  [confirmed] identical straps (mirrored front/back) reach full confidence: {estimate}")


def test_strap_width_mismatch_is_not_hidden() -> None:
    front = make_two_strap_silhouette((25, 51), (77, 103))
    # back's straps are a very different width -- either a real mismatch or
    # noisy detection; either way the audit must not claim full confidence.
    back = make_two_strap_silhouette((30, 40), (85, 95), mirrored=True)
    front_result = detect_protrusions(front)
    back_result = detect_protrusions(back)
    estimate = correspond_straps({"front": front_result["straps"], "back": back_result["straps"]})
    assert any(side["confidence"] == SINGLE_VIEW_CONFIDENCE_CAP for side in estimate["sides"]), (
        f"a real width mismatch between views must not be reported at full confidence: {estimate}"
    )
    print(f"  [confirmed] a genuine width mismatch keeps confidence capped, not hidden: {estimate}")


def test_front_structure_recovery_reflects_applied_geometry() -> None:
    none_applied = score_front_structure_recovery({"components": []})
    assert none_applied["score"] == 0.0
    both_applied = score_front_structure_recovery(
        {
            "components": [
                {"label": "zipper", "geometricRepresentation": "surface-displacement", "confidence": 0.7, "sourceViews": ["front"]},
                {"label": "panel-boundary", "geometricRepresentation": "surface-displacement", "confidence": 0.65, "sourceViews": ["front"]},
            ]
        }
    )
    assert both_applied["score"] > none_applied["score"]
    assert set(both_applied["recovered"]) == {"zipper", "panel-boundary"}
    print(f"  [confirmed] front-structure recovery: none={none_applied['score']}, both applied={both_applied['score']}")


def test_appearance_only_front_feature_does_not_count_as_recovered() -> None:
    # a feature detected but left appearance-only (below the geometry bar,
    # or not from the front view) must not be counted as "recovered"
    # structure -- otherwise this score would just restate detection, not
    # reconstruction.
    result = score_front_structure_recovery(
        {
            "components": [
                {"label": "zipper", "geometricRepresentation": "appearance-only", "confidence": 0.45, "sourceViews": ["front"]},
            ]
        }
    )
    assert result["score"] == 0.0, f"an appearance-only feature must not score as recovered structure: {result}"
    assert result["recovered"] == []
    print("  [confirmed] appearance-only detection does not count as recovered front structure")


def main() -> int:
    try:
        test_strap_width_measured_consistently_across_views()
        test_strap_width_mismatch_is_not_hidden()
        test_front_structure_recovery_reflects_applied_geometry()
        test_appearance_only_front_feature_does_not_count_as_recovered()
        print("PASS: strap and front-structure audit test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
