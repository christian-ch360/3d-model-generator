#!/usr/bin/env python3
"""Phase 11 regression tests: (1) handle detection, (2) handle multi-view
correspondence.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_handle_detection_and_correspondence.py

FIXTURE: synthetic silhouette records built directly (bit-packed grids, no
photo pipeline) so this isolates detect_structural_protrusions.py and
correspond_features.py from everything else. Two strap blocks with a
narrower, symmetric gap between them (the handle) at the top of the
object -- the same real shape confirmed on the actual six-view backpack
test, but built from a known ground truth here rather than a real photo,
per the instruction to use synthetic fixtures where appropriate.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from _shared import pack_bits  # noqa: E402
from detect_structural_protrusions import detect_protrusions  # noqa: E402
from correspond_features import (  # noqa: E402
    correspond_handle,
    SINGLE_VIEW_CONFIDENCE_CAP,
    MULTI_VIEW_CONFIDENCE_CAP,
    INDEPENDENT_COMPONENT_MIN_CONFIDENCE,
)

GRID = 128


def make_arch_silhouette(handle_gap_cols: tuple[int, int], merge_row: int) -> dict:
    """Body: rows 0-99 out of 128, cols 20-107. Two strap blocks at the top
    (cols 25-50 and 77-102), with a gap between `handle_gap_cols` that
    narrows to nothing by `merge_row` -- a real arch profile, not just a
    flat notch."""
    body_x0, body_x1 = 20, 108
    body_y0, body_y1 = 5, 100
    strap_left = (25, 51)
    strap_right = (77, 103)
    gap_x0, gap_x1 = handle_gap_cols

    bits = [False] * (GRID * GRID)

    def set_row(y: int, x0: int, x1: int) -> None:
        for x in range(max(0, x0), min(GRID, x1)):
            bits[y * GRID + x] = True

    for y in range(body_y0, body_y1):
        if y < merge_row:
            set_row(y, strap_left[0], strap_left[1])
            set_row(y, strap_right[0], strap_right[1])
            # the handle arch: widens linearly from a point at the very top
            # to the full gap width by merge_row
            t = y / merge_row if merge_row else 1.0
            centre = (gap_x0 + gap_x1) / 2
            half_width = max(1, int((gap_x1 - gap_x0) / 2 * t))
            set_row(y, int(centre - half_width), int(centre + half_width))
        else:
            set_row(y, body_x0, body_x1)

    return {
        "slot": "front",
        "sourceWidth": GRID,
        "sourceHeight": GRID,
        "foregroundCoverage": 0.5,
        "bbox": {"x": body_x0, "y": body_y0, "width": body_x1 - body_x0, "height": body_y1 - body_y0},
        "bboxNormalized": {
            "x": body_x0 / GRID, "y": body_y0 / GRID,
            "width": (body_x1 - body_x0) / GRID, "height": (body_y1 - body_y0) / GRID,
        },
        "centroidNormalized": {"x": 0.5, "y": 0.5},
        "aspectRatio": 1.0,
        "grid": {"width": GRID, "height": GRID, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
        "warnings": [],
    }


def test_handle_and_straps_detected() -> None:
    record = make_arch_silhouette(handle_gap_cols=(51, 77), merge_row=40)
    result = detect_protrusions(record)
    assert len(result["straps"]) == 2, f"expected 2 strap detections: {result}"
    assert result["handle"] is not None, f"expected a handle detection: {result}"
    # the gap is 26 cols wide out of an 88-col-wide bbox -> ~30%
    assert 0.15 < result["handle"]["widthFraction"] < 0.5, f"handle width out of expected range: {result['handle']}"
    assert result["handle"]["heightAboveBodyFraction"] > 0.05, f"expected a real height-above-body: {result['handle']}"
    print(f"  [confirmed] detected 2 straps + 1 handle: {result['handle']}")


def test_no_handle_when_straps_touch_directly() -> None:
    # straps immediately adjacent (no gap at all) -- there is no handle to
    # detect, and the detector must not hallucinate one.
    record = make_arch_silhouette(handle_gap_cols=(51, 51), merge_row=1)
    result = detect_protrusions(record)
    assert result["handle"] is None, f"expected no handle when there's no real gap: {result}"
    print("  [confirmed] no gap between straps -> no handle hallucinated")


def test_single_view_confidence_is_capped() -> None:
    handle_by_view = {"front": {"widthFraction": 0.25, "heightAboveBodyFraction": 0.15, "centreFraction": 0.5}}
    estimate = correspond_handle(handle_by_view)
    assert estimate is not None
    assert estimate["confidence"] == SINGLE_VIEW_CONFIDENCE_CAP, f"expected the single-view cap: {estimate}"
    assert len(estimate["sourceViews"]) == 1
    print(f"  [confirmed] single-view handle capped at {SINGLE_VIEW_CONFIDENCE_CAP}: {estimate}")


def test_agreeing_views_raise_confidence() -> None:
    handle_by_view = {
        "front": {"widthFraction": 0.25, "heightAboveBodyFraction": 0.16, "centreFraction": 0.50},
        "top": {"widthFraction": 0.26, "heightAboveBodyFraction": 0.18, "centreFraction": 0.52},
    }
    estimate = correspond_handle(handle_by_view)
    assert estimate is not None
    assert estimate["confidence"] == MULTI_VIEW_CONFIDENCE_CAP, f"expected the multi-view cap: {estimate}"
    assert estimate["confidence"] >= INDEPENDENT_COMPONENT_MIN_CONFIDENCE
    assert estimate["geometricRepresentation"] == "independent-component"
    print(f"  [confirmed] two agreeing views raise confidence to {MULTI_VIEW_CONFIDENCE_CAP}: {estimate}")


def test_disagreeing_views_do_not_raise_confidence() -> None:
    handle_by_view = {
        "front": {"widthFraction": 0.25, "heightAboveBodyFraction": 0.16, "centreFraction": 0.50},
        # a wildly different measurement -- real evidence of the SAME
        # feature should not look like this; the correspondence stage must
        # not paper over the disagreement with a confidence boost.
        "top": {"widthFraction": 0.60, "heightAboveBodyFraction": 0.02, "centreFraction": 0.10},
    }
    estimate = correspond_handle(handle_by_view)
    assert estimate is not None
    assert estimate["confidence"] == SINGLE_VIEW_CONFIDENCE_CAP, f"expected disagreement to keep the lower cap: {estimate}"
    print(f"  [confirmed] disagreeing views do not raise confidence: {estimate}")


def test_no_evidence_anywhere_is_none() -> None:
    estimate = correspond_handle({"front": None, "back": None})
    assert estimate is None, "no evidence in any view must not produce a fabricated estimate"
    print("  [confirmed] no evidence anywhere -> no handle estimate (no hallucination)")


def main() -> int:
    try:
        test_handle_and_straps_detected()
        test_no_handle_when_straps_touch_directly()
        test_single_view_confidence_is_capped()
        test_agreeing_views_raise_confidence()
        test_disagreeing_views_do_not_raise_confidence()
        test_no_evidence_anywhere_is_none()
        print("PASS: handle detection and correspondence test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
