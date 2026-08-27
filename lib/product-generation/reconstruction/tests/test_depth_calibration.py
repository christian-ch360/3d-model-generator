#!/usr/bin/env python3
"""Phase 19 regression tests: (A) top-view depth estimation, (B) bottom-view
depth estimation, (C) top+bottom robust combination, (D) disagreement
detection, (E) voxel sanity check (both a passing and a failing case),
(F) fallback to legacy (explicit mode + no-evidence case), (G) missing top
view, (H) missing bottom view, (I) missing both (voxel tier, then legacy
when even that is unusable), (J) malformed/empty masks.

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_depth_calibration.py

FIXTURES: hand-built silhouette records. front/back/left/right use simple
solid rectangular masks (not the real product photos, untracked) so the
voxel-occupancy probe's resulting width:depth ratio is known by
construction, not something the test has to reverse-engineer from real
photographic data.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from _shared import pack_bits  # noqa: E402
from depth_calibration import (  # noqa: E402
    CALIBRATION_SANITY_THRESHOLD,
    calibrate_depth,
    estimate_depth_ratio_from_top_bottom,
    view_footprint,
    _voxel_footprint_ratio,
)

GRID = 32


def _record(width_norm: float, height_norm: float, x0: float = 0.0, y0: float = 0.0, solid: bool = True) -> dict:
    """A silhouette record with an explicit bboxNormalized ratio and a grid
    whose occupied region matches that same bbox (a solid rectangle) -- so
    both view_footprint (bboxNormalized-only) and the voxel probe
    (grid+bboxNormalized) see a consistent, coherent shape."""
    px0, py0 = int(x0 * GRID), int(y0 * GRID)
    pw, ph = max(1, int(width_norm * GRID)), max(1, int(height_norm * GRID))
    rows = [[False] * GRID for _ in range(GRID)]
    if solid:
        for y in range(py0, min(GRID, py0 + ph)):
            for x in range(px0, min(GRID, px0 + pw)):
                rows[y][x] = True
    bits = [v for row in rows for v in row]
    return {
        "slot": "x", "sourceWidth": GRID, "sourceHeight": GRID, "foregroundCoverage": 0.5,
        "bbox": {"x": px0, "y": py0, "width": pw, "height": ph},
        "bboxNormalized": {"x": round(x0, 4), "y": round(y0, 4), "width": round(width_norm, 4), "height": round(height_norm, 4)},
        "centroidNormalized": {"x": 0.5, "y": 0.5}, "aspectRatio": round(width_norm / max(height_norm, 1e-9), 4),
        "grid": {"width": GRID, "height": GRID, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
        "warnings": [],
    }


def _empty_record() -> dict:
    """A malformed/empty mask -- no foreground at all (Task J)."""
    return _record(0.0, 0.0, solid=False)


# Full-solid front/back/left/right -- AND-fusing four masks that are each
# entirely True everywhere yields a fully-occupied cube, so the voxel probe's
# width:depth ratio is exactly 1.0 by construction. This makes the SANITY
# CHECK tests (E) deterministic without needing to hand-derive real geometry.
def _solid_body_records() -> dict:
    solid = _record(1.0, 1.0)
    return {"front": solid, "back": solid, "left": solid, "right": solid}


# ---------------------------------------------------------------------------
# (A) top-view depth estimation
# ---------------------------------------------------------------------------

def test_top_view_footprint() -> None:
    top = _record(0.6, 0.4)
    fp = view_footprint(top)
    assert fp == {"width": 0.6, "depth": 0.4, "ratio": 1.5}, fp
    print(f"  [confirmed] top-view footprint: {fp}")


# ---------------------------------------------------------------------------
# (B) bottom-view depth estimation
# ---------------------------------------------------------------------------

def test_bottom_view_footprint() -> None:
    bottom = _record(0.5, 0.25)
    fp = view_footprint(bottom)
    assert fp == {"width": 0.5, "depth": 0.25, "ratio": 2.0}, fp
    print(f"  [confirmed] bottom-view footprint: {fp}")


# ---------------------------------------------------------------------------
# (C) top+bottom robust combination
# ---------------------------------------------------------------------------

def test_top_bottom_geometric_mean_combination() -> None:
    records = {"top": _record(0.6, 0.4), "bottom": _record(0.6, 0.4)}  # identical ratios (1.5, 1.5)
    result = estimate_depth_ratio_from_top_bottom(records)
    assert result["source"] == "top_bottom"
    assert result["disagreement"] == 0.0
    assert result["combinedRatio"] == 1.5
    assert result["confidence"] == 1.0  # zero disagreement -> full confidence
    print(f"  [confirmed] identical top/bottom ratios combine to {result['combinedRatio']} at confidence {result['confidence']}")


def test_top_bottom_combination_is_geometric_not_arithmetic_mean() -> None:
    # top=1.0, bottom=4.0 -- arithmetic mean would be 2.5; geometric mean is 2.0.
    records = {"top": _record(0.4, 0.4), "bottom": _record(0.8, 0.2)}
    result = estimate_depth_ratio_from_top_bottom(records)
    assert result["topFootprint"]["ratio"] == 1.0
    assert result["bottomFootprint"]["ratio"] == 4.0
    assert result["combinedRatio"] == 2.0, result["combinedRatio"]
    print(f"  [confirmed] geometric mean of (1.0, 4.0) = {result['combinedRatio']} (not the arithmetic mean 2.5)")


# ---------------------------------------------------------------------------
# (D) disagreement detection
# ---------------------------------------------------------------------------

def test_disagreement_lowers_confidence() -> None:
    agree = estimate_depth_ratio_from_top_bottom({"top": _record(0.6, 0.4), "bottom": _record(0.6, 0.4)})
    disagree = estimate_depth_ratio_from_top_bottom({"top": _record(0.6, 0.4), "bottom": _record(0.3, 0.4)})
    assert agree["disagreement"] == 0.0
    assert disagree["disagreement"] > 0.0
    assert disagree["confidence"] < agree["confidence"]
    print(f"  [confirmed] disagreement={disagree['disagreement']} -> confidence={disagree['confidence']} "
          f"(< agreement case's {agree['confidence']})")


# ---------------------------------------------------------------------------
# (E) voxel sanity check -- a passing case and a failing (fallback) case
# ---------------------------------------------------------------------------

def test_voxel_sanity_check_passes_when_consistent() -> None:
    records = _solid_body_records()
    records["top"] = _record(0.5, 0.5)  # ratio 1.0, matches the solid-body voxel ratio of 1.0 exactly
    records["bottom"] = _record(0.5, 0.5)
    depth_raw, diag = calibrate_depth(records, width_raw=1.0, depth_raw_legacy=1.0, mode="auto")
    assert diag["fallback"] is False, diag
    assert diag["depthCalibrationSource"] == "top_bottom", diag
    assert diag["voxelWidthDepthRatio"] == 1.0, diag
    print(f"  [confirmed] consistent top/bottom+voxel evidence (ratio=1.0 both) -> no fallback, source=top_bottom")


def test_voxel_sanity_check_triggers_fallback_when_inconsistent() -> None:
    records = _solid_body_records()  # voxel ratio = 1.0
    records["top"] = _record(0.8, 0.2)  # ratio 4.0 -- wildly inconsistent with voxel evidence
    records["bottom"] = _record(0.8, 0.2)
    disagreement = abs(4.0 - 1.0) / max(4.0, 1.0)
    assert disagreement > CALIBRATION_SANITY_THRESHOLD, "fixture must actually exceed the sanity threshold"
    depth_raw, diag = calibrate_depth(records, width_raw=1.0, depth_raw_legacy=0.7, mode="auto")
    assert diag["fallback"] is True, diag
    assert diag["depthCalibrationSource"] == "legacy", diag
    assert depth_raw == 0.7, depth_raw  # exactly the legacy value, not recomputed
    assert diag["fallbackReason"] and "disagree" in diag["fallbackReason"]
    print(f"  [confirmed] top/bottom ratio 4.0 vs voxel ratio 1.0 (disagreement {disagreement:.0%}) -> "
          f"fallback=True, reason recorded: {diag['fallbackReason'][:60]}...")


# ---------------------------------------------------------------------------
# (F) fallback to legacy -- explicit mode
# ---------------------------------------------------------------------------

def test_explicit_legacy_mode_ignores_all_evidence() -> None:
    records = _solid_body_records()
    records["top"] = _record(0.9, 0.1)  # ratio 9.0 -- would strongly disagree if considered
    depth_raw, diag = calibrate_depth(records, width_raw=1.0, depth_raw_legacy=0.6321, mode="legacy")
    assert depth_raw == 0.6321
    assert diag["depthCalibrationSource"] == "legacy"
    assert diag["depthCalibrationConfidence"] == 1.0
    assert diag["fallback"] is False  # "legacy" mode isn't a fallback FROM something -- it's the requested mode
    print(f"  [confirmed] mode='legacy' reproduces depth_raw_legacy ({depth_raw}) exactly regardless of evidence")


# ---------------------------------------------------------------------------
# (G) missing top view
# ---------------------------------------------------------------------------

def test_missing_top_view_uses_bottom_only() -> None:
    result = estimate_depth_ratio_from_top_bottom({"bottom": _record(0.5, 0.25)})
    assert result["source"] == "bottom"
    assert result["topFootprint"] is None
    assert result["combinedRatio"] == 2.0
    print(f"  [confirmed] top view absent -> source=bottom, ratio={result['combinedRatio']}")


# ---------------------------------------------------------------------------
# (H) missing bottom view
# ---------------------------------------------------------------------------

def test_missing_bottom_view_uses_top_only() -> None:
    result = estimate_depth_ratio_from_top_bottom({"top": _record(0.6, 0.4)})
    assert result["source"] == "top"
    assert result["bottomFootprint"] is None
    assert result["combinedRatio"] == 1.5
    print(f"  [confirmed] bottom view absent -> source=top, ratio={result['combinedRatio']}")


# ---------------------------------------------------------------------------
# (I) missing both top and bottom -- falls to the voxel tier, then to legacy
#     if even that is unusable
# ---------------------------------------------------------------------------

def test_missing_both_top_and_bottom_uses_voxel_tier() -> None:
    records = _solid_body_records()  # no top/bottom keys at all
    depth_raw, diag = calibrate_depth(records, width_raw=1.0, depth_raw_legacy=0.5, mode="auto")
    assert diag["depthCalibrationSource"] == "voxel", diag
    assert diag["topViewWidthDepthRatio"] is None
    assert diag["bottomViewWidthDepthRatio"] is None
    assert diag["voxelWidthDepthRatio"] == 1.0
    print(f"  [confirmed] no top/bottom at all -> falls to voxel tier (ratio={diag['voxelWidthDepthRatio']})")


def test_missing_everything_falls_back_to_legacy() -> None:
    # front/left absent entirely -- the voxel probe itself cannot run.
    records: dict = {}
    depth_raw, diag = calibrate_depth(records, width_raw=1.0, depth_raw_legacy=0.5, mode="auto")
    assert depth_raw == 0.5
    assert diag["depthCalibrationSource"] == "legacy"
    assert diag["fallbackReason"] is not None
    print(f"  [confirmed] no evidence of any kind -> legacy, reason: {diag['fallbackReason'][:60]}...")


# ---------------------------------------------------------------------------
# (J) malformed/empty masks
# ---------------------------------------------------------------------------

def test_empty_front_mask_does_not_crash() -> None:
    records = {"front": _empty_record(), "back": _empty_record(), "left": _empty_record(), "right": _empty_record()}
    depth_raw, diag = calibrate_depth(records, width_raw=1.0, depth_raw_legacy=0.5, mode="auto")
    assert depth_raw == 0.5  # no occupied voxels at all -> voxel probe returns None -> legacy
    assert diag["depthCalibrationSource"] == "legacy"
    print(f"  [confirmed] all-empty masks -> no crash, falls back to legacy (depth_raw={depth_raw})")


def test_empty_top_bottom_masks_do_not_crash() -> None:
    records = _solid_body_records()
    records["top"] = _empty_record()
    records["bottom"] = _empty_record()
    # bboxNormalized width=height=0.0 -> ratio computation uses the 1e-9 floor, never divides by zero.
    depth_raw, diag = calibrate_depth(records, width_raw=1.0, depth_raw_legacy=0.5, mode="auto")
    assert depth_raw > 0
    print(f"  [confirmed] degenerate (zero-area) top/bottom masks -> no crash, depth_raw={depth_raw}, "
          f"source={diag['depthCalibrationSource']}")


def _voxel_probe_handles_missing_left() -> None:
    # front present, left absent -> _voxel_footprint_ratio must return None, not raise.
    ratio = _voxel_footprint_ratio({"front": _record(1.0, 1.0)})
    assert ratio is None
    print("  [confirmed] voxel probe with left/right absent returns None (no crash)")


def main() -> int:
    tests = [
        test_top_view_footprint,
        test_bottom_view_footprint,
        test_top_bottom_geometric_mean_combination,
        test_top_bottom_combination_is_geometric_not_arithmetic_mean,
        test_disagreement_lowers_confidence,
        test_voxel_sanity_check_passes_when_consistent,
        test_voxel_sanity_check_triggers_fallback_when_inconsistent,
        test_explicit_legacy_mode_ignores_all_evidence,
        test_missing_top_view_uses_bottom_only,
        test_missing_bottom_view_uses_top_only,
        test_missing_both_top_and_bottom_uses_voxel_tier,
        test_missing_everything_falls_back_to_legacy,
        test_empty_front_mask_does_not_crash,
        test_empty_top_bottom_masks_do_not_crash,
        _voxel_probe_handles_missing_left,
    ]
    try:
        for t in tests:
            t()
        print("PASS: depth calibration test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
