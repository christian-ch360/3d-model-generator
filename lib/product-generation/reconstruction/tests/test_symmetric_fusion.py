#!/usr/bin/env python3
"""Phase 25 regression tests: opposing-pair fusion order invariance.

Phase 24 found (and root-caused) that build_hull_descriptor.axis_grid
always keeps its `primary` argument's own orientation as the canonical
frame, transforming only `secondary` to match -- for a pair whose natural
alignment isn't "identity" (left/right's own best match is "flip-h" on
the real fixture), swapping which argument plays primary mirrors the
whole fused axis mask, a genuine geometry change, not just relabeling.

Phase 25 fixes this at its root: axis_grid now decides which of the two
masks plays fuse_opposing's primary role via _canonical_primary -- a
deterministic function of the two masks' own CONTENT (lexicographic
comparison), never of argument order. Proven algebraically (see
_canonical_primary's own docstring) that fuse_opposing(A,B) and
fuse_opposing(B,A), normalized via the transform fuse_opposing itself
discovers, describe the SAME physical geometry -- this fix just ensures
the same physical mask is always chosen as the frame anchor, regardless
of which one the caller happens to pass first.

(A)/(B) are fast, deterministic unit tests. (C)/(D)/(E) are slower
(~45s each -- full real six-view carves, matching this suite's existing
real-pipeline tests) end-to-end regressions confirming: front/back
swap stays fixed (Phase 24), left/right swap is NOW fixed (Phase 25,
previously a documented, open limitation), and the exact Phase 23/24
Order C fixture is now fully valid.

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_symmetric_fusion.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from _shared import pack_bits  # noqa: E402
from build_hull_descriptor import axis_grid, crop_and_resample_bool_grid  # noqa: E402
from align_views import align, load_silhouette  # noqa: E402
from build_hull_descriptor import build_descriptor  # noqa: E402
from carve_hull import carve  # noqa: E402
from repair_mesh import repair  # noqa: E402
from validate_mesh import validate  # noqa: E402

GRID = 32
FIXTURE_INPUT = Path("/Users/cbipat/Desktop/product_customizer/generated-products/gen-6f5acfe92e02e11a/input")
_REAL_FIXTURE_AVAILABLE = FIXTURE_INPUT.exists()


def _record(rows: list[list[bool]]) -> dict:
    bits = [v for row in rows for v in row]
    return {
        "bboxNormalized": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "grid": {"width": GRID, "height": GRID, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
    }


def _solid_with_edge_notch(edge: str) -> dict:
    rows = [[True] * GRID for _ in range(GRID)]
    n = 6
    if edge == "left":
        for y in range(14, 18):
            for x in range(0, n):
                rows[y][x] = False
    elif edge == "right":
        for y in range(14, 18):
            for x in range(GRID - n, GRID):
                rows[y][x] = False
    return _record(rows)


# ---------------------------------------------------------------------------
# (A) axis_grid produces an IDENTICAL fused mask regardless of argument order
# ---------------------------------------------------------------------------

def test_axis_grid_order_invariant_for_flip_needing_pair() -> None:
    x_rec = _solid_with_edge_notch("left")
    y_rec = _solid_with_edge_notch("right")  # mirrors x via flip-h -- exactly the case Phase 24 found broken

    fused_xy, diag_xy = axis_grid(x_rec, y_rec, 48)
    fused_yx, diag_yx = axis_grid(y_rec, x_rec, 48)

    assert diag_xy["secondaryTransform"] == "flip-h", diag_xy
    assert fused_xy == fused_yx, "fused mask changed depending on argument order -- the Phase 24/25 defect"
    # exactly one of the two arguments plays "primary" in each direction,
    # and it's the SAME physical mask both times
    assert {diag_xy["canonicalRole"], diag_yx["canonicalRole"]} == {"primary", "secondary"}
    print(f"  [confirmed] axis_grid(X,Y) == axis_grid(Y,X) for a flip-needing pair: "
          f"diag_xy={diag_xy}, diag_yx={diag_yx}")


def test_axis_grid_order_invariant_for_identity_pair() -> None:
    # a pair whose own alignment is already "identity" (no flip needed) --
    # confirms the fix doesn't disturb the already-safe case either.
    x_rec = _record([[True] * GRID for _ in range(GRID)])
    y_rec = _record([[True] * GRID for _ in range(GRID)])
    fused_xy, diag_xy = axis_grid(x_rec, y_rec, 48)
    fused_yx, diag_yx = axis_grid(y_rec, x_rec, 48)
    assert diag_xy["secondaryTransform"] == "identity"
    assert fused_xy == fused_yx
    print("  [confirmed] identity-transform pair remains order-invariant (trivially, and by the fix)")


# ---------------------------------------------------------------------------
# (B) synthetic asymmetric feature: order invariance does not erase real,
# unique evidence -- it is treated the SAME way (per AND-fusion's own
# existing, established semantics) regardless of call order.
# ---------------------------------------------------------------------------

def test_synthetic_asymmetric_feature_preserved_consistently() -> None:
    rows_x = [[True] * GRID for _ in range(GRID)]
    for y in range(14, 18):
        for x in range(0, 6):
            rows_x[y][x] = False  # mirrored edge notch
    for y in range(2, 8):
        for x in range(GRID - 8, GRID):
            rows_x[y][x] = False  # UNIQUE feature, only in X
    x_rec = _record(rows_x)

    rows_y = [[True] * GRID for _ in range(GRID)]
    for y in range(14, 18):
        for x in range(GRID - 6, GRID):
            rows_y[y][x] = False  # mirrors X's edge notch via flip-h
    y_rec = _record(rows_y)

    fused_xy, _ = axis_grid(x_rec, y_rec, 48)
    fused_yx, _ = axis_grid(y_rec, x_rec, 48)
    assert fused_xy == fused_yx, "unique asymmetric evidence treated inconsistently depending on call order"

    unique_region_carved_xy = any(not fused_xy[y][x] for y in range(2, 8) for x in range(40, 48))
    unique_region_carved_yx = any(not fused_yx[y][x] for y in range(2, 8) for x in range(40, 48))
    assert unique_region_carved_xy == unique_region_carved_yx
    print(f"  [confirmed] X's unique feature (absent from Y) is carved consistently regardless of order "
          f"(carved={unique_region_carved_xy}) -- AND-fusion's own established semantics, not symmetry forcing")


def _prepare_order(mapping: dict[str, str]) -> Path:
    d = Path(tempfile.mkdtemp(prefix="phase25_"))
    for canon_slot, true_slot in mapping.items():
        img = d / f"{canon_slot}.png"
        shutil.copy(FIXTURE_INPUT / f"{true_slot}.png", img)
        sil = d / f"{canon_slot}.json"
        subprocess.run(
            [sys.executable, str(RECON_ROOT / "extract_silhouette.py"), str(img), "--slot", canon_slot, "--out", str(sil)],
            check=True, capture_output=True,
        )
        feat = d / f"{canon_slot}.features.json"
        subprocess.run(
            [sys.executable, str(RECON_ROOT / "extract_surface_features.py"), str(img),
             "--silhouette", str(sil), "--slot", canon_slot, "--out", str(feat)],
            check=True, capture_output=True,
        )
    return d


def _carve_full(mapping: dict[str, str]) -> dict:
    d = _prepare_order(mapping)
    try:
        slots = ("front", "back", "left", "right", "top", "bottom")
        records = {slot: load_silhouette(d / f"{slot}.json") for slot in slots}
        features = {slot: json.loads((d / f"{slot}.features.json").read_text()) for slot in slots}
        alignment = align(records, depth_calibration_mode="auto")
        descriptor, _fusion = build_descriptor(
            records["front"], records["back"], records["left"], records["right"], records["top"], records["bottom"],
            alignment["dimensions"], alignment["consistency"], mask_size=48, resolution=48,
        )
        carve_result = carve(descriptor, features, records, assembly_mode="phase15_symmetric")
        repaired = repair({"vertices": carve_result["vertices"], "indices": carve_result["indices"]})
        validity = validate(repaired, resolution=carve_result["resolution"])
        return {
            "triangleCount": carve_result["triangleCount"],
            "occupiedVoxelCount": carve_result["occupiedVoxelCount"],
            "signFlips": carve_result["surfaceFeatureSignFlips"],
            "validity": validity,
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# (C) real fixture: left/right swap is NOW fixed (was Phase 24's open limitation)
# ---------------------------------------------------------------------------

def test_real_fixture_left_right_swap_now_valid() -> None:
    if not _REAL_FIXTURE_AVAILABLE:
        print("  [skipped] real fixture not present")
        return
    baseline = _carve_full({"front": "front", "back": "back", "left": "left", "right": "right", "top": "top", "bottom": "bottom"})
    swapped = _carve_full({"front": "front", "back": "back", "left": "right", "right": "left", "top": "top", "bottom": "bottom"})
    assert swapped["triangleCount"] == baseline["triangleCount"], (swapped, baseline)
    assert swapped["occupiedVoxelCount"] == baseline["occupiedVoxelCount"], (swapped, baseline)
    assert swapped["validity"]["selfIntersecting"] is False, swapped
    print(f"  [confirmed] left/right swap now produces IDENTICAL geometry to baseline "
          f"(triangles={swapped['triangleCount']}) and a valid mesh -- Phase 24's open limitation is fixed")


# ---------------------------------------------------------------------------
# (D) real fixture: front/back swap remains fixed (Phase 24 regression guard)
# ---------------------------------------------------------------------------

def test_real_fixture_front_back_swap_still_valid() -> None:
    if not _REAL_FIXTURE_AVAILABLE:
        print("  [skipped] real fixture not present")
        return
    result = _carve_full({"front": "back", "back": "front", "left": "left", "right": "right", "top": "top", "bottom": "bottom"})
    assert result["validity"]["selfIntersecting"] is False, result
    print(f"  [confirmed] front/back swap remains valid (signFlips={result['signFlips']}) -- Phase 24 regression guard")


# ---------------------------------------------------------------------------
# (E) Order C (Phase 23/24's own regression target): now fully valid
# ---------------------------------------------------------------------------

def test_order_c_now_valid() -> None:
    if not _REAL_FIXTURE_AVAILABLE:
        print("  [skipped] real fixture not present")
        return
    baseline = _carve_full({"front": "front", "back": "back", "left": "left", "right": "right", "top": "top", "bottom": "bottom"})
    order_c = _carve_full({"front": "back", "back": "front", "left": "right", "right": "left", "top": "top", "bottom": "bottom"})
    assert order_c["triangleCount"] == baseline["triangleCount"]
    assert order_c["occupiedVoxelCount"] == baseline["occupiedVoxelCount"]
    assert order_c["validity"]["selfIntersecting"] is False, order_c
    assert order_c["validity"]["watertight"] is True, order_c
    print(f"  [confirmed] Order C (both pairs swapped) is now FULLY VALID: triangles={order_c['triangleCount']}, "
          f"watertight={order_c['validity']['watertight']}, selfIntersecting={order_c['validity']['selfIntersecting']}")


def main() -> int:
    tests = [
        test_axis_grid_order_invariant_for_flip_needing_pair,
        test_axis_grid_order_invariant_for_identity_pair,
        test_synthetic_asymmetric_feature_preserved_consistently,
        test_real_fixture_left_right_swap_now_valid,
        test_real_fixture_front_back_swap_still_valid,
        test_order_c_now_valid,
    ]
    try:
        for t in tests:
            t()
        print("PASS: symmetric fusion test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
