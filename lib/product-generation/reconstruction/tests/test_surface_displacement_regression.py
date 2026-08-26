#!/usr/bin/env python3
"""Regression test for Phase 10's surface-displacement geometry
(reconstruct_components.apply_surface_displacement), independent of the
rest of the pipeline.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_surface_displacement_regression.py

FIXTURE: a voxel-carved cube (not a hand-built primitive -- goes through
the real compute_occupancy/_boundary_surface path so this exercises actual
carved topology, not an idealized mesh) with a synthetic "front" feature
placed across its middle.

Asserts:
  1. Displacement is bounded: no vertex moves further than
     MAX_DISPLACEMENT_VOXEL_FRACTION * voxel_size, regardless of the
     feature's own confidence or how many vertices fall in its band.
  2. The displaced mesh, after the SAME repair/validate chain every other
     stage uses, stays watertight with 0 boundary/non-manifold edges and 0
     real triangle-triangle self-intersections (the ground truth from
     commit 968eba1) -- displacement must not reintroduce either bug class.
  3. A feature below GEOMETRY_CONFIDENCE_THRESHOLD (geometryEligible=False)
     produces ZERO displacement -- "if a deterministic technique cannot
     reliably infer a feature, mark it uncertain and leave it unchanged"
     must actually hold, not just be a comment.
  4. No accepted features at all leaves the mesh identical (same vertex
     positions) -- Phase 10 must be a strict no-op on a request Phase 9's
     pipeline would have handled the same way.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
VENDOR_STAGE3 = RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "stage3_build"
sys.path.insert(0, str(VENDOR_STAGE3))
sys.path.insert(0, str(RECON_ROOT))

from visual_hull import _boundary_surface  # noqa: E402
from carve_hull import compute_occupancy  # noqa: E402
from reconstruct_components import apply_surface_displacement, MAX_DISPLACEMENT_VOXEL_FRACTION  # noqa: E402
from repair_mesh import repair  # noqa: E402
from validate_mesh import validate  # noqa: E402

RESOLUTION = 24


def build_cube_mesh() -> tuple[list[list[float]], list[int], list[float], list[float], float]:
    descriptor = {
        "bounds": {"min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]},
        "resolution": RESOLUTION,
        "views": [
            {"axis": "front", "mask": ["1" * RESOLUTION] * RESOLUTION},
            {"axis": "side", "mask": ["1" * RESOLUTION] * RESOLUTION},
            {"axis": "top", "mask": ["1" * RESOLUTION] * RESOLUTION},
        ],
    }
    occupied, low, step, resolution = compute_occupancy(descriptor)
    high = [low[k] + step[k] * resolution for k in range(3)]
    vertices, indices = _boundary_surface(occupied, low, step, resolution)
    diagonal = sum((high[k] - low[k]) ** 2 for k in range(3)) ** 0.5
    voxel_size = diagonal / (resolution * 3**0.5)
    return vertices, indices, low, high, voxel_size


def make_feature(confidence: float, geometry_eligible: bool) -> dict:
    # a horizontal band straight across the middle of the "front" (z=high
    # half, per reconstruct_components.py's documented convention) face
    return {
        "axis": "front",
        "type": "horizontal-curve",
        "classification": "panel-boundary",
        "confidence": confidence,
        "geometryEligible": geometry_eligible,
        "sourceViews": ["front"],
        "zSign": 1,
        "croppedPoints": [(0.05, 0.5), (0.5, 0.5), (0.95, 0.5)],
    }


def test_displacement_is_bounded_and_mesh_stays_valid() -> None:
    vertices, indices, low, high, voxel_size = build_cube_mesh()
    feature = make_feature(confidence=0.9, geometry_eligible=True)
    displaced, reports = apply_surface_displacement(vertices, indices, [feature], low, high, voxel_size)

    assert reports and reports[0]["verticesDisplaced"] > 0, f"expected some vertices to be displaced: {reports}"
    max_bound = MAX_DISPLACEMENT_VOXEL_FRACTION * voxel_size
    max_actual_shift = max(
        ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5 for a, b in zip(displaced, vertices)
    )
    assert max_actual_shift <= max_bound + 1e-9, (
        f"a vertex moved {max_actual_shift} which exceeds the configured bound {max_bound}"
    )
    print(f"  [confirmed] {reports[0]['verticesDisplaced']} vertices displaced, max shift "
          f"{max_actual_shift:.6f} <= bound {max_bound:.6f}")

    repaired = repair({"vertices": displaced, "indices": indices})
    result = validate({"vertices": repaired["vertices"], "indices": repaired["indices"]}, resolution=RESOLUTION)
    assert result["watertight"], f"expected watertight mesh after displacement: {result}"
    assert result["boundaryEdges"] == 0 and result["nonManifoldEdges"] == 0, f"expected clean topology: {result}"
    assert not result["selfIntersecting"] and result["intersectingPairCount"] == 0, (
        f"expected 0 real self-intersections after displacement: {result}"
    )
    print(f"  [confirmed] displaced+repaired mesh stays watertight, 0 boundary/non-manifold, 0 self-intersections "
          f"({result['triangleCount']} triangles)")


def test_low_confidence_feature_produces_no_displacement() -> None:
    vertices, indices, low, high, voxel_size = build_cube_mesh()
    feature = make_feature(confidence=0.4, geometry_eligible=False)
    displaced, reports = apply_surface_displacement(vertices, indices, [feature], low, high, voxel_size)
    assert reports == [], f"a feature below the geometry threshold must produce no displacement report: {reports}"
    assert displaced == vertices, "a feature below the geometry threshold must not move any vertex"
    print("  [confirmed] a below-threshold feature is left as appearance-only -- zero vertices moved")


def test_no_features_is_a_strict_noop() -> None:
    vertices, indices, low, high, voxel_size = build_cube_mesh()
    displaced, reports = apply_surface_displacement(vertices, indices, [], low, high, voxel_size)
    assert reports == []
    assert displaced == vertices
    print("  [confirmed] no accepted features -> identical vertex positions (strict no-op)")


def main() -> int:
    try:
        test_displacement_is_bounded_and_mesh_stays_valid()
        test_low_confidence_feature_produces_no_displacement()
        test_no_features_is_a_strict_noop()
        print("PASS: surface displacement regression test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
