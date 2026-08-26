#!/usr/bin/env python3
"""Phase 11 regression tests: (3) handle geometric reconstruction, (4)
handle attachment to the main body.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_handle_reconstruction_and_attachment.py

FIXTURE: a synthetic occupancy (body + 2 disconnected strap islands, same
shape of defect as the real backpack test) built directly, not through the
photo pipeline, so this isolates build_handle_geometry() and its
integration into carve_hull.carve()'s full occupancy pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
VENDOR_STAGE3 = RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "stage3_build"
sys.path.insert(0, str(VENDOR_STAGE3))
sys.path.insert(0, str(RECON_ROOT))

from visual_hull import _boundary_surface  # noqa: E402
from carve_hull import resolve_diagonal_ambiguities  # noqa: E402
from reconstruct_components import (  # noqa: E402
    bridge_islands,
    build_handle_geometry,
    classify_components,
    find_connected_components,
)
from repair_mesh import repair  # noqa: E402
from validate_mesh import validate  # noqa: E402

RESOLUTION = 40


def cube_voxels(lo, hi):
    return {(x, y, z) for x in range(lo[0], hi[0]) for y in range(lo[1], hi[1]) for z in range(lo[2], hi[2])}


def build_fixture():
    body = cube_voxels((4, 2, 4), (36, 18, 36))
    left_strap = cube_voxels((10, 19, 10), (14, 22, 14))
    right_strap = cube_voxels((26, 19, 10), (30, 22, 14))
    return body | left_strap | right_strap


def labeled_straps():
    occupied = build_fixture()
    bridged, reports = bridge_islands(occupied, RESOLUTION, max_gap_voxels=6.0)
    labeled = classify_components(reports, [0.0, 0.0, 0.0], [float(RESOLUTION)] * 3, [1.0, 1.0, 1.0])
    left = next(c for c in labeled if c["label"] == "leftStrap")
    right = next(c for c in labeled if c["label"] == "rightStrap")
    return bridged, left, right


def test_handle_geometry_matches_estimate() -> None:
    bridged, left, right = labeled_straps()
    estimate = {
        "widthFraction": 0.3,
        "heightAboveBodyFraction": 0.2,
        "centreFraction": 0.5,
        "confidence": 0.85,
        "sourceViews": ["front", "top"],
        "geometricRepresentation": "independent-component",
    }
    voxels, report = build_handle_geometry(estimate, left, right, RESOLUTION)
    assert voxels, "expected non-empty handle geometry"
    assert report is not None
    assert report["geometricRepresentation"] == "voxel-bridge"
    assert report["confidence"] == estimate["confidence"]
    assert report["sourceViews"] == estimate["sourceViews"]
    assert len(report["attachmentPoints"]) == 2
    # width should roughly match the actual span between the two straps'
    # own top points -- not an arbitrary number
    expected_width = ((right["bboxMin"][0] + right["bboxMax"][0]) / 2 - (left["bboxMin"][0] + left["bboxMax"][0]) / 2)
    assert abs(report["estimatedDimensions"]["width"] - expected_width) < 2.0, (
        f"handle width should match the straps' own measured separation: {report}"
    )
    # height should scale with heightAboveBodyFraction * resolution
    expected_height = estimate["heightAboveBodyFraction"] * RESOLUTION
    assert abs(report["estimatedDimensions"]["height"] - expected_height) < 1.0, (
        f"handle height should match the estimate's own heightAboveBodyFraction: {report}"
    )
    print(f"  [confirmed] handle geometry matches its input estimate: {report['estimatedDimensions']}")


def test_low_confidence_estimate_produces_no_geometry() -> None:
    _bridged, left, right = labeled_straps()
    estimate = {
        "widthFraction": 0.3, "heightAboveBodyFraction": 0.2, "centreFraction": 0.5,
        "confidence": 0.5, "sourceViews": ["front"],
        "geometricRepresentation": "surface-displacement",  # below the independent-component bar
    }
    voxels, report = build_handle_geometry(estimate, left, right, RESOLUTION)
    assert voxels == set() and report is None, "a below-bar estimate must not produce handle geometry"
    print("  [confirmed] below-bar confidence produces no handle geometry")


def test_missing_strap_produces_no_geometry() -> None:
    _bridged, left, _right = labeled_straps()
    estimate = {
        "widthFraction": 0.3, "heightAboveBodyFraction": 0.2, "centreFraction": 0.5,
        "confidence": 0.9, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }
    voxels, report = build_handle_geometry(estimate, left, None, RESOLUTION)
    assert voxels == set() and report is None, "no strap to attach to on one side must not fabricate geometry"
    print("  [confirmed] missing strap pair -> no handle geometry generated")


def test_handle_connects_to_main_body_and_stays_valid() -> None:
    bridged, left, right = labeled_straps()
    estimate = {
        "widthFraction": 0.3, "heightAboveBodyFraction": 0.2, "centreFraction": 0.5,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }
    handle_voxels, report = build_handle_geometry(estimate, left, right, RESOLUTION)
    assert handle_voxels

    # same "add voxels, then re-check diagonal ambiguities" pattern
    # carve_hull.carve() actually applies after inserting the handle -- a
    # fresh voxel addition can create a new diagonal-only touch, exactly
    # the defect class this whole repair chain exists to prevent.
    combined, _added = resolve_diagonal_ambiguities(bridged | handle_voxels, RESOLUTION)
    components = find_connected_components(combined)
    assert len(components) == 1, f"expected the handle to connect body+straps into ONE piece, got {len(components)}"

    low = [-1.0, -1.0, -1.0]
    step = [1.0 / RESOLUTION] * 3
    vertices, indices = _boundary_surface(combined, low, step, RESOLUTION)
    repaired = repair({"vertices": vertices, "indices": indices})
    result = validate({"vertices": repaired["vertices"], "indices": repaired["indices"]}, resolution=RESOLUTION)
    assert result["watertight"], f"expected watertight mesh after handle insertion: {result}"
    assert result["boundaryEdges"] == 0 and result["nonManifoldEdges"] == 0
    assert not result["selfIntersecting"] and result["intersectingPairCount"] == 0
    print(
        f"  [confirmed] handle connects body+straps into 1 piece; "
        f"{result['triangleCount']} triangles, watertight=True, selfIntersecting=False"
    )


def main() -> int:
    try:
        test_handle_geometry_matches_estimate()
        test_low_confidence_estimate_produces_no_geometry()
        test_missing_strap_produces_no_geometry()
        test_handle_connects_to_main_body_and_stays_valid()
        print("PASS: handle reconstruction and attachment test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
