#!/usr/bin/env python3
"""Regression test for Phase 9's structural-component bridging
(reconstruct_components.py + carve_hull.py's integration of it).

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_component_bridging_regression.py

FIXTURE: a synthetic occupancy set built directly (not through the photo
pipeline) so this test isolates the bridging logic itself: a solid cube
body, plus two small mirror-symmetric islands a few voxels above/behind it
(unconnected to the body) -- the same shape of defect found on the real
six-view backpack test (two ~3-voxel-gap strap islands near the top).

Asserts:
  1. Before bridging, the occupancy has 3 face-connected components (body +
     2 islands) -- confirms the fixture actually reproduces disconnection.
  2. bridge_islands() connects both islands to the body (gap is within the
     threshold), and re-checking connectivity afterward finds exactly 1
     component.
  3. classify_components() labels the mirror-symmetric pair as
     leftStrap/rightStrap.
  4. The bridged, meshed, repaired result is watertight, has 0 boundary/
     non-manifold edges, and 0 real triangle-triangle self-intersections
     (using the same ground-truth check from commit 968eba1) -- bridging
     must not reintroduce either bug class.
  5. An island placed far outside the bridging threshold is correctly left
     disconnected and reported, not silently connected or silently dropped.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
VENDOR_STAGE3 = RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "stage3_build"
sys.path.insert(0, str(VENDOR_STAGE3))
sys.path.insert(0, str(RECON_ROOT))

from visual_hull import _boundary_surface  # noqa: E402
from reconstruct_components import bridge_islands, classify_components, find_connected_components  # noqa: E402
from repair_mesh import repair  # noqa: E402
from validate_mesh import validate  # noqa: E402

RESOLUTION = 40


def cube_voxels(lo, hi):
    return {
        (x, y, z)
        for x in range(lo[0], hi[0])
        for y in range(lo[1], hi[1])
        for z in range(lo[2], hi[2])
    }


def build_fixture():
    # body is symmetric about x=20 (the grid's own midline) so the two
    # straps below are genuine mirror images of each other for the
    # classification check.
    body = cube_voxels((4, 2, 4), (36, 18, 36))
    left_strap = cube_voxels((10, 19, 10), (14, 22, 14))
    right_strap = cube_voxels((26, 19, 10), (30, 22, 14))
    # far enough from the body (and from each other) that no bridging
    # threshold worth using would ever connect it -- must stay disconnected.
    far_away_island = cube_voxels((37, 37, 37), (39, 39, 39))
    occupied = body | left_strap | right_strap | far_away_island
    return occupied


def test_fixture_is_disconnected(occupied):
    components = find_connected_components(occupied)
    assert len(components) == 4, f"expected 4 disconnected pieces in the fixture, got {len(components)}"
    print(f"  [confirmed] fixture has {len(components)} disconnected pieces before bridging")


def test_bridging_connects_straps_but_not_far_island(occupied):
    bridged, reports = bridge_islands(occupied, RESOLUTION, max_gap_voxels=6.0)
    assert len(reports) == 3, f"expected 3 island reports (2 straps + 1 far island), got {len(reports)}"
    bridged_count = sum(1 for r in reports if r["bridged"])
    assert bridged_count == 2, f"expected exactly 2 islands bridged (the near straps), got {bridged_count}"
    unbridged = [r for r in reports if not r["bridged"]]
    assert len(unbridged) == 1, f"expected exactly 1 island left disconnected (the far one), got {len(unbridged)}"
    assert unbridged[0]["reason"], "a left-disconnected island must report why"

    components_after = find_connected_components(bridged)
    assert len(components_after) == 2, (
        f"expected exactly 2 connected pieces after bridging (body+straps, and the untouched far island), "
        f"got {len(components_after)}"
    )
    print(f"  [confirmed] bridging connected the 2 near islands, left the far one disconnected with a reason")
    return bridged, reports


def test_classification(reports):
    low = [0.0, 0.0, 0.0]
    high = [float(RESOLUTION)] * 3
    step = [1.0, 1.0, 1.0]
    labeled = classify_components(reports, low, high, step)
    labels = sorted(r["label"] for r in labeled)
    assert "leftStrap" in labels and "rightStrap" in labels, f"expected a leftStrap/rightStrap pair, got {labels}"
    print(f"  [confirmed] mirror-symmetric islands classified as {labels}")


def test_bridged_mesh_stays_valid(occupied):
    bridged, _ = bridge_islands(occupied, RESOLUTION, max_gap_voxels=6.0)
    low = [-1.0, -1.0, -1.0]
    step = [1.0 / RESOLUTION, 1.0 / RESOLUTION, 1.0 / RESOLUTION]
    vertices, indices = _boundary_surface(bridged, low, step, RESOLUTION)
    repaired = repair({"vertices": vertices, "indices": indices})
    result = validate({"vertices": repaired["vertices"], "indices": repaired["indices"]}, resolution=RESOLUTION)
    assert result["watertight"], f"expected watertight mesh after bridging: {result}"
    assert result["boundaryEdges"] == 0, f"expected 0 boundary edges: {result}"
    assert result["nonManifoldEdges"] == 0, f"expected 0 non-manifold edges: {result}"
    assert not result["selfIntersecting"], f"expected 0 real self-intersections after bridging: {result}"
    assert result["intersectingPairCount"] == 0, f"expected 0 intersecting pairs: {result}"
    print(
        f"  [confirmed] bridged+repaired mesh: {result['triangleCount']} triangles, watertight=True, "
        f"boundary=0, nonManifold=0, selfIntersecting=False"
    )


def main() -> int:
    try:
        occupied = build_fixture()
        test_fixture_is_disconnected(occupied)
        bridged, reports = test_bridging_connects_straps_but_not_far_island(occupied)
        test_classification(reports)
        test_bridged_mesh_stays_valid(occupied)
        print("PASS: component bridging regression test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
