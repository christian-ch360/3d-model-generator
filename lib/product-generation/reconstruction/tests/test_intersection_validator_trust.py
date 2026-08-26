#!/usr/bin/env python3
"""Establishes that the self-intersection validator (and the ground-truth
diagnostic tool) can be trusted, using three deterministic synthetic
meshes with a known-correct answer:

  1. A plain watertight cube -- must report watertight=true,
     selfIntersecting=false, and 0 intersecting triangle pairs.
  2. Two deliberately overlapping cubes -- must report
     selfIntersecting=true, with real (distance == 0, "proper-crossing")
     intersecting pairs found.
  3. Legitimate mesh adjacency that must NEVER be misclassified as
     self-intersection: a coplanar quad split into two triangles sharing
     an edge, two triangles sharing only a single vertex, and the full
     12-triangle cube (every triangle is edge/vertex-adjacent to several
     others).

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_intersection_validator_trust.py
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
VENDOR_STAGE4 = RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "stage4_review"
sys.path.insert(0, str(VENDOR_STAGE4))
sys.path.insert(0, str(RECON_ROOT))

from diagnose_self_intersection import diagnose  # noqa: E402
from validate_mesh import validate  # noqa: E402


def cube(offset: tuple[float, float, float] = (0, 0, 0)) -> tuple[list[list[float]], list[int]]:
    ox, oy, oz = offset
    verts = [[x + ox, y + oy, z + oz] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    idx = [
        0, 1, 3, 0, 3, 2,
        4, 6, 7, 4, 7, 5,
        0, 4, 5, 0, 5, 1,
        2, 3, 7, 2, 7, 6,
        0, 2, 6, 0, 6, 4,
        1, 5, 7, 1, 7, 3,
    ]
    return verts, idx


def test_valid_cube() -> None:
    v, i = cube()
    mesh = {"vertices": v, "indices": i}
    result = validate(mesh)
    assert result["watertight"], f"expected watertight cube: {result}"
    assert not result["selfIntersecting"], f"expected no self-intersection on a valid cube: {result}"
    diag = diagnose(mesh, voxel_size=1.0)
    assert diag["intersectingPairCount"] == 0, f"expected 0 intersecting pairs on a valid cube: {diag}"
    print("  [confirmed] valid watertight cube: watertight=True, selfIntersecting=False, 0 intersecting pairs")


def test_intentionally_intersecting() -> None:
    v1, i1 = cube((0, 0, 0))
    v2, i2 = cube((0.5, 0.5, 0.5))
    vertices = v1 + v2
    indices = i1 + [x + len(v1) for x in i2]
    mesh = {"vertices": vertices, "indices": indices}
    result = validate(mesh)
    assert result["selfIntersecting"], f"expected a deliberate overlap to be caught: {result}"
    diag = diagnose(mesh, voxel_size=1.0)
    assert diag["intersectingPairCount"] > 0, f"expected real intersecting pairs to be found: {diag}"
    for pair in diag["pairs"]:
        assert pair["distance"] == 0.0, f"a genuine crossing pair should have distance 0: {pair}"
        assert pair["classification"] == "proper-crossing", f"expected a proper crossing, got: {pair}"
    print(f"  [confirmed] deliberately overlapping cubes: selfIntersecting=True, {diag['intersectingPairCount']} real pairs found")


def test_normal_adjacency_not_flagged() -> None:
    # coplanar quad split into 2 triangles sharing an edge
    quad_verts = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    quad_idx = [0, 1, 2, 0, 2, 3]
    diag = diagnose({"vertices": quad_verts, "indices": quad_idx}, voxel_size=1.0)
    assert diag["intersectingPairCount"] == 0, f"coplanar edge-sharing triangles must not be flagged: {diag}"

    # two triangles sharing only a single vertex (bowtie)
    bowtie_verts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [-1, 0, 0], [0, -1, 0]]
    bowtie_idx = [0, 1, 2, 3, 4, 5]
    diag2 = diagnose({"vertices": bowtie_verts, "indices": bowtie_idx}, voxel_size=1.0)
    assert diag2["intersectingPairCount"] == 0, f"vertex-sharing triangles must not be flagged: {diag2}"

    # full cube: every triangle is legitimately adjacent to several others
    v, i = cube()
    diag3 = diagnose({"vertices": v, "indices": i}, voxel_size=1.0)
    assert diag3["intersectingPairCount"] == 0, f"a plain cube's own adjacent triangles must not be flagged: {diag3}"

    print("  [confirmed] legitimate adjacency (shared edge, shared vertex, full cube) never flagged as intersection")


def main() -> int:
    try:
        test_valid_cube()
        test_intentionally_intersecting()
        test_normal_adjacency_not_flagged()
        print("PASS: intersection validator trust test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
