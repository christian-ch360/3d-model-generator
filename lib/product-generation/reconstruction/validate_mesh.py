#!/usr/bin/env python3
"""Phase 6 (part 1) of the deterministic multi-view reconstruction
pipeline: mesh topology and self-intersection validation.

Not vendored -- new code, but it does no validation math of its own. It
combines two vendored, unmodified functions that didn't have a real mesh
to run against before this pipeline existed:

  - forge/stage4_review/geometry_integrity.py's `mesh_edge_counts` counts
    boundary edges (used by only one triangle -- a hole) and non-manifold
    edges (used by more than two -- a topology defect).
  - forge/stage4_review/self_intersection.py's `analyze_mesh` samples the
    mesh's own vertices and asks whether stepping outward along the
    surface normal lands back inside the volume -- a defect edge counts
    cannot see (see that module's own docstring for the real incident that
    motivated it: a mesh can be perfectly closed and still fold through
    itself).

visual_hull.py's own `_boundary_surface` documents that its output should
already be a closed 2-manifold by construction. This script exists to
VERIFY that claim against the actual carved mesh rather than trust the
comment.

`analyze_mesh` needs real per-vertex normals to give a reliable verdict --
without them it falls back to a centroid-direction heuristic that reads a
voxel-carved mesh's own axis-aligned, grid-planar geometry as folding
through itself at every edge and corner (confirmed empirically: a single
solid box carve flagged ~4% of vertices "inside" using the centroid
fallback, on a mesh whose topology is provably a plain rectangular box).
This script computes real area-weighted vertex normals first and passes
those in, which is standard practice for exactly this reason.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_VENDOR_STAGE4 = Path(__file__).resolve().parent.parent / "img2threejs-vendor" / "forge" / "stage4_review"
sys.path.insert(0, str(_VENDOR_STAGE4))
from geometry_integrity import mesh_edge_counts  # noqa: E402
from self_intersection import analyze_mesh  # noqa: E402


def compute_vertex_normals(vertices: list[list[float]], indices: list[int]) -> list[list[float]]:
    """Area-weighted vertex normals: each triangle's (unnormalized) cross-
    product normal is added to its three corners, then every accumulator is
    normalized. Larger triangles contribute more, which is the standard
    weighting -- an unweighted average lets a tiny sliver triangle pull a
    shared vertex's normal as much as its large neighbor."""
    accum = [[0.0, 0.0, 0.0] for _ in vertices]
    for i in range(0, len(indices), 3):
        a, b, c = indices[i], indices[i + 1], indices[i + 2]
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        e1 = [pb[k] - pa[k] for k in range(3)]
        e2 = [pc[k] - pa[k] for k in range(3)]
        cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ]
        for vertex_index in (a, b, c):
            for k in range(3):
                accum[vertex_index][k] += cross[k]

    normals: list[list[float]] = []
    for vector in accum:
        length = (vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2) ** 0.5
        normals.append([v / length for v in vector] if length > 0 else [0.0, 0.0, 0.0])
    return normals


def validate(mesh: dict[str, Any]) -> dict[str, Any]:
    vertices = mesh.get("vertices")
    indices = mesh.get("indices")
    if not isinstance(vertices, list) or not vertices:
        raise ValueError("mesh has no vertices")
    if not isinstance(indices, list) or not indices:
        raise ValueError("mesh has no indices")

    counts = mesh_edge_counts(vertices, indices)
    watertight = counts["boundaryEdges"] == 0 and counts["nonManifoldEdges"] == 0

    normals = compute_vertex_normals(vertices, indices)
    intersection = analyze_mesh({"vertices": vertices, "indices": indices, "normals": normals, "name": "hull"})

    return {
        "watertight": watertight,
        "boundaryEdges": counts["boundaryEdges"],
        "nonManifoldEdges": counts["nonManifoldEdges"],
        "edgeCount": counts["edgeCount"],
        "vertexCount": len(vertices),
        "triangleCount": len(indices) // 3,
        "selfIntersecting": intersection["selfIntersecting"],
        "insideVertexCount": intersection["insideVertexCount"],
        "sampledVertexCount": intersection["sampledVertexCount"],
        "intersectionError": intersection["error"],
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="mesh JSON: {vertices, indices}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        result = validate(mesh)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    if args.json:
        print(json.dumps(result, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
