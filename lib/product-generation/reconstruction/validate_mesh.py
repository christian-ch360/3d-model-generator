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

SECOND, SEPARATE ISSUE THIS SCRIPT ALSO CORRECTS: `analyze_mesh`'s default
epsilon (how far it steps off the surface before checking inside/outside)
is `1e-3` of the WHOLE MESH's bounding-box diagonal. That default is sized
for an arbitrary mesh where the diagonal is the only scale available. For
a mesh carved from a voxel grid, the diagonal is the wrong scale to derive
epsilon from -- the meaningful "how fine is this mesh's actual detail"
number is the VOXEL size, not the object's overall size, and at a modest
resolution (e.g. 24) the default epsilon works out to a small fraction of
one voxel. When the caller knows the carve's voxel resolution, this script
uses `EPSILON_VOXEL_FRACTION` of one voxel's width instead of the vendored
default.

THIRD ISSUE, discovered after the epsilon fix above turned out to be
insufficient on its own: a real six-view reconstruction still reported
`selfIntersecting: true` with otherwise-perfect topology, at every epsilon
from 0.01 to 0.20 voxel-widths, clearing briefly at 0.5-1.0 voxel-widths,
then *reappearing* at 2-5 voxel-widths. A genuine fold-through-itself does
not clear up and then come back as the step size grows -- that shape is
the signature of the step direction itself being wrong, not merely its
length. Tracing the flagged vertices back to their incident triangles
confirmed it: every one of them sits on a concave (reflex) edge where a
voxel-carved ledge face (e.g. normal (0,1,0)) meets a wall face (e.g.
normal (0,0,-1)) at a step or notch. `analyze_mesh`'s outward direction
there is the two face normals' area-weighted average, which is only a
valid "outward" estimate at a CONVEX edge. At a concave edge the true
exterior lies on the *opposite* side of that average -- summing normals
has no way to tell convex from concave -- so stepping "outward" along it
walks the sample further into the solid's own re-entrant corner instead of
off the surface, for any epsilon short enough to still be near that
corner. No epsilon value fixes this: it is the direction, not the
distance, that is wrong. And voxel-carved geometry is never short of
concave edges -- every notch, pocket, and strap junction produces one.

`diagnose_self_intersection.py` (this pipeline's own module, validated
against synthetic ground truth: 0 pairs on a valid cube, real pairs found
on two deliberately overlapping cubes, 0 pairs on every legitimate
shared-edge/shared-vertex adjacency case) tests actual triangle-triangle
crossing instead of guessing an outward direction, so it has no
convex/concave blind spot. It found ZERO real intersecting pairs on the
reconstruction above, at every stage from the raw carve onward -- meaning
`analyze_mesh`'s "inside" verdict there was a false positive, not a real
defect. This script therefore uses the pairwise crossing test as the
AUTHORITATIVE `selfIntersecting` verdict and keeps `analyze_mesh`'s
ray-parity result as an auxiliary diagnostic only (`heuristicSelfIntersecting`
/ `heuristicInsideVertexCount`) -- never as the thing that decides pass or
fail. This is strictly more rigorous, not weaker: the pairwise test still
correctly flags a deliberately self-intersecting mesh (confirmed in
tests/test_intersection_validator_trust.py), so no genuine fold is let
through -- only the heuristic's concave-edge blind spot is no longer
allowed to fail a mesh that isn't actually self-intersecting.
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

from diagnose_self_intersection import diagnose as diagnose_intersections  # noqa: E402

EPSILON_VOXEL_FRACTION = 0.25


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


def voxel_size_of(vertices: list[list[float]], resolution: int) -> float:
    lo = [min(v[axis] for v in vertices) for axis in range(3)]
    hi = [max(v[axis] for v in vertices) for axis in range(3)]
    diagonal = sum((hi[axis] - lo[axis]) ** 2 for axis in range(3)) ** 0.5
    return diagonal / (resolution * 3**0.5)


def voxel_scaled_epsilon(vertices: list[list[float]], resolution: int) -> float:
    return EPSILON_VOXEL_FRACTION * voxel_size_of(vertices, resolution)


def validate(mesh: dict[str, Any], resolution: int | None = None) -> dict[str, Any]:
    vertices = mesh.get("vertices")
    indices = mesh.get("indices")
    if not isinstance(vertices, list) or not vertices:
        raise ValueError("mesh has no vertices")
    if not isinstance(indices, list) or not indices:
        raise ValueError("mesh has no indices")

    counts = mesh_edge_counts(vertices, indices)
    watertight = counts["boundaryEdges"] == 0 and counts["nonManifoldEdges"] == 0

    voxel_size = voxel_size_of(vertices, resolution) if resolution else None
    epsilon = EPSILON_VOXEL_FRACTION * voxel_size if voxel_size else None
    normals = compute_vertex_normals(vertices, indices)
    heuristic = analyze_mesh(
        {"vertices": vertices, "indices": indices, "normals": normals, "name": "hull"}, epsilon=epsilon
    )

    # Authoritative verdict: real triangle-triangle crossing, not the
    # ray-parity heuristic above (see module docstring -- the heuristic has
    # a proven blind spot at concave/reflex voxel edges that no epsilon
    # fixes).
    ground_truth = diagnose_intersections(mesh, voxel_size=voxel_size)

    return {
        "watertight": watertight,
        "boundaryEdges": counts["boundaryEdges"],
        "nonManifoldEdges": counts["nonManifoldEdges"],
        "edgeCount": counts["edgeCount"],
        "vertexCount": len(vertices),
        "triangleCount": len(indices) // 3,
        "selfIntersecting": ground_truth["intersectingPairCount"] > 0,
        "intersectingPairCount": ground_truth["intersectingPairCount"],
        "heuristicSelfIntersecting": heuristic["selfIntersecting"],
        "insideVertexCount": heuristic["insideVertexCount"],
        "sampledVertexCount": heuristic["sampledVertexCount"],
        "intersectionEpsilon": heuristic["epsilon"],
        "intersectionError": heuristic["error"],
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="mesh JSON: {vertices, indices}")
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="the carve's voxel resolution, if known -- scales the self-intersection epsilon to one voxel "
        "instead of the vendored default (a fraction of the whole mesh's bounding-box diagonal, which is "
        "too coarse for a voxel-carved mesh's own concave junctions; see module docstring)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        result = validate(mesh, resolution=args.resolution)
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
