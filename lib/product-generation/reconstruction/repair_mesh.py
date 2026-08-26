#!/usr/bin/env python3
"""Phase 6 (part 0, ahead of validation): raw-mesh hygiene.

Not vendored -- new code. Runs between the Phase 4 carve
(lib/product-generation/reconstruction/carve_hull.py) and Phase 6
validation (validate_mesh.py).

WHAT THIS STAGE DOES NOT DO, AND WHY: an earlier version of this stage
tried to repair non-manifold edges here, at the mesh level, by splitting
the shared vertices of a pinch point into separate per-shell copies (the
standard mesh-repair technique for this class of defect). That repair
provably does not work for this pipeline: this pipeline's validator
(validate_mesh.py, wrapping vendored geometry_integrity.mesh_edge_counts)
counts edges by VERTEX POSITION, not vertex index -- confirmed
empirically, splitting a pinch's vertices into new indices at the same
position left `nonManifoldEdges` completely unchanged, because the two
voxels really are touching in space and no amount of index bookkeeping
changes that. The real fix has to decide, before the mesh exists, whether
that spatial touch is a connection or not -- see carve_hull.py's
docstring for why it resolves the touch as a connection (bridges the
ambiguity) rather than a severance. `count_non_manifold_edges` below is
kept as an observability check only: if it ever reports non-zero on a
mesh that reached this stage, the upstream fix has a gap, and Phase 6
validation will catch and report it rather than this stage silently
papering over it.

What this stage DOES do -- ordinary mesh hygiene that's independent of
the specific defect above, and worth having regardless of what upstream
carver produced the mesh:
  1. weld_vertices       -- merge near-duplicate positions (defensive;
                             the carver already welds by construction, but
                             this stage should not assume any upstream
                             carver does).
  2. remove_degenerate    -- drop zero/near-zero-area triangles.
  3. remove_duplicate_faces -- drop exact-duplicate triangles (same 3
                             vertices, either winding) -- redundant,
                             coincident geometry the pipeline's own
                             "remove internal/invalid geometry" step asked
                             for.
  4. fix_winding          -- propagate consistent winding within each
                             face-connected shell via BFS, flipping any
                             triangle whose shared edge runs the same
                             direction as its neighbor's (should be a
                             no-op on this carver's output, since
                             _boundary_surface already winds every quad
                             from a fixed per-direction table, but a
                             repair stage should not assume that either).
  5. compact              -- drop any vertex no longer referenced.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

Vec3 = list[float]
Triangle = tuple[int, int, int]


def _vkey(v: Vec3, precision: int = 6) -> tuple[float, float, float]:
    return (round(v[0], precision), round(v[1], precision), round(v[2], precision))


def weld_vertices(vertices: list[Vec3], indices: list[int], precision: int = 6) -> tuple[list[Vec3], list[int]]:
    """Merge vertices at (near-)identical positions. Index-preserving order
    is not required downstream, so the first vertex seen at a given
    rounded position becomes the canonical one."""
    canonical: dict[tuple[float, float, float], int] = {}
    remap: list[int] = [0] * len(vertices)
    new_vertices: list[Vec3] = []
    for i, v in enumerate(vertices):
        key = _vkey(v, precision)
        existing = canonical.get(key)
        if existing is None:
            existing = len(new_vertices)
            canonical[key] = existing
            new_vertices.append(v)
        remap[i] = existing
    new_indices = [remap[i] for i in indices]
    return new_vertices, new_indices


def _triangle_area2(vertices: list[Vec3], tri: Triangle) -> float:
    a, b, c = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
    e1 = [b[k] - a[k] for k in range(3)]
    e2 = [c[k] - a[k] for k in range(3)]
    cross = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ]
    return cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2


def remove_degenerate(vertices: list[Vec3], triangles: list[Triangle], epsilon: float = 1e-14) -> list[Triangle]:
    kept = []
    for tri in triangles:
        if tri[0] == tri[1] or tri[1] == tri[2] or tri[2] == tri[0]:
            continue
        if _triangle_area2(vertices, tri) <= epsilon:
            continue
        kept.append(tri)
    return kept


def remove_duplicate_faces(triangles: list[Triangle]) -> list[Triangle]:
    seen: set[frozenset[int]] = set()
    kept = []
    for tri in triangles:
        key = frozenset(tri)
        if len(key) != 3:
            continue
        if key in seen:
            continue
        seen.add(key)
        kept.append(tri)
    return kept


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def count_non_manifold_edges(vertices: list[Vec3], triangles: list[Triangle], precision: int = 6) -> int:
    """Observability only -- see module docstring for why this stage
    cannot fix a non-manifold edge by itself. Keys edges by vertex
    POSITION (matching validate_mesh.py's own definition) rather than
    index, so this reports the same thing Phase 6 validation would."""
    keys = [_vkey(v, precision) for v in vertices]
    edges: dict[tuple[Any, Any], int] = defaultdict(int)
    for tri in triangles:
        for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges[_edge_key(keys[u], keys[v])] += 1
    return sum(1 for count in edges.values() if count > 2)


def fix_winding(triangles: list[Triangle]) -> tuple[list[Triangle], int]:
    """Propagate consistent winding within each face-connected shell via
    BFS: a manifold edge shared by two correctly-wound triangles is
    traversed in OPPOSITE directions by each. If a neighbor traverses it
    the SAME direction, that neighbor is flipped. Returns (triangles,
    flip_count)."""
    n = len(triangles)
    edge_owner: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for ti, (a, b, c) in enumerate(triangles):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_owner[_edge_key(u, v)].append((ti, u, v))

    visited = [False] * n
    result = list(triangles)
    flips = 0

    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        queue = [start]
        while queue:
            ti = queue.pop()
            a, b, c = result[ti]
            for u, v in ((a, b), (b, c), (c, a)):
                for tj, u2, v2 in edge_owner[_edge_key(u, v)]:
                    if tj == ti or visited[tj]:
                        continue
                    # Correct relative winding: the neighbor should traverse
                    # this shared edge in the OPPOSITE direction (v2,u2)==(u,v)
                    # reversed, i.e. u2 == v and v2 == u.
                    if not (u2 == v and v2 == u):
                        aj, bj, cj = result[tj]
                        result[tj] = (aj, cj, bj)
                        flips += 1
                    visited[tj] = True
                    queue.append(tj)
    return result, flips


def compact(vertices: list[Vec3], triangles: list[Triangle]) -> tuple[list[Vec3], list[int]]:
    used = sorted({v for tri in triangles for v in tri})
    remap = {old: new for new, old in enumerate(used)}
    new_vertices = [vertices[old] for old in used]
    new_indices = [remap[v] for tri in triangles for v in tri]
    return new_vertices, new_indices


def repair(mesh: dict[str, Any]) -> dict[str, Any]:
    vertices: list[Vec3] = mesh["vertices"]
    indices: list[int] = mesh["indices"]

    vertices, indices = weld_vertices(vertices, indices)
    triangles = [(indices[i], indices[i + 1], indices[i + 2]) for i in range(0, len(indices), 3)]

    before_count = len(triangles)
    triangles = remove_degenerate(vertices, triangles)
    degenerate_removed = before_count - len(triangles)

    before_count = len(triangles)
    triangles = remove_duplicate_faces(triangles)
    duplicates_removed = before_count - len(triangles)

    non_manifold_observed = count_non_manifold_edges(vertices, triangles)
    triangles, winding_flips = fix_winding(triangles)
    vertices, out_indices = compact(vertices, triangles)

    return {
        "vertices": vertices,
        "indices": out_indices,
        "repair": {
            "degenerateTrianglesRemoved": degenerate_removed,
            "duplicateFacesRemoved": duplicates_removed,
            "nonManifoldEdgesObserved": non_manifold_observed,
            "windingFlips": winding_flips,
            "triangleCountBefore": len(mesh["indices"]) // 3,
            "triangleCountAfter": len(triangles),
            "vertexCountBefore": len(mesh["vertices"]),
            "vertexCountAfter": len(vertices),
        },
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="raw mesh JSON: {vertices, indices}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        result = repair(mesh)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"vertices": result["vertices"], "indices": result["indices"]}, ensure_ascii=False))

    if args.json:
        print(json.dumps(result["repair"], ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
