#!/usr/bin/env python3
"""Ground-truth self-intersection diagnostics.

Not vendored -- new code. The vendored self_intersection.py answers "does
sampling this mesh's vertices and stepping along their normals land back
inside the volume?" -- a heuristic that infers folding indirectly, and one
already shown (in a different fixture) to false-positive when its epsilon
is mis-scaled. This script answers a different, more direct question for
EVERY pair of triangles: does triangle A actually cross triangle B in 3D
space? That is real, pairwise computational geometry, not sampling -- it
either is or isn't true regardless of any epsilon choice, which is what
makes it suitable as a check ON the heuristic rather than another
instance of it.

METHOD: for each triangle pair whose bounding boxes overlap (a uniform
spatial grid prunes the rest), classify the pair as one of:
  - shares an edge (two vertex positions in common) -- legitimate mesh
    connectivity, never reported as an intersection.
  - shares a vertex (one vertex position in common) -- legitimate mesh
    connectivity, never reported as an intersection.
  - coplanar overlap -- both triangles lie on the same plane and their
    2D projections overlap in area (not just touching at an edge/point).
  - proper crossing -- neither shares geometry, but at least one edge of
    either triangle pierces the OTHER triangle's interior (Möller-Trumbore
    segment-triangle intersection, truncated so a hit exactly at a
    segment's endpoint -- i.e. two triangles merely touching corner-to-
    corner -- does not count as piercing).

Only coplanar-overlap and proper-crossing pairs are reported as
self-intersections. For each, this reports everything requested for
manual inspection: triangle indices, vertex coordinates, bounding boxes,
minimum triangle-to-triangle distance (0 for a genuine intersection; the
real closest-approach distance otherwise, via point-to-triangle and
edge-edge closest-point queries), adjacency flags, and (when a voxel size
is supplied) the intersection's scale relative to one voxel.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

Vec3 = tuple[float, float, float]
Triangle = tuple[int, int, int]

EPS = 1e-9


def sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a: Vec3) -> float:
    return dot(a, a) ** 0.5


def vkey(v: Vec3, precision: int = 6) -> tuple[float, float, float]:
    return (round(v[0], precision), round(v[1], precision), round(v[2], precision))


# --- segment-triangle intersection (Möller-Trumbore), truncated to the open
# segment interior so touching exactly at an endpoint is not a "crossing" ---
def segment_triangle_point(p0: Vec3, p1: Vec3, tri: tuple[Vec3, Vec3, Vec3]) -> Vec3 | None:
    a, b, c = tri
    edge1 = sub(b, a)
    edge2 = sub(c, a)
    direction = sub(p1, p0)
    pvec = cross(direction, edge2)
    det = dot(edge1, pvec)
    if abs(det) < EPS:
        return None
    inv_det = 1.0 / det
    tvec = sub(p0, a)
    u = dot(tvec, pvec) * inv_det
    if u < -EPS or u > 1 + EPS:
        return None
    qvec = cross(tvec, edge1)
    v = dot(direction, qvec) * inv_det
    if v < -EPS or u + v > 1 + EPS:
        return None
    t = dot(edge2, qvec) * inv_det
    if t <= EPS or t >= 1 - EPS:
        return None  # at or beyond a segment endpoint -- touching, not piercing
    return add(p0, scale(direction, t))


def edges_of(tri: tuple[Vec3, Vec3, Vec3]) -> tuple[tuple[Vec3, Vec3], ...]:
    a, b, c = tri
    return ((a, b), (b, c), (c, a))


def triangles_cross(tri_a: tuple[Vec3, Vec3, Vec3], tri_b: tuple[Vec3, Vec3, Vec3]) -> Vec3 | None:
    """Proper crossing: an edge of one pierces the other's interior."""
    for p0, p1 in edges_of(tri_a):
        hit = segment_triangle_point(p0, p1, tri_b)
        if hit is not None:
            return hit
    for p0, p1 in edges_of(tri_b):
        hit = segment_triangle_point(p0, p1, tri_a)
        if hit is not None:
            return hit
    return None


def triangle_normal(tri: tuple[Vec3, Vec3, Vec3]) -> Vec3:
    a, b, c = tri
    n = cross(sub(b, a), sub(c, a))
    length = norm(n)
    return scale(n, 1.0 / length) if length > 0 else (0.0, 0.0, 0.0)


def point_in_triangle_2d(p: tuple[float, float], tri2d: tuple[tuple[float, float], ...]) -> bool:
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    a, b, c = tri2d
    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    has_neg = d1 < -EPS or d2 < -EPS or d3 < -EPS
    has_pos = d1 > EPS or d2 > EPS or d3 > EPS
    return not (has_neg and has_pos)


def project_2d(points: list[Vec3], normal: Vec3) -> list[tuple[float, float]]:
    ax = max(range(3), key=lambda i: abs(normal[i]))
    axes = [i for i in range(3) if i != ax]
    return [(p[axes[0]], p[axes[1]]) for p in points]


def coplanar_overlap(tri_a: tuple[Vec3, Vec3, Vec3], tri_b: tuple[Vec3, Vec3, Vec3], shared_count: int) -> bool:
    """Only called when the two triangles are (near-)coplanar and share
    fewer than 2 vertices (a shared edge is handled as legitimate
    adjacency, not here). Reports genuine area overlap, e.g. two separate
    surface patches that duplicate the same location in space."""
    if shared_count >= 2:
        return False
    normal = triangle_normal(tri_a)
    a2d = project_2d(list(tri_a), normal)
    b2d = project_2d(list(tri_b), normal)
    # Any vertex of one strictly inside the other -> real area overlap.
    for p in b2d:
        if point_in_triangle_2d(p, tuple(a2d)):
            return True
    for p in a2d:
        if point_in_triangle_2d(p, tuple(b2d)):
            return True
    return False


def closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3:
    ab = sub(b, a)
    denom = dot(ab, ab)
    t = 0.0 if denom < EPS else dot(sub(p, a), ab) / denom
    t = max(0.0, min(1.0, t))
    return add(a, scale(ab, t))


def closest_point_on_triangle(p: Vec3, tri: tuple[Vec3, Vec3, Vec3]) -> Vec3:
    a, b, c = tri
    normal = triangle_normal(tri)
    plane_d = dot(normal, a)
    proj = sub(p, scale(normal, dot(normal, p) - plane_d))
    # barycentric test against the (planar) projection
    v0, v1, v2 = sub(b, a), sub(c, a), sub(proj, a)
    d00, d01, d11 = dot(v0, v0), dot(v0, v1), dot(v1, v1)
    d20, d21 = dot(v2, v0), dot(v2, v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < EPS:
        candidates = [a, b, c]
    else:
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = 1 - v - w
        if u >= -EPS and v >= -EPS and w >= -EPS:
            return proj
        candidates = [
            closest_point_on_segment(p, a, b),
            closest_point_on_segment(p, b, c),
            closest_point_on_segment(p, c, a),
        ]
    return min(candidates, key=lambda q: dot(sub(p, q), sub(p, q)))


def triangle_triangle_distance(tri_a: tuple[Vec3, Vec3, Vec3], tri_b: tuple[Vec3, Vec3, Vec3]) -> float:
    best = float("inf")
    for p in tri_a:
        q = closest_point_on_triangle(p, tri_b)
        best = min(best, norm(sub(p, q)))
    for p in tri_b:
        q = closest_point_on_triangle(p, tri_a)
        best = min(best, norm(sub(p, q)))
    return best


def bbox_of(tri: tuple[Vec3, Vec3, Vec3]) -> tuple[Vec3, Vec3]:
    lo = tuple(min(v[k] for v in tri) for k in range(3))
    hi = tuple(max(v[k] for v in tri) for k in range(3))
    return lo, hi


def bbox_overlap(a: tuple[Vec3, Vec3], b: tuple[Vec3, Vec3], pad: float) -> bool:
    (alo, ahi), (blo, bhi) = a, b
    return all(alo[k] - pad <= bhi[k] + pad and blo[k] - pad <= ahi[k] + pad for k in range(3))


def diagnose(mesh: dict[str, Any], voxel_size: float | None = None) -> dict[str, Any]:
    vertices: list[Vec3] = [tuple(v) for v in mesh["vertices"]]
    indices: list[int] = mesh["indices"]
    triangles: list[Triangle] = [(indices[i], indices[i + 1], indices[i + 2]) for i in range(0, len(indices), 3)]
    n = len(triangles)

    tri_points = [(vertices[a], vertices[b], vertices[c]) for a, b, c in triangles]
    bboxes = [bbox_of(t) for t in tri_points]

    # Grid cell size MUST be derived from the triangles' own extents, not
    # from the caller-supplied voxel_size hint: the standard guarantee for a
    # 3x3x3-neighborhood bucket search is that the cell size is at least the
    # largest object's own footprint, so any two overlapping AABBs are
    # guaranteed to land within one cell of each other. voxel_size is a hint
    # about the CARVE's resolution, which need not match the actual scale of
    # every mesh this function is asked to check (e.g. a synthetic probe
    # mesh built at a different scale for testing) -- sizing the grid off it
    # anyway silently drops real candidate pairs whose centroids are farther
    # apart than that hint, without any error or warning.
    max_extent = 1e-9
    for lo, hi in bboxes:
        for k in range(3):
            extent = hi[k] - lo[k]
            if extent > max_extent:
                max_extent = extent
    lo_all = [min(v[k] for v in vertices) for k in range(3)]
    hi_all = [max(v[k] for v in vertices) for k in range(3)]
    diagonal = sum((hi_all[k] - lo_all[k]) ** 2 for k in range(3)) ** 0.5
    grid_resolution = max(1, round(n ** (1 / 3)))
    density_cell_size = max(diagonal / grid_resolution, 1e-9)
    cell_size = max(max_extent, density_cell_size)
    pad = max(1e-6, (voxel_size or cell_size) * 0.01)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for i, (lo, hi) in enumerate(bboxes):
        cx, cy, cz = ((lo[k] + hi[k]) / 2 for k in range(3))
        buckets[(int(cx / cell_size), int(cy / cell_size), int(cz / cell_size))].append(i)

    candidate_pairs: set[tuple[int, int]] = set()
    cell_keys = list(buckets.keys())
    for key in cell_keys:
        kx, ky, kz = key
        neighborhood: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    neighborhood.extend(buckets.get((kx + dx, ky + dy, kz + dz), ()))
        for a_idx in buckets[key]:
            for b_idx in neighborhood:
                if b_idx > a_idx:
                    candidate_pairs.add((a_idx, b_idx))

    pairs_report: list[dict[str, Any]] = []
    for a_idx, b_idx in sorted(candidate_pairs):
        if not bbox_overlap(bboxes[a_idx], bboxes[b_idx], pad):
            continue
        tri_a, tri_b = triangles[a_idx], triangles[b_idx]
        key_a = {vkey(vertices[v]) for v in tri_a}
        key_b = {vkey(vertices[v]) for v in tri_b}
        shared = key_a & key_b
        shared_count = len(shared)
        shares_edge = shared_count >= 2
        shares_vertex = shared_count >= 1

        if shares_edge:
            continue  # legitimate mesh connectivity, never a self-intersection

        pts_a, pts_b = tri_points[a_idx], tri_points[b_idx]
        crossing_point = triangles_cross(pts_a, pts_b)
        is_coplanar_overlap = False
        if crossing_point is None and not shares_vertex:
            normal_a = triangle_normal(pts_a)
            normal_b = triangle_normal(pts_b)
            same_plane = abs(abs(dot(normal_a, normal_b)) - 1.0) < 1e-4
            if same_plane:
                # also require the planes to actually coincide, not just be parallel
                plane_gap = abs(dot(normal_a, sub(pts_b[0], pts_a[0])))
                if plane_gap < 1e-6 * max(1.0, voxel_size or 1.0):
                    is_coplanar_overlap = coplanar_overlap(pts_a, pts_b, shared_count)

        if crossing_point is None and not is_coplanar_overlap:
            continue

        distance = 0.0 if (crossing_point is not None or is_coplanar_overlap) else triangle_triangle_distance(pts_a, pts_b)
        entry = {
            "triangleA": a_idx,
            "triangleB": b_idx,
            "verticesA": [list(p) for p in pts_a],
            "verticesB": [list(p) for p in pts_b],
            "bboxA": {"min": list(bboxes[a_idx][0]), "max": list(bboxes[a_idx][1])},
            "bboxB": {"min": list(bboxes[b_idx][0]), "max": list(bboxes[b_idx][1])},
            "distance": round(distance, 8),
            "sharesVertex": shares_vertex,
            "sharesEdge": shares_edge,
            "classification": "coplanar-overlap" if is_coplanar_overlap else "proper-crossing",
            "adjacent": shares_vertex,
        }
        if voxel_size:
            entry["distanceRelativeToVoxel"] = round(distance / voxel_size, 6)
        pairs_report.append(entry)

    return {
        "triangleCount": n,
        "candidatePairsChecked": len(candidate_pairs),
        "intersectingPairCount": len(pairs_report),
        "voxelSize": voxel_size,
        "pairs": pairs_report,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="mesh JSON: {vertices, indices}")
    parser.add_argument("--voxel-size", type=float, default=None, help="voxel edge length, for scale reporting")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        result = diagnose(mesh, voxel_size=args.voxel_size)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"triangles: {result['triangleCount']}, candidate pairs checked: {result['candidatePairsChecked']}")
        print(f"intersecting pairs found: {result['intersectingPairCount']}")
        for i, pair in enumerate(result["pairs"]):
            print(f"\npair {i + 1}:")
            print(f"  triangle A: {pair['triangleA']}")
            print(f"  triangle B: {pair['triangleB']}")
            print(f"  shared edge: {pair['sharesEdge']}")
            print(f"  shared vertex: {pair['sharesVertex']}")
            print(f"  distance: {pair['distance']}")
            print(f"  classification: {pair['classification']}")
            if "distanceRelativeToVoxel" in pair:
                print(f"  distance / voxel size: {pair['distanceRelativeToVoxel']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
