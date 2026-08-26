#!/usr/bin/env python3
"""Phase 6 (part 2) of the deterministic multi-view reconstruction
pipeline: mesh smoothing.

Not vendored -- new code. The visual hull carved in Phase 4 is a voxel
boundary surface: every face is axis-aligned, so the result reads as
blocky/stair-stepped rather than as a smooth product silhouette. This
applies plain Laplacian smoothing -- each vertex is repeatedly nudged
toward the average position of the vertices it shares an edge with --
which is the standard, cheap way to soften that without knowing anything
about what the object actually is.

TRADEOFF, STATED PLAINLY: uniform Laplacian smoothing shrinks the mesh
inward (every vertex moves toward its neighborhood's centroid, and a
closed surface's average inward pull is never fully cancelled by outward
pull). A production pipeline would run Taubin smoothing (alternating an
inward and a compensating outward pass) to soften edges without shrinking
volume; this pipeline uses a small lambda and few iterations specifically
to keep that shrinkage small rather than eliminate it, and reports the
resulting volume/bounds change so it's visible, not hidden.

This only runs on a mesh Phase 6's validate_mesh.py has already confirmed
is watertight and manifold -- smoothing a mesh with holes or non-manifold
edges would corrupt topology this script cannot detect.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_ITERATIONS = 3
DEFAULT_LAMBDA = 0.35


def build_adjacency(vertex_count: int, indices: list[int]) -> list[set[int]]:
    adjacency: list[set[int]] = [set() for _ in range(vertex_count)]
    for i in range(0, len(indices), 3):
        a, b, c = indices[i], indices[i + 1], indices[i + 2]
        for x, y in ((a, b), (b, c), (c, a)):
            adjacency[x].add(y)
            adjacency[y].add(x)
    return adjacency


def laplacian_smooth(
    vertices: list[list[float]], indices: list[int], iterations: int, lam: float
) -> list[list[float]]:
    adjacency = build_adjacency(len(vertices), indices)
    current = [list(v) for v in vertices]

    for _ in range(iterations):
        next_positions = [list(v) for v in current]
        for vertex_index, neighbors in enumerate(adjacency):
            if not neighbors:
                continue
            avg = [0.0, 0.0, 0.0]
            for neighbor in neighbors:
                for axis in range(3):
                    avg[axis] += current[neighbor][axis]
            count = len(neighbors)
            for axis in range(3):
                avg[axis] /= count
                next_positions[vertex_index][axis] = (1 - lam) * current[vertex_index][axis] + lam * avg[axis]
        current = next_positions

    return current


def bounds_of(vertices: list[list[float]]) -> dict[str, list[float]]:
    lo = [min(v[axis] for v in vertices) for axis in range(3)]
    hi = [max(v[axis] for v in vertices) for axis in range(3)]
    return {"min": lo, "max": hi}


def smooth(mesh: dict[str, Any], iterations: int, lam: float) -> dict[str, Any]:
    vertices = mesh["vertices"]
    indices = mesh["indices"]
    before_bounds = bounds_of(vertices)
    smoothed = laplacian_smooth(vertices, indices, iterations, lam)
    after_bounds = bounds_of(smoothed)

    def diagonal(bounds: dict[str, list[float]]) -> float:
        return sum((bounds["max"][axis] - bounds["min"][axis]) ** 2 for axis in range(3)) ** 0.5

    before_diag = diagonal(before_bounds)
    after_diag = diagonal(after_bounds)

    return {
        "vertices": smoothed,
        "indices": indices,
        "iterations": iterations,
        "lambda": lam,
        "boundsBefore": before_bounds,
        "boundsAfter": after_bounds,
        # A rough, single-number stand-in for volume change: bounding-box
        # diagonal ratio, not a real volume integral -- cheap and enough to
        # flag "this shrank a lot," not precise enough to trust further.
        "diagonalShrinkFraction": round(1 - (after_diag / before_diag if before_diag > 0 else 1), 4),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="mesh JSON: {vertices, indices}")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--lambda", dest="lam", type=float, default=DEFAULT_LAMBDA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        result = smooth(mesh, args.iterations, args.lam)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False))

    if args.json:
        summary = {k: v for k, v in result.items() if k not in ("vertices", "indices")}
        print(json.dumps(summary, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
