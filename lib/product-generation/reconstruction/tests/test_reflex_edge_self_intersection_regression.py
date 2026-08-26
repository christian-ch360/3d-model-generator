#!/usr/bin/env python3
"""Regression test for the reflex-edge self-intersection false positive
discovered by fuzzing three-axis (front/back/left/right/top/bottom) carves.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_reflex_edge_self_intersection_regression.py

BACKGROUND: an 80-trial randomized fuzz of the real pipeline scripts (front/
back/left/right/top/bottom silhouettes -> align_views -> build_hull_descriptor
-> carve_hull -> repair_mesh -> validate_mesh) found 8 reconstructions with
perfect topology (0 boundary edges, 0 non-manifold edges, watertight=true)
that `analyze_mesh`'s ray-parity check still flagged `selfIntersecting: true`.
Tracing the flagged vertices back to their incident triangles in every one of
those 8 cases showed the same pattern: every flagged vertex sat on a
CONCAVE (reflex) edge where a horizontal "shelf" face (e.g. normal (0,1,0))
meets a vertical "wall" face (e.g. normal (0,0,-1)) -- exactly the edge an
L-shaped (or notched) top/bottom footprint produces where it carves against
the front/back/left/right silhouettes. `analyze_mesh`'s outward-direction
estimate at a vertex (the area-weighted average of its incident face
normals) is only valid at a CONVEX edge; at a concave edge the true exterior
lies on the opposite side of that average, so stepping "outward" walks the
sample further into the solid's own re-entrant corner. A full epsilon sweep
(0.01 to 5.0 voxel-widths) on one such case showed insideVertexCount staying
flat, then dropping to 0, then climbing back up as epsilon grew past ~1
voxel -- the signature of a wrong STEP DIRECTION, not a wrong step distance;
no epsilon value fixes it.

FIXTURE: the exact randomized six-view fixture (seed 24) that produced one
of those 8 reflex-edge false positives during the fuzz -- a random
front/back/left/right body-plus-features silhouette crossed with a random
top/bottom ellipse-plus-blobs footprint, generated with a fixed RNG seed so
the same concave interior corner is reproduced deterministically every run.

Asserts:
  1. The mesh is topologically perfect (0 boundary edges, 0 non-manifold
     edges, watertight) -- this is not a topology defect.
  2. The vendored ray-parity heuristic (analyze_mesh, used directly with
     real per-vertex normals and the voxel-scaled epsilon) still flags it
     self-intersecting -- confirming the fixture reproduces the false
     positive rather than trivially passing.
  3. The real triangle-triangle crossing test (diagnose_self_intersection.py)
     finds ZERO intersecting pairs on the same mesh -- proving the flag is a
     detector artifact, not a real fold.
  4. validate_mesh.py's actual output (the authoritative, ground-truth-based
     verdict) reports selfIntersecting=False for this mesh.
  5. A deliberately, genuinely self-intersecting mesh (two overlapping unit
     cubes) is STILL correctly flagged by validate_mesh.py -- the fix
     narrows a false positive, it does not blind the check to a real defect.
"""

from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
VENDOR_STAGE4 = RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "stage4_review"
sys.path.insert(0, str(VENDOR_STAGE4))
sys.path.insert(0, str(RECON_ROOT))

from self_intersection import analyze_mesh  # noqa: E402
from validate_mesh import compute_vertex_normals, validate, voxel_scaled_epsilon  # noqa: E402
from diagnose_self_intersection import diagnose  # noqa: E402


def _png_raw(path: Path, w: int, h: int, on) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend((30, 60, 120) if on(x, y) else (255, 255, 255))
    idat = zlib.compress(bytes(raw))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def _png(path: Path, w: int, h: int, rects: list[tuple[int, int, int, int]]) -> None:
    _png_raw(path, w, h, lambda x, y: any(x0 < x < x1 and y0 < y < y1 for (x0, y0, x1, y1) in rects))


def _random_view(rng: random.Random, w: int, h: int) -> list[tuple[int, int, int, int]]:
    bx0, by0 = rng.randint(30, 80), rng.randint(50, 120)
    bx1, by1 = rng.randint(w - 80, w - 20), rng.randint(h - 100, h - 20)
    rects = [(bx0, by0, bx1, by1)]
    for _ in range(rng.randint(0, 4)):
        kind = rng.choice(["strap", "pocket", "notch"])
        if kind == "strap":
            sx0 = rng.randint(bx0, bx1 - 20)
            sx1 = sx0 + rng.randint(8, 50)
            rects.append((sx0, by0 - rng.randint(40, 100), min(sx1, bx1), by0 + rng.randint(20, 80)))
        elif kind == "pocket":
            px0 = rng.randint(bx0, bx1 - 30)
            px1 = px0 + rng.randint(15, 60)
            py0 = rng.randint(by0, by1 - 60)
            py1 = py0 + rng.randint(15, 60)
            rects.append((px0 - rng.randint(0, 20), py0, px1 + rng.randint(0, 20), py1))
        else:  # notch -- a corner nibble, prone to producing thin/diagonal features
            corner = rng.choice(["tl", "tr", "bl", "br"])
            nw, nh = rng.randint(15, 45), rng.randint(15, 45)
            if corner == "tl":
                rects.append((bx0 - 10, by0 - 10, bx0 + nw, by0 + nh))
            elif corner == "tr":
                rects.append((bx1 - nw, by0 - 10, bx1 + 10, by0 + nh))
            elif corner == "bl":
                rects.append((bx0 - 10, by1 - nh, bx0 + nw, by1 + 10))
            else:
                rects.append((bx1 - nw, by1 - nh, bx1 + 10, by1 + 10))
    return rects


def _random_topbottom(rng: random.Random, w: int, h: int):
    cx, cy = w // 2 + rng.randint(-15, 15), h // 2 + rng.randint(-15, 15)
    rx, ry = rng.randint(70, 120), rng.randint(50, 90)
    extra = []
    for _ in range(rng.randint(0, 2)):
        ex, ey = cx + rng.randint(-rx, rx), cy + rng.randint(-ry, ry)
        er = rng.randint(10, 35)
        extra.append((ex, ey, er))

    def draw(x: int, y: int) -> bool:
        on = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
        for ex, ey, er in extra:
            if (x - ex) ** 2 + (y - ey) ** 2 <= er * er:
                on = True
        return on

    return draw


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True)


# The exact seed that reproduced a reflex-edge false positive during the
# 80-trial fuzz: fixed so this fixture is bit-for-bit deterministic.
FIXTURE_SEED = 24


def build_mesh(tmp: Path) -> tuple[dict, int]:
    rng = random.Random(FIXTURE_SEED)
    w, h = 300, 500
    for slot in ("front", "back", "left", "right"):
        _png(tmp / f"{slot}.png", w, h, _random_view(rng, w, h))

    tw, th = 300, 300
    for slot in ("top", "bottom"):
        _png_raw(tmp / f"{slot}.png", tw, th, _random_topbottom(rng, tw, th))

    silhouettes = {}
    for slot in ("front", "back", "left", "right", "top", "bottom"):
        sil_path = tmp / f"{slot}_sil.json"
        result = _run(
            [str(RECON_ROOT / "extract_silhouette.py"), str(tmp / f"{slot}.png"), "--slot", slot, "--out", str(sil_path)]
        )
        assert result.returncode == 0, f"extract_silhouette.py failed for {slot}: {result.stderr}"
        silhouettes[slot] = sil_path

    view_args = []
    for slot in ("front", "back", "left", "right", "top", "bottom"):
        view_args += [f"--{slot}", str(silhouettes[slot])]

    alignment_path = tmp / "alignment.json"
    result = _run([str(RECON_ROOT / "align_views.py"), *view_args, "--out", str(alignment_path)])
    assert result.returncode == 0, f"align_views.py failed: {result.stderr}"

    descriptor_path = tmp / "descriptor.json"
    result = _run(
        [
            str(RECON_ROOT / "build_hull_descriptor.py"),
            *view_args,
            "--alignment", str(alignment_path),
            "--out", str(descriptor_path),
            # Pinned explicitly: this test reproduces a SPECIFIC, exact
            # false-positive fingerprint (insideVertexCount=39, edgeCount=8352,
            # etc.) captured at resolution 24 during the original fuzz --
            # pinning keeps it reproducing that exact case independent of
            # Phase 9's pipeline-default resolution change.
            "--resolution", "24",
        ]
    )
    assert result.returncode == 0, f"build_hull_descriptor.py failed: {result.stderr}"

    mesh_path = tmp / "mesh.json"
    result = _run([str(RECON_ROOT / "carve_hull.py"), str(descriptor_path), "--out", str(mesh_path), "--json"])
    assert result.returncode == 0, f"carve_hull.py failed: {result.stderr}"
    carve_summary = json.loads(result.stdout)

    repaired_path = tmp / "mesh.repaired.json"
    result = _run([str(RECON_ROOT / "repair_mesh.py"), str(mesh_path), "--out", str(repaired_path), "--json"])
    assert result.returncode == 0, f"repair_mesh.py failed: {result.stderr}"

    return json.loads(repaired_path.read_text()), carve_summary["resolution"]


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="reflex_edge_regression_"))
    try:
        mesh, resolution = build_mesh(tmp_dir)
        vertices, indices = mesh["vertices"], mesh["indices"]

        from geometry_integrity import mesh_edge_counts  # noqa: E402

        counts = mesh_edge_counts(vertices, indices)
        watertight = counts["boundaryEdges"] == 0 and counts["nonManifoldEdges"] == 0
        assert watertight, f"expected perfect topology on this fixture: {counts}"
        print(f"  [confirmed] topology is clean: {counts}, watertight={watertight}")

        normals = compute_vertex_normals(vertices, indices)
        epsilon = voxel_scaled_epsilon(vertices, resolution)
        heuristic = analyze_mesh(
            {"vertices": vertices, "indices": indices, "normals": normals, "name": "hull"}, epsilon=epsilon
        )
        assert heuristic["selfIntersecting"], (
            "expected the ray-parity heuristic to reproduce the reflex-edge false positive on this "
            f"L-shaped-footprint fixture -- fixture may no longer reproduce the issue: {heuristic}"
        )
        print(f"  [confirmed] ray-parity heuristic still flags it: insideVertexCount={heuristic['insideVertexCount']}")

        voxel_size = epsilon / 0.25
        ground_truth = diagnose(mesh, voxel_size=voxel_size)
        assert ground_truth["intersectingPairCount"] == 0, (
            f"expected zero real triangle-triangle crossings on this fixture: {ground_truth}"
        )
        print("  [confirmed] real triangle-triangle crossing test finds 0 pairs -- the flag is a detector artifact")

        result = validate(mesh, resolution=resolution)
        assert not result["selfIntersecting"], f"expected validate_mesh.py to report no self-intersection: {result}"
        assert result["heuristicSelfIntersecting"], "expected the raw heuristic field to still show the artifact"
        print(f"  [confirmed] validate_mesh.py's authoritative verdict: selfIntersecting={result['selfIntersecting']}")

        def cube(offset: tuple[float, float, float]) -> tuple[list[list[float]], list[int]]:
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

        v1, i1 = cube((0, 0, 0))
        v2, i2 = cube((0.5, 0.5, 0.5))
        overlap_mesh = {"vertices": v1 + v2, "indices": i1 + [x + len(v1) for x in i2]}
        overlap_result = validate(overlap_mesh, resolution=resolution)
        assert overlap_result["selfIntersecting"], f"expected a genuine overlap to still be caught: {overlap_result}"
        print("  [confirmed] a genuine self-intersection is still caught")

        print("PASS: reflex-edge self-intersection regression test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
