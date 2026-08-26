#!/usr/bin/env python3
"""Regression test for the concave-junction self-intersection false
positive fixed in validate_mesh.py.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_concave_self_intersection_regression.py

FIXTURE: a synthetic "backpack with a strap" silhouette -- a wide
rectangular body with a narrower rectangular strap protruding above it.
The transition from the wide body to the narrow strap is a genuinely
CONCAVE (reflex) feature of the silhouette. Reconstructing this (front
and left views only, matching the exact case that surfaced this in a real
six-view test where top/bottom were rejected as near-duplicates of each
other) reproduces the exact defect: a topologically perfect mesh (0
boundary edges, 0 non-manifold edges, confirmed watertight) that the
vendored self-intersection check still flagged as folding through itself,
because its default epsilon (0.1% of the whole mesh's bounding-box
diagonal) is far smaller than this mesh's own voxel resolution and lands
the sample point back inside a nearby part of the solid at the concave
junction -- a sampling artifact, not a real fold (confirmed separately:
the false positive disappears once epsilon exceeds ~0.2 voxel-widths and
stays clear through 0.5, which is not how a genuine self-intersection
behaves -- it does not clear up as the step size grows).

Asserts:
  1. Without the fix (calling the vendored self_intersection.py's
     analyze_mesh with its own default epsilon), the mesh is flagged
     self-intersecting despite being topologically valid.
  2. With the fix (validate_mesh.py's resolution-scaled epsilon), the same
     mesh passes as not self-intersecting.
  3. A deliberately, genuinely self-intersecting mesh (two overlapping
     cubes) is STILL correctly flagged self-intersecting at the same
     resolution-scaled epsilon -- the fix narrows a false positive, it
     does not blind the check to a real defect.
"""

from __future__ import annotations

import json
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
from validate_mesh import compute_vertex_normals, validate  # noqa: E402


def _png(path: Path, width: int, height: int, draw) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(draw(x, y))
    idat = zlib.compress(bytes(raw))
    path.write_bytes(sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True)


def build_fixture(tmp: Path) -> None:
    width, height = 300, 500

    def body_with_strap(strap_x0: int, strap_x1: int, color: tuple[int, int, int]):
        def draw(x: int, y: int) -> tuple[int, int, int]:
            body = 60 < x < 240 and 80 < y < 440
            strap = strap_x0 < x < strap_x1 and -10 < y < 160
            return color if (body or strap) else (255, 255, 255)

        return draw

    _png(tmp / "front.png", width, height, body_with_strap(130, 170, (30, 60, 120)))
    _png(tmp / "back.png", width, height, body_with_strap(125, 165, (200, 30, 30)))
    _png(tmp / "left.png", width, height, body_with_strap(90, 130, (30, 200, 30)))
    _png(tmp / "right.png", width, height, body_with_strap(95, 135, (30, 30, 200)))


def build_mesh(tmp: Path) -> tuple[dict, int]:
    build_fixture(tmp)
    silhouettes = {}
    for slot in ("front", "back", "left", "right"):
        sil_path = tmp / f"{slot}_sil.json"
        result = _run(
            [str(RECON_ROOT / "extract_silhouette.py"), str(tmp / f"{slot}.png"), "--slot", slot, "--out", str(sil_path)]
        )
        assert result.returncode == 0, f"extract_silhouette.py failed for {slot}: {result.stderr}"
        silhouettes[slot] = sil_path

    alignment_path = tmp / "alignment.json"
    result = _run(
        [
            str(RECON_ROOT / "align_views.py"),
            "--front", str(silhouettes["front"]),
            "--back", str(silhouettes["back"]),
            "--left", str(silhouettes["left"]),
            "--right", str(silhouettes["right"]),
            "--out", str(alignment_path),
        ]
    )
    assert result.returncode == 0, f"align_views.py failed: {result.stderr}"

    descriptor_path = tmp / "descriptor.json"
    result = _run(
        [
            str(RECON_ROOT / "build_hull_descriptor.py"),
            "--front", str(silhouettes["front"]),
            "--back", str(silhouettes["back"]),
            "--left", str(silhouettes["left"]),
            "--right", str(silhouettes["right"]),
            "--alignment", str(alignment_path),
            "--out", str(descriptor_path),
        ]
    )
    assert result.returncode == 0, f"build_hull_descriptor.py failed: {result.stderr}"

    mesh_path = tmp / "mesh.json"
    result = _run([str(RECON_ROOT / "carve_hull.py"), str(descriptor_path), "--out", str(mesh_path), "--json"])
    assert result.returncode == 0, f"carve_hull.py failed: {result.stderr}"
    carve_summary = json.loads(result.stdout)

    mesh = json.loads(mesh_path.read_text())
    return mesh, carve_summary["resolution"]


def test_default_epsilon_false_positive(mesh: dict) -> None:
    normals = compute_vertex_normals(mesh["vertices"], mesh["indices"])
    result = analyze_mesh({"vertices": mesh["vertices"], "indices": mesh["indices"], "normals": normals, "name": "hull"})
    assert result["selfIntersecting"], (
        "expected the default (whole-mesh-diagonal-scaled) epsilon to reproduce the false positive on this "
        f"concave fixture -- fixture may no longer reproduce the issue: {result}"
    )
    print(f"  [confirmed] default epsilon reproduces the false positive: {result['insideVertexCount']} vertex/vertices flagged")


def test_voxel_scaled_epsilon_resolves_it(mesh: dict, resolution: int) -> None:
    result = validate(mesh, resolution=resolution)
    assert result["watertight"], f"expected watertight topology: {result}"
    assert not result["selfIntersecting"], f"expected the voxel-scaled epsilon to clear the false positive: {result}"
    print(f"  [confirmed] voxel-scaled epsilon ({result['intersectionEpsilon']:.6f}) resolves the false positive")


def test_genuine_self_intersection_still_caught(resolution: int) -> None:
    """A real, deliberate fold (two overlapping unit cubes) must still be
    flagged at the same resolution-scaled epsilon this fixture uses --
    otherwise the fix would be hiding real defects, not just false ones."""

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
    vertices = v1 + v2
    indices = i1 + [x + len(v1) for x in i2]

    result = validate({"vertices": vertices, "indices": indices}, resolution=resolution)
    assert result["selfIntersecting"], f"expected a genuine overlap to still be caught: {result}"
    print("  [confirmed] a genuine self-intersection is still caught at the same epsilon scale")


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="concave_self_intersection_regression_"))
    try:
        mesh, resolution = build_mesh(tmp_dir)
        test_default_epsilon_false_positive(mesh)
        test_voxel_scaled_epsilon_resolves_it(mesh, resolution)
        test_genuine_self_intersection_still_caught(resolution)
        print("PASS: concave-junction self-intersection regression test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
