#!/usr/bin/env python3
"""Regression test for the non-manifold-mesh defect fixed in carve_hull.py.

Not vendored -- new code. Pure stdlib, no test framework dependency
(matching the rest of this pipeline's own convention), runnable directly:

    python3 lib/product-generation/reconstruction/tests/test_non_manifold_regression.py

Exercises the REAL pipeline scripts as subprocesses, in the same order
app/api/products/generate/route.ts calls them (extract_silhouette ->
align_views -> build_hull_descriptor -> carve_hull -> repair_mesh ->
validate_mesh), rather than importing internal functions directly, so a
regression here would also have been caught by (or would catch) a real
end-to-end run.

FIXTURE: a synthetic "bowtie" front silhouette -- two solid squares
touching at exactly one corner pixel, with nothing connecting them along a
straight edge. Reconstructing this against a back/left/right that don't
erase the bowtie (large solid rectangles covering its full bounding box)
reproduces the exact defect a real, irregular product silhouette can
produce when intersected across 2-3 photographed axes: two occupied
voxels touching only diagonally, which the raw voxel-to-mesh boundary
surface extraction turns into a non-manifold edge (confirmed by locating
the actual reported non-manifold edges in 3D and finding they sit at the
bowtie's exact pinch coordinate). This is not a contrived unit test of an
isolated function -- it is the smallest real silhouette that reproduces
the class of defect the pipeline hit in production.

Asserts:
  1. Without the fix (calling the vendored visual_hull.py's carve
     directly, bypassing carve_hull.py's diagonal-ambiguity resolution),
     the mesh fails validation: non-manifold edges > 0, not watertight.
  2. With the fix (carve_hull.py), the same descriptor produces a mesh
     that passes validation: 0 boundary edges, 0 non-manifold edges,
     watertight, not self-intersecting.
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
VENDOR_ROOT = RECON_ROOT.parent / "img2threejs-vendor"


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

    def front(x: int, y: int) -> tuple[int, int, int]:
        sq1 = 60 <= x < 150 and 150 <= y < 240
        sq2 = 150 <= x < 240 and 240 <= y < 330  # touches sq1 only at corner (150, 240)
        return (30, 60, 120) if (sq1 or sq2) else (255, 255, 255)

    def solid(color: tuple[int, int, int]):
        def draw(x: int, y: int) -> tuple[int, int, int]:
            return color if (55 <= x < 245 and 145 <= y < 335) else (255, 255, 255)

        return draw

    _png(tmp / "front.png", width, height, front)
    _png(tmp / "back.png", width, height, solid((200, 30, 30)))
    _png(tmp / "left.png", width, height, solid((30, 200, 30)))
    _png(tmp / "right.png", width, height, solid((30, 30, 200)))


def extract_silhouettes(tmp: Path) -> dict[str, Path]:
    out = {}
    for slot in ("front", "back", "left", "right"):
        sil_path = tmp / f"{slot}_sil.json"
        result = _run(
            [str(RECON_ROOT / "extract_silhouette.py"), str(tmp / f"{slot}.png"), "--slot", slot, "--out", str(sil_path)]
        )
        assert result.returncode == 0, f"extract_silhouette.py failed for {slot}: {result.stderr}"
        out[slot] = sil_path
    return out


def align(tmp: Path, silhouettes: dict[str, Path]) -> Path:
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
    return alignment_path


def build_descriptor(tmp: Path, silhouettes: dict[str, Path], alignment_path: Path) -> Path:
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
            # Pinned explicitly: this test also feeds the descriptor straight
            # to the vendored carve_visual_hull for the "unfixed" comparison,
            # which enforces its own resolution<=32 cap unconditionally (only
            # carve_hull.py's wrapper raises that cap) -- pinning keeps this
            # topology test independent of Phase 9's pipeline-default change.
            "--resolution", "24",
        ]
    )
    assert result.returncode == 0, f"build_hull_descriptor.py failed: {result.stderr}"
    return descriptor_path


def validate(mesh_path: Path, out_path: Path) -> dict:
    result = _run([str(RECON_ROOT / "validate_mesh.py"), str(mesh_path), "--out", str(out_path), "--json"])
    assert result.returncode == 0, f"validate_mesh.py failed: {result.stderr}"
    return json.loads(result.stdout)


def test_unfixed_carve_is_non_manifold(tmp: Path, descriptor_path: Path) -> None:
    """Sanity check on the fixture itself: carving with the UNMODIFIED
    vendored visual_hull.py directly (no diagonal-ambiguity fix) must
    reproduce the defect. If this ever stops failing, the fixture no
    longer reproduces the bug it's meant to guard, and needs revisiting."""
    raw_mesh_path = tmp / "mesh.unfixed.json"
    result = _run(
        [str(VENDOR_ROOT / "forge" / "stage3_build" / "visual_hull.py"), str(descriptor_path), "--out", str(raw_mesh_path), "--json"]
    )
    assert result.returncode == 0, f"vendored visual_hull.py failed: {result.stderr}"

    validation = validate(raw_mesh_path, tmp / "validation.unfixed.json")
    assert validation["nonManifoldEdges"] > 0, (
        "expected the unfixed carve to reproduce non-manifold edges (fixture no longer reproduces the bug): "
        f"{validation}"
    )
    assert not validation["watertight"], f"expected the unfixed carve to NOT be watertight: {validation}"
    print(f"  [confirmed] unfixed carve reproduces the defect: {validation['nonManifoldEdges']} non-manifold edge(s)")


def test_fixed_carve_is_valid(tmp: Path, descriptor_path: Path) -> None:
    """The actual fix: carve_hull.py's diagonal-ambiguity resolution, then
    repair_mesh.py's hygiene pass, must together produce a mesh that
    passes strict validation."""
    mesh_path = tmp / "mesh.json"
    carve_result = _run([str(RECON_ROOT / "carve_hull.py"), str(descriptor_path), "--out", str(mesh_path), "--json"])
    assert carve_result.returncode == 0, f"carve_hull.py failed: {carve_result.stderr}"
    carve_summary = json.loads(carve_result.stdout)
    assert carve_summary["diagonalAmbiguitiesResolved"] > 0, (
        "expected carve_hull.py to report resolving diagonal ambiguities on this fixture "
        f"(got 0 -- fixture may no longer trigger the defect): {carve_summary}"
    )

    repaired_path = tmp / "mesh.repaired.json"
    repair_result = _run([str(RECON_ROOT / "repair_mesh.py"), str(mesh_path), "--out", str(repaired_path), "--json"])
    assert repair_result.returncode == 0, f"repair_mesh.py failed: {repair_result.stderr}"
    repair_summary = json.loads(repair_result.stdout)
    assert repair_summary["nonManifoldEdgesObserved"] == 0, (
        f"repair_mesh.py observed non-manifold edges after carve_hull.py's fix -- the fix has a gap: {repair_summary}"
    )

    validation = validate(repaired_path, tmp / "validation.fixed.json")
    assert validation["boundaryEdges"] == 0, f"expected 0 boundary edges: {validation}"
    assert validation["nonManifoldEdges"] == 0, f"expected 0 non-manifold edges: {validation}"
    assert validation["watertight"], f"expected watertight mesh: {validation}"
    assert not validation["selfIntersecting"], f"expected no self-intersection: {validation}"
    print(
        f"  [confirmed] fixed carve passes strict validation: {validation['triangleCount']} triangles, "
        f"{validation['vertexCount']} vertices, watertight={validation['watertight']}, "
        f"selfIntersecting={validation['selfIntersecting']}"
    )


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="non_manifold_regression_"))
    try:
        print(f"fixture: {tmp_dir}")
        build_fixture(tmp_dir)
        silhouettes = extract_silhouettes(tmp_dir)
        alignment_path = align(tmp_dir, silhouettes)
        descriptor_path = build_descriptor(tmp_dir, silhouettes, alignment_path)

        test_unfixed_carve_is_non_manifold(tmp_dir, descriptor_path)
        test_fixed_carve_is_valid(tmp_dir, descriptor_path)

        print("PASS: non-manifold regression test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
