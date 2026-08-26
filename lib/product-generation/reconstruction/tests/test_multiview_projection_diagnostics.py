#!/usr/bin/env python3
"""Phase 12 regression tests: (1) multi-view projection, (2) silhouette
difference analysis, (3) regional difference analysis, (8) camera-vs-
geometry diagnostics, (9) six-view comparison artifact generation.

Not vendored -- new code. Pure stdlib except the artifact-generation test,
which needs PIL (a debug-tool-only dependency, see
build_comparison_artifact.py's own docstring). Run directly:

    python3 lib/product-generation/reconstruction/tests/test_multiview_projection_diagnostics.py

FIXTURES: synthetic meshes/masks built directly (a solid cube mesh, and
hand-constructed boolean grids), independent of any real product photo.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from render_projection import diff_masks, regional_error, project_mesh_to_mask  # noqa: E402
from diagnose_reconstruction import CAMERA_UNCERTAIN_VIEWS  # noqa: E402


def test_diff_masks_partition_correctly() -> None:
    # a 4x4 toy case: mesh covers left half, photo covers top half
    size = 4
    mesh_mask = [[x < 2 for x in range(size)] for _y in range(size)]
    photo_mask = [[y < 2 for _x in range(size)] for y in range(size)]
    masks = diff_masks(mesh_mask, photo_mask)
    for y in range(size):
        for x in range(size):
            in_mesh, in_photo = mesh_mask[y][x], photo_mask[y][x]
            assert masks["overlap"][y][x] == (in_mesh and in_photo)
            assert masks["missing"][y][x] == (in_photo and not in_mesh)
            assert masks["excess"][y][x] == (in_mesh and not in_photo)
    # every cell must fall into exactly one of {agree-off, overlap, missing, excess}
    for y in range(size):
        for x in range(size):
            flags = [masks["overlap"][y][x], masks["missing"][y][x], masks["excess"][y][x]]
            agree_off = not mesh_mask[y][x] and not photo_mask[y][x]
            assert sum(flags) + (1 if agree_off else 0) == 1
    print("  [confirmed] overlap/missing/excess partition every cell exactly once")


def test_regional_error_isolates_the_wrong_region() -> None:
    size = 40
    # perfect agreement everywhere except the top band
    mesh_mask = [[True] * size for _ in range(size)]
    photo_mask = [[not (y < 6) for _x in range(size)] for y in range(size)]  # top rows are background in the photo
    result = regional_error(mesh_mask, photo_mask)
    assert result["top"] > 0.5, f"expected the top band to show the injected error: {result}"
    assert result["lower-body"] < 0.05, f"expected the lower band to be clean: {result}"
    print(f"  [confirmed] an error only in the top rows shows up ONLY in the top region: {result}")


def test_regional_error_isolates_left_vs_right() -> None:
    size = 40
    mesh_mask = [[True] * size for _ in range(size)]
    photo_mask = [[x >= size // 2 for x in range(size)] for _y in range(size)]  # left half is background in the photo
    result = regional_error(mesh_mask, photo_mask)
    assert result["left-half"] > 0.5, f"expected left-half error: {result}"
    assert result["right-half"] < 0.05, f"expected right-half to be clean: {result}"
    print(f"  [confirmed] a left-only error shows up ONLY in left-half: {result}")


def cube_mesh():
    verts = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    idx = [
        0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1,
        2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3,
    ]
    return verts, idx


def test_projection_of_a_perfect_cube_is_a_full_square() -> None:
    verts, idx = cube_mesh()
    bounds = {"min": [-1, -1, -1], "max": [1, 1, 1]}
    grid = project_mesh_to_mask(verts, idx, bounds, "front", 20)
    coverage = sum(sum(row) for row in grid) / (20 * 20)
    assert coverage > 0.9, f"a cube's own silhouette should cover nearly the whole projection frame: {coverage}"
    print(f"  [confirmed] a cube projects to a near-full square: coverage={coverage:.3f}")


def test_camera_uncertain_views_are_tagged_correctly() -> None:
    assert "left" in CAMERA_UNCERTAIN_VIEWS and "right" in CAMERA_UNCERTAIN_VIEWS
    assert "top" in CAMERA_UNCERTAIN_VIEWS and "bottom" in CAMERA_UNCERTAIN_VIEWS
    assert "front" not in CAMERA_UNCERTAIN_VIEWS and "back" not in CAMERA_UNCERTAIN_VIEWS
    print("  [confirmed] front/back are treated as reliable geometry signal; left/right/top/bottom flagged as camera-uncertain")


def test_comparison_artifact_generates_a_real_file() -> None:
    from build_comparison_artifact import build_artifact
    from diagnose_reconstruction import diagnose

    verts, idx = cube_mesh()
    mesh = {"vertices": verts, "indices": idx}
    descriptor = {"bounds": {"min": [-1, -1, -1], "max": [1, 1, 1]}}
    carve_summary = {"components": []}
    alignment = {
        "dimensions": {"width": 1.0, "height": 1.0, "depth": 1.0},
        "consistency": {
            "frontBackHeightDelta": 0.0, "leftRightHeightDelta": 0.0,
            "topRatioVsDerivedRatioDelta": 0.0, "bottomRatioVsDerivedRatioDelta": 0.0,
        },
    }

    from _shared import pack_bits
    size = 48
    bits = [True] * (size * size)
    record = {
        "slot": "front", "sourceWidth": size, "sourceHeight": size, "foregroundCoverage": 1.0,
        "bbox": {"x": 0, "y": 0, "width": size, "height": size},
        "bboxNormalized": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "centroidNormalized": {"x": 0.5, "y": 0.5}, "aspectRatio": 1.0,
        "grid": {"width": size, "height": size, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
        "warnings": [],
    }
    records = {slot: record for slot in ("front", "back", "left", "right", "top", "bottom")}
    diagnostic = diagnose(mesh, descriptor, carve_summary, alignment, records)

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "comparison.png"
        build_artifact(diagnostic, Path(tmp), out_path)
        assert out_path.exists() and out_path.stat().st_size > 0, "expected a real, non-empty artifact file"
        print(f"  [confirmed] comparison artifact generated: {out_path.stat().st_size} bytes")


def main() -> int:
    try:
        test_diff_masks_partition_correctly()
        test_regional_error_isolates_the_wrong_region()
        test_regional_error_isolates_left_vs_right()
        test_projection_of_a_perfect_cube_is_a_full_square()
        test_camera_uncertain_views_are_tagged_correctly()
        test_comparison_artifact_generates_a_real_file()
        print("PASS: multi-view projection diagnostics test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
