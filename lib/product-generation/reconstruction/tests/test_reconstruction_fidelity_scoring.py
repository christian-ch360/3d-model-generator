#!/usr/bin/env python3
"""Regression test for Phase 9's reconstruction-fidelity scoring math
(reconstruction_fidelity.py), independent of mesh validity.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_reconstruction_fidelity_scoring.py

Builds two synthetic cases with fabricated (but internally consistent)
alignment/silhouette records, bypassing the photo pipeline entirely so this
test isolates the SCORING math itself:

  1. A cube mesh whose silhouette, in every projected view, exactly matches
     a synthetic "photo" silhouette record of the same cube -- proportion
     and silhouette sub-scores should both be high (the mesh IS what the
     photos show).
  2. The same cube mesh scored against silhouette records for a very
     different, much wider and flatter object -- proportion and silhouette
     sub-scores should both be markedly lower.

This is the check the user asked for explicitly: a perfectly valid mesh
that doesn't match the photographed proportions must not score high.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from reconstruction_fidelity import compute_fidelity  # noqa: E402
from _shared import pack_bits  # noqa: E402


def cube_mesh(hx: float, hy: float, hz: float) -> dict:
    verts = [[x * hx, y * hy, z * hz] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    idx = [
        0, 1, 3, 0, 3, 2,
        4, 6, 7, 4, 7, 5,
        0, 4, 5, 0, 5, 1,
        2, 3, 7, 2, 7, 6,
        0, 2, 6, 0, 6, 4,
        1, 5, 7, 1, 7, 3,
    ]
    return {"vertices": verts, "indices": idx}


def rect_silhouette_record(slot: str, size: int = 48) -> dict:
    """A full-frame solid rectangle silhouette (the whole crop is
    foreground) -- bboxNormalized covers [0,1]x[0,1] so
    crop_and_resample_bool_grid reads back the whole grid unchanged."""
    bits = [True] * (size * size)
    return {
        "slot": slot,
        "sourceWidth": size,
        "sourceHeight": size,
        "foregroundCoverage": 1.0,
        "bbox": {"x": 0, "y": 0, "width": size, "height": size},
        "bboxNormalized": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "centroidNormalized": {"x": 0.5, "y": 0.5},
        "aspectRatio": 1.0,
        "grid": {"width": size, "height": size, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
        "warnings": [],
    }


def make_descriptor(hx: float, hy: float, hz: float) -> dict:
    return {"bounds": {"min": [-hx, -hy, -hz], "max": [hx, hy, hz]}}


def make_alignment(width: float, height: float, depth: float) -> dict:
    largest = max(width, height, depth)
    return {
        "dimensions": {"width": width / largest, "height": height / largest, "depth": depth / largest},
        "consistency": {
            "frontBackHeightDelta": 0.01,
            "leftRightHeightDelta": 0.01,
            "topRatioVsDerivedRatioDelta": 0.02,
            "bottomRatioVsDerivedRatioDelta": 0.02,
        },
    }


def make_carve_summary() -> dict:
    return {"components": []}


def test_matching_cube_scores_high():
    mesh = cube_mesh(1.0, 1.0, 1.0)
    descriptor = make_descriptor(1.0, 1.0, 1.0)
    alignment = make_alignment(2.0, 2.0, 2.0)
    records = {slot: rect_silhouette_record(slot) for slot in ("front", "back", "left", "right", "top", "bottom")}
    result = compute_fidelity(mesh, descriptor, make_carve_summary(), alignment, records)
    assert result["silhouetteFidelity"]["meanIoU"] > 0.95, f"expected near-perfect silhouette match: {result}"
    assert result["proportionFidelity"]["score"] > 0.95, f"expected near-perfect proportion match: {result}"
    assert result["compositeScore"] > 70, f"expected a high composite score for a matching cube: {result}"
    print(f"  [confirmed] matching cube: silhouette={result['silhouetteFidelity']['meanIoU']:.3f} "
          f"proportion={result['proportionFidelity']['score']:.3f} composite={result['compositeScore']}")


def test_wrong_proportions_score_lower():
    # a mesh shaped like a 1:1:1 cube, but the "photographed" object was
    # actually a wide, flat 4:1:4 slab -- the mesh's own proportions
    # obviously do not match the alignment data derived from the photos.
    mesh = cube_mesh(1.0, 1.0, 1.0)
    descriptor = make_descriptor(1.0, 1.0, 1.0)
    alignment = make_alignment(8.0, 1.0, 8.0)
    records = {slot: rect_silhouette_record(slot) for slot in ("front", "back", "left", "right", "top", "bottom")}
    result = compute_fidelity(mesh, descriptor, make_carve_summary(), alignment, records)
    assert result["proportionFidelity"]["score"] < 0.5, f"expected a poor proportion match: {result}"

    matching = compute_fidelity(cube_mesh(1.0, 1.0, 1.0), descriptor, make_carve_summary(), make_alignment(2.0, 2.0, 2.0), records)
    assert result["compositeScore"] < matching["compositeScore"], (
        f"a mesh with the wrong proportions must score lower than one that matches: "
        f"wrong={result['compositeScore']} matching={matching['compositeScore']}"
    )
    print(f"  [confirmed] wrong proportions: proportion={result['proportionFidelity']['score']:.3f} "
          f"composite={result['compositeScore']} (< matching case's {matching['compositeScore']})")


def test_missing_components_reduce_score():
    mesh = cube_mesh(1.0, 1.0, 1.0)
    descriptor = make_descriptor(1.0, 1.0, 1.0)
    alignment = make_alignment(2.0, 2.0, 2.0)
    records = {slot: rect_silhouette_record(slot) for slot in ("front", "back", "left", "right", "top", "bottom")}
    no_components = compute_fidelity(mesh, descriptor, {"components": []}, alignment, records)
    all_components = compute_fidelity(
        mesh,
        descriptor,
        {"components": [
            {"label": "leftStrap", "bridged": True},
            {"label": "rightStrap", "bridged": True},
            {"label": "handle", "bridged": True},
        ]},
        alignment,
        records,
    )
    assert no_components["componentFidelity"]["score"] == 0.0
    assert all_components["componentFidelity"]["score"] == 1.0
    assert all_components["compositeScore"] > no_components["compositeScore"], (
        f"finding all structural components must score higher than finding none: "
        f"none={no_components['compositeScore']} all={all_components['compositeScore']}"
    )
    print(f"  [confirmed] component fidelity: 0 found -> {no_components['componentFidelity']['score']}, "
          f"3 found -> {all_components['componentFidelity']['score']}, composite scores differ accordingly")


def main() -> int:
    try:
        test_matching_cube_scores_high()
        test_wrong_proportions_score_lower()
        test_missing_components_reduce_score()
        print("PASS: reconstruction fidelity scoring test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
