#!/usr/bin/env python3
"""Regression test for Phase 9/10's reconstruction-fidelity scoring math
(reconstruction_fidelity.py), independent of mesh validity.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_reconstruction_fidelity_scoring.py

Builds synthetic cases with fabricated (but internally consistent)
alignment/silhouette/component records, bypassing the photo pipeline
entirely so this test isolates the SCORING math itself.

PHASE 10 REWEIGHTING, AND WHY THE TESTS BELOW LOOK THE WAY THEY DO: Phase 9's
version weighted silhouette+proportion at 45% combined and both are near-
tautological, so a "perfect" cube with zero detected components/surface
features used to score high anyway. Phase 10 shifted half the weight onto
componentRecovery + surfaceFeatureRecovery specifically so THAT can no
longer happen -- a mesh with no recovered structure now scores around 50,
not 80+, even with perfect silhouette/proportion match. `full_carve_summary()`
below supplies a complete, high-confidence set of components/features so the
"matching" test cases can isolate silhouette/proportion the way Phase 9's
version did; `test_no_structure_scores_moderate` documents the new, lower
ceiling for a structure-less mesh explicitly, so a future change to the
weights breaks this test on purpose, not by accident.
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


def empty_carve_summary() -> dict:
    return {"components": []}


def full_carve_summary() -> dict:
    """A complete, high-confidence set of components/surface features --
    matches the Step 6 schema exactly (type/estimatedDimensions/
    attachmentPoints/confidence/sourceViews/geometricRepresentation)."""
    dims = {"width": 0.1, "height": 0.1, "depth": 0.1}
    return {
        "components": [
            {"label": "leftStrap", "type": "leftStrap", "bridged": True, "confidence": 0.9,
             "geometricRepresentation": "voxel-bridge", "estimatedDimensions": dims, "attachmentPoints": [], "sourceViews": []},
            {"label": "rightStrap", "type": "rightStrap", "bridged": True, "confidence": 0.9,
             "geometricRepresentation": "voxel-bridge", "estimatedDimensions": dims, "attachmentPoints": [], "sourceViews": []},
            {"label": "handle", "type": "handle", "bridged": True, "confidence": 0.9,
             "geometricRepresentation": "voxel-bridge", "estimatedDimensions": dims, "attachmentPoints": [], "sourceViews": []},
            {"label": "zipper", "type": "zipper", "bridged": None, "confidence": 0.9,
             "geometricRepresentation": "surface-displacement", "estimatedDimensions": dims, "attachmentPoints": [], "sourceViews": ["front"]},
            {"label": "panel-boundary", "type": "panel-boundary", "bridged": None, "confidence": 0.9,
             "geometricRepresentation": "surface-displacement", "estimatedDimensions": dims, "attachmentPoints": [], "sourceViews": ["front"]},
        ]
    }


def test_matching_cube_with_full_structure_scores_high():
    mesh = cube_mesh(1.0, 1.0, 1.0)
    descriptor = make_descriptor(1.0, 1.0, 1.0)
    alignment = make_alignment(2.0, 2.0, 2.0)
    records = {slot: rect_silhouette_record(slot) for slot in ("front", "back", "left", "right", "top", "bottom")}
    result = compute_fidelity(mesh, descriptor, full_carve_summary(), alignment, records)
    assert result["silhouetteFidelity"]["meanIoU"] > 0.95, f"expected near-perfect silhouette match: {result}"
    assert result["proportionFidelity"]["score"] > 0.95, f"expected near-perfect proportion match: {result}"
    assert result["componentRecovery"]["score"] > 0.85, f"expected near-full component recovery: {result}"
    assert result["surfaceFeatureRecovery"]["score"] > 0.85, f"expected near-full surface-feature recovery: {result}"
    assert result["compositeScore"] > 85, f"expected a high composite score when everything matches: {result}"
    print(f"  [confirmed] matching cube + full structure: composite={result['compositeScore']}")


def test_no_structure_scores_moderate_not_high():
    # Phase 10's whole point: a mesh with PERFECT silhouette/proportion but
    # ZERO recovered structure must no longer score in the 80s the way
    # Phase 9's weighting allowed -- componentRecovery and
    # surfaceFeatureRecovery are 50% of the composite combined.
    mesh = cube_mesh(1.0, 1.0, 1.0)
    descriptor = make_descriptor(1.0, 1.0, 1.0)
    alignment = make_alignment(2.0, 2.0, 2.0)
    records = {slot: rect_silhouette_record(slot) for slot in ("front", "back", "left", "right", "top", "bottom")}
    result = compute_fidelity(mesh, descriptor, empty_carve_summary(), alignment, records)
    assert result["componentRecovery"]["score"] == 0.0
    assert result["surfaceFeatureRecovery"]["score"] == 0.0
    assert result["compositeScore"] < 65, (
        f"a mesh with perfect silhouette/proportion but no recovered structure must not score high: {result}"
    )
    full = compute_fidelity(mesh, descriptor, full_carve_summary(), alignment, records)
    assert full["compositeScore"] - result["compositeScore"] > 30, (
        f"recovering all structure must raise the score substantially more than silhouette/proportion alone could: "
        f"no-structure={result['compositeScore']} full-structure={full['compositeScore']}"
    )
    print(f"  [confirmed] no structure: composite={result['compositeScore']} "
          f"(vs full-structure {full['compositeScore']}) -- silhouette/proportion alone can no longer carry the score")


def test_wrong_proportions_score_lower():
    # a mesh shaped like a 1:1:1 cube, but the "photographed" object was
    # actually a wide, flat 8:1:8 slab -- the mesh's own proportions
    # obviously do not match the alignment data derived from the photos.
    # Both cases get full_carve_summary() so only proportion varies.
    mesh = cube_mesh(1.0, 1.0, 1.0)
    descriptor = make_descriptor(1.0, 1.0, 1.0)
    alignment = make_alignment(8.0, 1.0, 8.0)
    records = {slot: rect_silhouette_record(slot) for slot in ("front", "back", "left", "right", "top", "bottom")}
    result = compute_fidelity(mesh, descriptor, full_carve_summary(), alignment, records)
    # depthShape (folded into this score) compares mesh vs. the PHOTO
    # silhouette's own per-band depth, which this synthetic fixture keeps
    # a trivial full rectangle regardless of the claimed alignment -- so it
    # stays a perfect match here and dilutes the global mismatch this test
    # is actually probing. A real photo set wouldn't decouple the two like
    # that (both come from the same photos), so 0.7 (not the global-only
    # score's own ~0.42) is the right bar for this synthetic case.
    assert result["proportionFidelity"]["score"] < 0.7, f"expected a poor proportion match: {result}"
    assert result["proportionFidelity"]["globalScore"] < 0.5, f"expected a poor GLOBAL proportion match: {result}"

    matching = compute_fidelity(cube_mesh(1.0, 1.0, 1.0), descriptor, full_carve_summary(), make_alignment(2.0, 2.0, 2.0), records)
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
    no_components = compute_fidelity(mesh, descriptor, empty_carve_summary(), alignment, records)
    all_components = compute_fidelity(mesh, descriptor, full_carve_summary(), alignment, records)
    assert no_components["componentRecovery"]["score"] == 0.0
    assert all_components["componentRecovery"]["score"] > 0.85
    assert all_components["compositeScore"] > no_components["compositeScore"], (
        f"finding all structural components must score higher than finding none: "
        f"none={no_components['compositeScore']} all={all_components['compositeScore']}"
    )
    print(f"  [confirmed] component recovery: 0 found -> {no_components['componentRecovery']['score']}, "
          f"3 found -> {all_components['componentRecovery']['score']}, composite scores differ accordingly")


def main() -> int:
    try:
        test_matching_cube_with_full_structure_scores_high()
        test_no_structure_scores_moderate_not_high()
        test_wrong_proportions_score_lower()
        test_missing_components_reduce_score()
        print("PASS: reconstruction fidelity scoring test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
