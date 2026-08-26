#!/usr/bin/env python3
"""Phase 11 regression tests: (7) watertightness after component insertion,
(8) self-intersection after component insertion.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_component_insertion_mesh_validity.py

FIXTURE: a hand-built descriptor (not a randomized photo fixture -- a
sweep of random silhouettes turned out not to reliably reproduce a
disconnected strap+handle scenario worth checking, since most trials
never produce one) whose "front" mask has the same V-notch-with-a-central-
arch shape confirmed on the real backpack (two strap blocks with a gap,
narrowing to a point at the very top): this deterministically produces two
disconnected strap islands via the real compute_occupancy path, plus a
synthetic (but realistic, evidence-shaped) handle estimate and a zipper
surface feature -- so carve_hull.carve() actually inserts all three kinds
of Phase 9/10/11 component in one run, and this test checks the COMBINED
result against the real triangle-triangle ground truth
(diagnose_self_intersection.py), the same check commit 968eba1 established.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from carve_hull import carve  # noqa: E402
from repair_mesh import repair  # noqa: E402
from validate_mesh import validate  # noqa: E402
from diagnose_self_intersection import diagnose  # noqa: E402
from _shared import pack_bits  # noqa: E402

RESOLUTION = 24
MASK_SIZE = 24


def _mask_rows(rows_bits: list[list[bool]]) -> list[str]:
    return ["".join("1" if v else "0" for v in row) for row in rows_bits]


def front_mask_with_notch() -> list[str]:
    """Row 0 = top of the object (see _sample_mask/row_flip). Two strap
    blocks (cols 3-9 and 15-21) with a thin central arch between them (the
    handle) at rows 0-3, then a BLANK gap at rows 4-5 before the solid main
    body starts at row 6 -- since "side"/"top" are fully permissive in this
    fixture, the front mask alone extrudes straight through z, so this
    blank gap is what actually disconnects the straps from the body in 3D
    (matching the real backpack's own ~3-voxel gap), not just a 2D notch
    that stays vertically contiguous with the body below it."""
    rows: list[list[bool]] = []
    for y in range(MASK_SIZE):
        row = [False] * MASK_SIZE
        if y < 4:
            for x in range(3, 10):
                row[x] = True
            for x in range(15, 22):
                row[x] = True
            centre = 12
            half = max(0, int((y / 4) * 2))
            for x in range(centre - half, centre + half + 1):
                if 0 <= x < MASK_SIZE:
                    row[x] = True
        elif y < 6:
            pass  # the gap: genuinely blank, disconnecting straps from the body below
        else:
            for x in range(2, MASK_SIZE - 2):
                row[x] = True
        rows.append(row)
    return _mask_rows(rows)


def solid_mask() -> list[str]:
    rows = [[2 <= x < MASK_SIZE - 2 for x in range(MASK_SIZE)] for _ in range(MASK_SIZE)]
    return _mask_rows(rows)


def build_descriptor() -> dict:
    return {
        "projection": "orthographic",
        "boundsSpace": "component-local",
        "bounds": {"min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]},
        "resolution": RESOLUTION,
        "triangleBudget": RESOLUTION**3 * 12,
        "views": [
            {"axis": "front", "confidence": 0.9, "mask": front_mask_with_notch()},
            {"axis": "side", "confidence": 0.9, "mask": solid_mask()},
            {"axis": "top", "confidence": 0.9, "mask": solid_mask()},
        ],
    }


def _silhouette_record(mask_rows: list[str]) -> dict:
    bits = [c == "1" for row in mask_rows for c in row]
    return {
        "slot": "front",
        "sourceWidth": MASK_SIZE, "sourceHeight": MASK_SIZE, "foregroundCoverage": 0.5,
        "bbox": {"x": 0, "y": 0, "width": MASK_SIZE, "height": MASK_SIZE},
        "bboxNormalized": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "centroidNormalized": {"x": 0.5, "y": 0.5}, "aspectRatio": 1.0,
        "grid": {"width": MASK_SIZE, "height": MASK_SIZE, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
        "warnings": [],
    }


def build_full_pipeline_mesh() -> tuple[dict, int, dict]:
    descriptor = build_descriptor()
    front_record = _silhouette_record(front_mask_with_notch())
    top_record = _silhouette_record(solid_mask())  # no independent handle evidence here -- front alone is enough to test with
    silhouette_records_by_slot = {"front": front_record, "back": front_record, "top": top_record}

    # a zipper feature on the front panel, confident enough to be applied
    # as geometry -- exercises Phase 10's displacement alongside Phase 9's
    # strap bridging and Phase 11's handle in the same run.
    surface_features_by_slot = {
        "front": {
            "features": [
                {
                    "type": "vertical-line", "classification": "zipper", "confidence": 0.9,
                    "geometryEligible": True, "points": [[0.3, 0.3], [0.3, 0.9]],
                }
            ]
        }
    }

    result = carve(descriptor, surface_features_by_slot, silhouette_records_by_slot)
    repaired = repair({"vertices": result["vertices"], "indices": result["indices"]})
    return repaired, RESOLUTION, result


def main() -> int:
    try:
        mesh, resolution, carve_summary = build_full_pipeline_mesh()
        components = [c for c in carve_summary.get("components", []) if c.get("geometricRepresentation") == "voxel-bridge"]
        print(f"  fixture produced {len(components)} inserted component(s): {[c['label'] for c in components]}")
        assert len(components) >= 2, f"expected at least the two bridged straps to be inserted: {carve_summary.get('components')}"

        result = validate(mesh, resolution=resolution)
        assert result["watertight"], f"expected watertight mesh after component insertion: {result}"
        assert result["boundaryEdges"] == 0, f"expected 0 boundary edges after component insertion: {result}"
        assert result["nonManifoldEdges"] == 0, f"expected 0 non-manifold edges after component insertion: {result}"
        print(f"  [confirmed] watertightness after component insertion: boundary=0, nonManifold=0 "
              f"({result['triangleCount']} triangles)")

        assert not result["selfIntersecting"], f"expected 0 real self-intersections after component insertion: {result}"
        assert result["intersectingPairCount"] == 0

        # independently re-run the ground-truth pairwise test directly (not
        # just the pipeline's own validate_mesh.py wrapper), matching how
        # commit 968eba1 was itself verified.
        diag = diagnose(mesh, voxel_size=None)
        assert diag["intersectingPairCount"] == 0, f"expected 0 real intersecting triangle pairs: {diag}"
        print(f"  [confirmed] self-intersection after component insertion: 0 real intersecting pairs "
              f"(ground-truth check, {diag['candidatePairsChecked']} candidates examined)")

        print("PASS: component insertion mesh validity test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
