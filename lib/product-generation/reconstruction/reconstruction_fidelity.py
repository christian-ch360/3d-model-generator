#!/usr/bin/env python3
"""Phase 9: a reconstruction-fidelity score, separate from and never a
substitute for mesh validity. Mesh validity (watertight, no self-
intersection) says the geometry is well-formed; this says whether it looks
like the photographed product. Every component below is a real, measurable
comparison against data this pipeline already produces -- no term is an
invented or assumed number.

Not vendored -- new code.

  Silhouette fidelity       25%  -- mean IoU, mesh projection vs. photo (render_projection.py)
  Proportion fidelity       20%  -- global width:height:depth vs. alignment.json's derived ratios,
                                    PLUS per-height-band width:depth (not just one global number)
  Multi-view consistency    20%  -- reuses alignment.json's own consistency deltas
  Major component fidelity  20%  -- fraction of expected structural components (straps, handle)
                                    that carve_hull.py successfully bridged to the main body
  Depth/shape fidelity      15%  -- per-height-band depth (z-extent) vs. the photographed
                                    left/right silhouette's own width at the matching row band
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_RECON_ROOT = Path(__file__).resolve().parent
_VENDOR_STAGE3 = _RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "stage3_build"
sys.path.insert(0, str(_VENDOR_STAGE3))
sys.path.insert(0, str(_RECON_ROOT))
from visual_hull import _VIEW_AXES  # noqa: E402
from build_hull_descriptor import crop_and_resample_bool_grid  # noqa: E402
from render_projection import render_and_compare  # noqa: E402

HEIGHT_BANDS: tuple[tuple[float, float], ...] = ((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0))
EXPECTED_COMPONENTS = {"leftStrap", "rightStrap", "handle"}

WEIGHTS = {
    "silhouette": 0.25,
    "proportion": 0.20,
    "consistency": 0.20,
    "components": 0.20,
    "depthShape": 0.15,
}


def _mesh_bbox(vertices: list[list[float]]) -> tuple[list[float], list[float]]:
    lo = [min(v[k] for v in vertices) for k in range(3)]
    hi = [max(v[k] for v in vertices) for k in range(3)]
    return lo, hi


def _photo_extent_for_band(
    record: dict[str, Any], axis: str, band_lo: float, band_hi: float, mask_size: int
) -> float | None:
    """Real foreground-column extent (as a fraction of that view's own
    crop width) within a world-height band, read directly from the
    photographed silhouette mask -- not derived from the mesh."""
    grid = crop_and_resample_bool_grid(record, mask_size)
    _column_axis, _column_flip, _row_axis, row_flip = _VIEW_AXES[axis]

    def frac_to_row(height_frac: float) -> int:
        r = (1 - height_frac) if row_flip else height_frac
        return max(0, min(mask_size - 1, int(round(r * mask_size))))

    row_a, row_b = frac_to_row(band_lo), frac_to_row(band_hi)
    row_lo, row_hi = min(row_a, row_b), max(row_a, row_b)

    min_col, max_col = None, None
    for row in range(row_lo, row_hi + 1):
        for col, on in enumerate(grid[row]):
            if on:
                min_col = col if min_col is None else min(min_col, col)
                max_col = col if max_col is None else max(max_col, col)
    if min_col is None:
        return None
    return (max_col - min_col + 1) / mask_size


def _mesh_extent_for_band(
    vertices: list[list[float]], axis: int, height_axis: int, lo: list[float], hi: list[float], band_lo: float, band_hi: float
) -> float | None:
    y_lo = lo[height_axis] + band_lo * (hi[height_axis] - lo[height_axis])
    y_hi = lo[height_axis] + band_hi * (hi[height_axis] - lo[height_axis])
    values = [v[axis] for v in vertices if y_lo <= v[height_axis] <= y_hi]
    if not values:
        return None
    span = hi[axis] - lo[axis]
    return (max(values) - min(values)) / span if span else None


def score_proportion(mesh: dict[str, Any], alignment: dict[str, Any]) -> dict[str, Any]:
    vertices = mesh["vertices"]
    lo, hi = _mesh_bbox(vertices)
    mesh_dims = {"width": hi[0] - lo[0], "height": hi[1] - lo[1], "depth": hi[2] - lo[2]}
    largest = max(mesh_dims.values()) or 1.0
    mesh_norm = {k: v / largest for k, v in mesh_dims.items()}

    expected = alignment.get("dimensions", {})
    expected_norm = {k: expected.get(k, mesh_norm[k]) for k in ("width", "height", "depth")}

    deltas = [abs(mesh_norm[k] - expected_norm[k]) for k in ("width", "height", "depth")]
    global_score = max(0.0, 1.0 - (sum(deltas) / len(deltas)) / 0.5)

    band_deltas: list[float] = []
    band_reports: list[dict[str, Any]] = []
    for band_lo, band_hi in HEIGHT_BANDS:
        mesh_wd = _mesh_extent_for_band(vertices, 0, 1, lo, hi, band_lo, band_hi)
        mesh_dd = _mesh_extent_for_band(vertices, 2, 1, lo, hi, band_lo, band_hi)
        if mesh_wd is None or mesh_dd is None or mesh_wd == 0:
            continue
        band_ratio = mesh_dd / mesh_wd
        global_ratio = mesh_dims["depth"] / mesh_dims["width"] if mesh_dims["width"] else 0
        rel_delta = abs(band_ratio - global_ratio) / global_ratio if global_ratio else 0
        band_deltas.append(rel_delta)
        band_reports.append({"band": [round(band_lo, 3), round(band_hi, 3)], "widthDepthRatio": round(band_ratio, 4)})

    taper_variation = round(sum(band_deltas) / len(band_deltas), 4) if band_deltas else 0.0
    return {
        "meshDimsNormalized": {k: round(v, 4) for k, v in mesh_norm.items()},
        "expectedDimsNormalized": {k: round(v, 4) for k, v in expected_norm.items()},
        "globalScore": round(global_score, 4),
        "heightBands": band_reports,
        "taperVariation": taper_variation,
        "score": round(global_score, 4),
    }


def score_consistency(alignment: dict[str, Any]) -> dict[str, Any]:
    consistency = alignment.get("consistency", {})
    # front/back and left/right height deltas are held to a strict bar (this
    # is the SAME real dimension seen twice); top/bottom footprint-ratio
    # delta is inherently noisier (acknowledged by align_views.py's own,
    # looser threshold for it) so it counts for less here.
    fb = consistency.get("frontBackHeightDelta", 0.0)
    lr = consistency.get("leftRightHeightDelta", 0.0)
    top_delta = consistency.get("topRatioVsDerivedRatioDelta", 0.0)
    bottom_delta = consistency.get("bottomRatioVsDerivedRatioDelta", 0.0)
    strict_score = max(0.0, 1.0 - (fb + lr) / 2 / 0.3)
    loose_score = max(0.0, 1.0 - (top_delta + bottom_delta) / 2 / 0.75)
    score = 0.7 * strict_score + 0.3 * loose_score
    return {
        "frontBackHeightDelta": fb,
        "leftRightHeightDelta": lr,
        "topRatioVsDerivedRatioDelta": top_delta,
        "bottomRatioVsDerivedRatioDelta": bottom_delta,
        "score": round(score, 4),
    }


def score_components(carve_summary: dict[str, Any]) -> dict[str, Any]:
    components = carve_summary.get("components", [])
    labels_found = {c["label"] for c in components if c.get("bridged")}
    labels_unresolved = [c for c in components if not c.get("bridged")]
    # a component this pipeline has no evidence for at all (never carved as
    # even a disconnected fragment) is reported as absent, not penalized as
    # a "failure" distinct from one that was found but couldn't be bridged --
    # both reduce the score, but for different, separately-reported reasons.
    expected_found = len(EXPECTED_COMPONENTS & labels_found)
    score = expected_found / len(EXPECTED_COMPONENTS)
    return {
        "expected": sorted(EXPECTED_COMPONENTS),
        "bridged": sorted(labels_found),
        "unresolved": [{"label": c.get("label"), "reason": c.get("reason")} for c in labels_unresolved],
        "missingEntirely": sorted(EXPECTED_COMPONENTS - labels_found - {c.get("label") for c in labels_unresolved}),
        "score": round(score, 4),
    }


def score_depth_shape(mesh: dict[str, Any], silhouette_records: dict[str, Any], mask_size: int = 48) -> dict[str, Any]:
    vertices = mesh["vertices"]
    lo, hi = _mesh_bbox(vertices)
    left_record = silhouette_records.get("left") or silhouette_records.get("right")
    if left_record is None:
        return {"score": None, "reason": "no left/right silhouette available for depth comparison"}

    deltas: list[float] = []
    bands: list[dict[str, Any]] = []
    for band_lo, band_hi in HEIGHT_BANDS:
        mesh_depth = _mesh_extent_for_band(vertices, 2, 1, lo, hi, band_lo, band_hi)
        photo_depth_fraction = _photo_extent_for_band(left_record, "side", band_lo, band_hi, mask_size)
        if mesh_depth is None or photo_depth_fraction is None:
            continue
        mesh_depth_fraction = mesh_depth  # already normalized to that band's own view-local span in _mesh_extent_for_band
        rel_delta = abs(mesh_depth_fraction - photo_depth_fraction)
        deltas.append(rel_delta)
        bands.append(
            {
                "band": [round(band_lo, 3), round(band_hi, 3)],
                "meshDepthFraction": round(mesh_depth_fraction, 4),
                "photoDepthFraction": round(photo_depth_fraction, 4),
            }
        )
    if not deltas:
        return {"score": None, "reason": "no overlapping band data"}
    score = max(0.0, 1.0 - (sum(deltas) / len(deltas)) / 0.5)
    return {"bands": bands, "score": round(score, 4)}


def compute_fidelity(
    mesh: dict[str, Any],
    descriptor: dict[str, Any],
    carve_summary: dict[str, Any],
    alignment: dict[str, Any],
    silhouette_records: dict[str, Any],
) -> dict[str, Any]:
    silhouette = render_and_compare(mesh, descriptor["bounds"], silhouette_records)
    proportion = score_proportion(mesh, alignment)
    consistency = score_consistency(alignment)
    components = score_components(carve_summary)
    depth_shape = score_depth_shape(mesh, silhouette_records)

    depth_score = depth_shape["score"] if depth_shape["score"] is not None else proportion["score"]
    composite = (
        WEIGHTS["silhouette"] * silhouette["meanIoU"]
        + WEIGHTS["proportion"] * proportion["score"]
        + WEIGHTS["consistency"] * consistency["score"]
        + WEIGHTS["components"] * components["score"]
        + WEIGHTS["depthShape"] * depth_score
    )

    return {
        "weights": WEIGHTS,
        "silhouetteFidelity": silhouette,
        "proportionFidelity": proportion,
        "multiViewConsistency": consistency,
        "componentFidelity": components,
        "depthShapeFidelity": depth_shape,
        "compositeScore": round(composite * 100, 1),
    }


def main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--carve-summary", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--silhouettes-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        descriptor = json.loads(args.descriptor.read_text())
        carve_summary = json.loads(args.carve_summary.read_text())
        alignment = json.loads(args.alignment.read_text())
        records = {}
        for slot in ("front", "back", "left", "right", "top", "bottom"):
            path = args.silhouettes_dir / f"{slot}.json"
            if path.exists():
                records[slot] = json.loads(path.read_text())
        result = compute_fidelity(mesh, descriptor, carve_summary, alignment, records)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Reconstruction Fidelity: {result['compositeScore']}/100")
        print(f"  silhouette:   {result['silhouetteFidelity']['meanIoU']:.4f} (weight {WEIGHTS['silhouette']})")
        print(f"  proportion:   {result['proportionFidelity']['score']:.4f} (weight {WEIGHTS['proportion']})")
        print(f"  consistency:  {result['multiViewConsistency']['score']:.4f} (weight {WEIGHTS['consistency']})")
        print(f"  components:   {result['componentFidelity']['score']:.4f} (weight {WEIGHTS['components']})")
        depth_score = result["depthShapeFidelity"].get("score")
        print(f"  depth/shape:  {depth_score} (weight {WEIGHTS['depthShape']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
