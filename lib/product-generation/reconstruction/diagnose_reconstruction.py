#!/usr/bin/env python3
"""Phase 12: the automated reconstruction diagnostic (Task 10) and the
visual comparison artifact (Task 11) -- the "central feature" of Phase 12:
render the mesh from the six reference viewpoints, compare against the
actual photographed silhouettes, and report WHERE the reconstruction
differs, not just whether it does.

Not vendored -- new code. Orchestrates existing pipeline pieces
(render_projection.py's per-view IoU/regional-error/diff-masks,
reconstruction_fidelity.py's handle/strap/front-structure scores) rather
than re-implementing any of them.

CAMERA-VS-GEOMETRY (Task 9): left/right/top/bottom are NOT true orthographic
photographs of this product (confirmed in Phase 9 by opening them directly
-- they are 3/4-perspective and angled catalog shots), so a high per-view
error there is expected to partly reflect that framing mismatch, not
necessarily wrong geometry. front/back are close to straight-on, so error
there is the more trustworthy geometry signal. This module tags each view
accordingly rather than silently blending camera error into a geometry
verdict, or distorting the mesh to compensate for a camera assumption that
was never verified.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_RECON_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_RECON_ROOT))
from render_projection import render_and_compare  # noqa: E402
from reconstruction_fidelity import compute_fidelity  # noqa: E402

# Task 9: which views this pipeline has independent photographic evidence
# are NOT true orthographic (established in Phase 9 by directly inspecting
# the reference photos) -- not a per-product assumption, a property of how
# ordinary catalog photography is shot (front/back straight-on, side/top/
# bottom often angled for the shot).
CAMERA_UNCERTAIN_VIEWS = {"left", "right", "top", "bottom"}


def _region_priority_label(region: str) -> str:
    return {
        "top": "top region",
        "upper-body": "upper-body shape",
        "middle-body": "middle-body shape",
        "lower-body": "lower-body shape",
        "left-half": "left-side shape",
        "right-half": "right-side shape",
        "centerline": "centerline symmetry",
    }.get(region, region)


def diagnose(
    mesh: dict[str, Any],
    descriptor: dict[str, Any],
    carve_summary: dict[str, Any],
    alignment: dict[str, Any],
    silhouette_records: dict[str, Any],
    mask_size: int = 48,
) -> dict[str, Any]:
    """The full Task 10 report: per-view IoU + regional error + camera-
    uncertainty tag, handle/strap/front-structure fidelity (reused from
    reconstruction_fidelity.py, not recomputed), and a ranked top-priority
    list of the largest discrepancies."""
    projection = render_and_compare(mesh, descriptor["bounds"], silhouette_records, mask_size, include_masks=True)
    fidelity = compute_fidelity(mesh, descriptor, carve_summary, alignment, silhouette_records)

    per_view_report: dict[str, Any] = {}
    priority_candidates: list[tuple[float, str]] = []
    for slot, entry in projection["perView"].items():
        camera_uncertain = slot in CAMERA_UNCERTAIN_VIEWS
        excess_frac = sum(sum(row) for row in entry["masks"]["excess"]) / (mask_size * mask_size)
        missing_frac = sum(sum(row) for row in entry["masks"]["missing"]) / (mask_size * mask_size)
        per_view_report[slot] = {
            "silhouetteIoU": entry["iou"],
            "excessGeometryFraction": round(excess_frac, 4),
            "missingGeometryFraction": round(missing_frac, 4),
            "regionalError": entry["regionalError"],
            "cameraUncertain": camera_uncertain,
            "note": (
                "left/right/top/bottom are 3/4-perspective or angled catalog photos, not true orthographic "
                "views (confirmed in Phase 9) -- error here partly reflects that framing mismatch, not only "
                "reconstruction geometry"
                if camera_uncertain
                else "front/back are close to straight-on photography -- error here is a more trustworthy "
                "geometry signal"
            ),
        }
        # only front/back's regional errors feed the priority ranking --
        # exactly the Task 9 separation of camera error from geometry error.
        if not camera_uncertain:
            for region, err in entry["regionalError"].items():
                priority_candidates.append((err, f"{slot} {_region_priority_label(region)}"))

    priority_candidates.sort(key=lambda x: x[0], reverse=True)
    top_priority = [f"{label} (error {err*100:.1f}%)" for err, label in priority_candidates[:5]]

    return {
        "perView": per_view_report,
        "meanIoU": projection["meanIoU"],
        "handleRecovery": fidelity["handleRecovery"],
        "strapRecovery": fidelity["strapRecovery"],
        "frontStructureRecovery": fidelity["frontStructureRecovery"],
        "componentRecovery": fidelity["componentRecovery"],
        "compositeScore": fidelity["compositeScore"],
        "topPriority": top_priority,
        "_projectionMasks": projection["perView"],  # carries the mask grids through for artifact rendering; not part of the printed report
    }


def format_report(diagnostic: dict[str, Any], product_name: str = "RECONSTRUCTION") -> str:
    lines = [f"{product_name} DIAGNOSTIC", ""]
    for slot in ("front", "back", "left", "right", "top", "bottom"):
        v = diagnostic["perView"].get(slot)
        if v is None:
            continue
        lines.append(slot.upper() + (" (camera-uncertain view)" if v["cameraUncertain"] else ""))
        lines.append(f"  silhouette IoU: {v['silhouetteIoU']}")
        lines.append(f"  excess geometry: {v['excessGeometryFraction']*100:.1f}%")
        lines.append(f"  missing geometry: {v['missingGeometryFraction']*100:.1f}%")
        for region, err in v["regionalError"].items():
            lines.append(f"  {region} error: {err*100:.1f}%")
        lines.append("")
    lines.append(f"handle recovery: {diagnostic['handleRecovery']['score']}")
    lines.append(f"strap recovery: {diagnostic['strapRecovery']['score']}")
    lines.append(f"front-structure recovery: {diagnostic['frontStructureRecovery']['score']}")
    lines.append(f"component recovery: {diagnostic['componentRecovery']['score']}")
    lines.append(f"composite score (secondary): {diagnostic['compositeScore']}")
    lines.append("")
    lines.append("TOP PRIORITY:")
    for i, item in enumerate(diagnostic["topPriority"], 1):
        lines.append(f"{i}. {item}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    import argparse
    import json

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
        result = diagnose(mesh, descriptor, carve_summary, alignment, records)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    printable = {k: v for k, v in result.items() if not k.startswith("_")}
    if args.out:
        args.out.write_text(json.dumps(printable, indent=2))
    if args.json:
        print(json.dumps(printable, indent=2))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
