#!/usr/bin/env python3
"""Phase 3 of the deterministic multi-view reconstruction pipeline: view
alignment and dimension estimation.

Not vendored -- new code, operating purely on the Phase 2 silhouette
records (extract_silhouette.py) already on disk. No image decoding happens
here at all.

THE CORE ASSUMPTION (stated explicitly because everything below follows
from it): the four required photos are framed like ordinary product
photography -- front/back/left/right, each roughly straight-on and
centered, with no in-frame ruler or other absolute scale reference. That
means:

  - Absolute physical size is unrecoverable. Only *relative* dimensions
    (width : height : depth) come out of this, same "relative" units
    convention the legacy hand-authored ObjectSculptSpec used.
  - front, back, left, and right all frame the object's real height --
    if the four photos were shot at different distances/zoom, their
    silhouette heights (as a fraction of image height) will disagree
    proportionally, and that disagreement is exactly the signal used to
    correct for it (see `scale` below). It cannot correct for anything
    else (tilted camera, off-center subject, actual non-cuboid geometry
    that makes "height" ambiguous, ...).
  - top/bottom (when provided) cannot be scale-corrected against the
    others at all -- a top-down shot shares no axis with a side view's
    height. It is used only as an independent cross-check on the
    width:depth *ratio*, never to adjust the absolute numbers.

Method:
  1. referenceHeight = mean of front/back/left/right's normalized bbox
     height. This is the common "ruler" every side view is rescaled to.
  2. Each side view gets scale = referenceHeight / thatView.bboxHeight --
     how much to blow that view's measurements up or down to match the
     reference framing.
  3. width  = mean(front.bboxWidth * front.scale, back.bboxWidth * back.scale)
     depth  = mean(left.bboxWidth  * left.scale,  right.bboxWidth * right.scale)
     height = referenceHeight (by construction, every scaled view agrees on it)
  4. Final width/height/depth are reported both raw and normalized so the
     largest of the three is 1.0.
  5. Disagreements that matter are surfaced as warnings, not hidden:
     front vs back height, left vs right height, and (if top/bottom given)
     the top view's own width:depth ratio vs the one derived in step 3.

TWO DIFFERENT WARNING THRESHOLDS, AND WHY: front-vs-back and left-vs-right
height checks compare the SAME real dimension (the object's height) as
seen by two different views of a photo shoot that's supposed to be
consistently framed -- a strong assumption that should hold tightly, so
it's held to a strict threshold. The top/bottom ratio check is a
structurally different, inherently noisier comparison: it compares the
top (or bottom) SURFACE's own outline against a footprint DERIVED from
the front/left/right/back views' mid-body cross-section -- for anything
that isn't a plain rectangular box, those two are legitimately different
shapes, not just the same shape measured twice. Confirmed directly: a
synthetic test with a rectangular body and a rounded/tapered top (no
photography imperfection at all -- pixel-perfect orthographic renders)
produced a 34% ratio disagreement from geometry alone, in the same range
real product photography of an actual (non-cuboid) bag produced. Real
top-down photography adds its own noise on top of that (a phone held
above an object is a perspective projection, not a true orthographic one,
so off-center or non-level framing distorts the apparent ratio further).
The footprint threshold is set higher than the height-consistency
threshold for exactly this reason -- not to silence the warning, but
because a lower bar would fire on ordinary, non-cuboid product shapes
that have nothing wrong with them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import relative_delta  # noqa: E402
from depth_calibration import calibrate_depth  # noqa: E402

HEIGHT_CONSISTENCY_WARNING_THRESHOLD = 0.15  # relative difference; front-vs-back, left-vs-right (see docstring)
FOOTPRINT_RATIO_WARNING_THRESHOLD = 0.35  # relative difference; top/bottom ratio vs derived ratio (see docstring)


def load_silhouette(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def align(records: dict[str, dict[str, Any]], depth_calibration_mode: str = "auto") -> dict[str, Any]:
    """`records` maps slot -> parsed silhouette JSON (extract_silhouette.py
    output) for whichever of front/back/left/right/top/bottom were provided.
    front, back, left, right are required keys; top/bottom are optional.

    `depth_calibration_mode` (Phase 19): "auto" (default), "legacy", "top",
    or "top_bottom" -- see depth_calibration.calibrate_depth for the full
    hierarchy. "auto" only overrides the legacy front/back-vs-left/right
    depth derivation when top/bottom (or, absent both, voxel-occupancy)
    evidence actually supports a different value AND that value survives a
    sanity check against the voxel-occupancy footprint -- a generation with
    no top/bottom views reproduces the pre-Phase-19 legacy result exactly,
    unaffected by this parameter."""
    warnings: list[str] = []

    side_heights = {
        slot: records[slot]["bboxNormalized"]["height"] for slot in ("front", "back", "left", "right")
    }
    reference_height = sum(side_heights.values()) / len(side_heights)

    per_view: dict[str, dict[str, Any]] = {}
    for slot, h in side_heights.items():
        scale = reference_height / h if h > 0 else 1.0
        bbox = records[slot]["bboxNormalized"]
        centroid = records[slot]["centroidNormalized"]
        per_view[slot] = {
            "scale": round(scale, 4),
            "correctedWidth": round(bbox["width"] * scale, 4),
            "correctedHeight": round(bbox["height"] * scale, 4),
            # How far this view's silhouette centroid sits from the image
            # center, in the shared (scale-corrected) unit system -- Phase 4
            # uses this to place each view's contribution relative to a
            # common object-center origin rather than assuming perfect
            # centering.
            "centerOffset": {
                "x": round((centroid["x"] - 0.5) * scale, 4),
                "y": round((centroid["y"] - 0.5) * scale, 4),
            },
        }

    front_back_delta = relative_delta(side_heights["front"], side_heights["back"])
    left_right_delta = relative_delta(side_heights["left"], side_heights["right"])
    if front_back_delta > HEIGHT_CONSISTENCY_WARNING_THRESHOLD:
        warnings.append(
            f"front and back views disagree on the object's height by {front_back_delta:.0%} "
            "(as a fraction of each photo's own frame) -- the shots may not be framed consistently."
        )
    if left_right_delta > HEIGHT_CONSISTENCY_WARNING_THRESHOLD:
        warnings.append(
            f"left and right views disagree on the object's height by {left_right_delta:.0%} "
            "(as a fraction of each photo's own frame) -- the shots may not be framed consistently."
        )

    width_raw = (per_view["front"]["correctedWidth"] + per_view["back"]["correctedWidth"]) / 2
    depth_raw_legacy = (per_view["left"]["correctedWidth"] + per_view["right"]["correctedWidth"]) / 2
    height_raw = reference_height

    consistency: dict[str, float] = {
        "frontBackHeightDelta": round(front_back_delta, 4),
        "leftRightHeightDelta": round(left_right_delta, 4),
    }

    for slot in ("top", "bottom"):
        if slot not in records:
            continue
        top_bbox = records[slot]["bboxNormalized"]
        # A top/bottom shot has no shared axis with the height reference, so
        # it is never scale-corrected into width_raw/depth_raw_legacy -- only
        # its own internal width:depth ratio is comparable to anything else.
        # This warning is deliberately computed against the LEGACY derived
        # ratio, not the Phase 19-calibrated one below -- it exists
        # specifically to diagnose the legacy method's own disagreement with
        # top/bottom, which is exactly the disagreement Phase 18 found and
        # Phase 19 now acts on (see depth_calibration.py).
        top_ratio = top_bbox["width"] / max(top_bbox["height"], 1e-9)
        derived_ratio_legacy = width_raw / max(depth_raw_legacy, 1e-9)
        ratio_delta = relative_delta(top_ratio, derived_ratio_legacy)
        per_view[slot] = {"widthDepthRatio": round(top_ratio, 4)}
        consistency[f"{slot}RatioVsDerivedRatioDelta"] = round(ratio_delta, 4)
        if ratio_delta > FOOTPRINT_RATIO_WARNING_THRESHOLD:
            warnings.append(
                f"the {slot} view's width:depth ratio disagrees with the ratio derived from front/left/right/back "
                f"by {ratio_delta:.0%}. For a non-cuboid object this can reflect real shape variation between the "
                f"{slot} surface and the body's mid-height cross-section (a tapered or rounded top/bottom will "
                "naturally disagree with the main body's footprint) rather than inconsistent photography -- treat "
                "the estimated footprint shape as an approximation, not a defect to fix."
            )

    # Phase 19: calibrate depth from the strongest available evidence
    # (top/bottom footprint > voxel occupancy > legacy), sanity-checked
    # against voxel occupancy before being trusted -- see that module's
    # docstring for the full hierarchy and why each tier is ordered as it is.
    depth_raw, depth_calibration = calibrate_depth(records, width_raw, depth_raw_legacy, mode=depth_calibration_mode)
    depth_calibration["legacyDepthRaw"] = round(depth_raw_legacy, 4)

    largest = max(width_raw, height_raw, depth_raw, 1e-9)

    return {
        "referenceHeightNormalized": round(reference_height, 4),
        "perView": per_view,
        "dimensions": {
            "widthRaw": round(width_raw, 4),
            "heightRaw": round(height_raw, 4),
            "depthRaw": round(depth_raw, 4),
            "width": round(width_raw / largest, 4),
            "height": round(height_raw / largest, 4),
            "depth": round(depth_raw / largest, 4),
            "units": "relative",
        },
        "consistency": consistency,
        "depthCalibration": depth_calibration,
        "warnings": warnings,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--back", type=Path, required=True)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--top", type=Path, default=None)
    parser.add_argument("--bottom", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--depth-calibration-mode", type=str, default="auto",
        choices=["auto", "legacy", "top", "top_bottom"],
        help="Phase 19: 'auto' (default) calibrates depth from top/bottom footprint evidence when available and "
             "sanity-checked against voxel occupancy, falling back to the legacy front/back-vs-left/right "
             "derivation otherwise; 'legacy' always reproduces the pre-Phase-19 behavior exactly; 'top'/'top_bottom' "
             "force a specific evidence tier (still voxel-sanity-checked) for the A/B experiment.",
    )
    args = parser.parse_args(argv)

    try:
        records: dict[str, dict[str, Any]] = {
            "front": load_silhouette(args.front),
            "back": load_silhouette(args.back),
            "left": load_silhouette(args.left),
            "right": load_silhouette(args.right),
        }
        if args.top:
            records["top"] = load_silhouette(args.top)
        if args.bottom:
            records["bottom"] = load_silhouette(args.bottom)
        result = align(records, depth_calibration_mode=args.depth_calibration_mode)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    if args.json:
        print(json.dumps(result, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
