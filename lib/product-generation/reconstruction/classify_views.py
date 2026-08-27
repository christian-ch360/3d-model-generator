#!/usr/bin/env python3
"""Phase 22B/23: automatic view classification, replacing manual front/
back/left/right/top/bottom slot assignment in the customer-facing product.

PRODUCT CONTEXT: the customer-facing /generate page never asks the user to
label a photo. The user uploads a set of photos in any order; this module
assigns each one to the canonical slot the rest of the (unchanged)
reconstruction pipeline still requires internally -- align_views.py,
build_hull_descriptor.py, and carve_hull.py all still operate on named
front/back/left/right/top/bottom slots, exactly as before Phase 22B.
Nothing about the geometry pipeline changed; only WHO decides the slot
label changed (the backend, not the user).

PHASE 23: Phase 22B's own classifier fell back to UPLOAD ORDER for two
decisions that both matter for correctness, and this phase replaces both
with real, already-existing evidence, reusing production functions rather
than inventing new CV infrastructure:

1. TOP vs BOTTOM (matters: a bag's straps/handle attach near the opening,
   not the base -- assigning this backwards would attach reconstructed
   straps to what should be the bottom). `detect_structural_protrusions.
   detect_protrusions()` (Phase 11, already used in production for the
   real top/bottom photos) is run on each "flat"-bucket candidate; the one
   with MORE detected strap/handle evidence is called "top". This is a
   DIRECTLY MEASURED count (number of straps + presence of a handle), not
   an invented confidence -- verified on the real fixture: top scores
   2 straps + 1 handle = 3; bottom scores 0. A tie (including 0-0, e.g. a
   product with no straps at all) discloses ambiguity and falls back to
   upload order, exactly as before.

2. WHICH TWO OF FOUR "standing" photos are genuinely OPPOSITE each other
   (front+back) vs ORTHOGONAL (front+left) -- matters because the visual-
   hull carve needs the two axis-pairs to actually be opposing views of
   the SAME faces, not an arbitrary grouping. Reuses build_hull_descriptor.
   fuse_opposing() AS-IS: a genuine opposing pair fuses at a much higher
   IoU (after its own already-existing best-of-4-transform search) than a
   genuine orthogonal pair, because Phase 9/16/18 already established that
   front/back masks of a real product are close mirror images while
   orthogonal views of a non-square object generally are not. All 3 ways
   to partition 4 photos into 2 pairs are scored (sum of both pairs' best-
   achievable IoU, DIRECTLY MEASURED, not invented); the partition with the
   highest total wins. Verified on the real fixture: the correct partition
   (front-back, left-right) scores 1.7253 total IoU, decisively ahead of
   both incorrect partitions (1.5164, 1.5243) -- a ~13% margin, not a close
   call.

HONEST, STILL-UNRESOLVED LIMITATIONS (documented, not hidden -- see the
Phase 23 final report's "Remaining limitations" section for the full
discussion):
  - WITHIN a correctly-identified opposing pair, which member is called
    "front" vs "back" (or "left" vs "right") has NO effect on reconstruction
    quality (traced in Phase 23 Task 6: build_hull_descriptor.fuse_opposing
    searches all 4 transforms regardless of which one is called "primary",
    and detect_structural_protrusions/correspond_features already treat
    front and back symmetrically) -- so this stays an arbitrary, disclosed,
    upload-order convention, not a bug.
  - WHICH of the two correctly-paired axes is called "front/back" (-> the
    pipeline's "width") vs "left/right" (-> "depth") is NOT resolved by any
    signal this phase investigated and DOES matter for depth_calibration.py
    's own width:depth bookkeeping (a wrong assignment there could invert
    which axis its legacy/top/bottom comparison treats as which). This
    stays an arbitrary, disclosed, upload-order convention (whichever pair
    contains the earliest-uploaded photo is called front/back) -- a real,
    carried-forward limitation for a future phase, not silently resolved
    here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_structural_protrusions import detect_protrusions  # noqa: E402
from build_hull_descriptor import crop_and_resample_bool_grid, fuse_opposing, MASK_SIZE  # noqa: E402
from _shared import relative_delta  # noqa: E402
from depth_calibration import view_footprint, _voxel_footprint_ratio  # noqa: E402

# height:width > this -> "standing" (front/back/left/right candidate);
# <= this -> "flat" (top/bottom candidate). See module docstring for the
# real-fixture measurements this threshold is grounded in. Unchanged from
# Phase 22B.
STANDING_ASPECT_MIN = 1.0

STANDING_SLOT_ORDER: tuple[str, ...] = ("front", "back", "left", "right")
FLAT_SLOT_ORDER: tuple[str, ...] = ("top", "bottom")

# How much total-IoU margin the winning standing-photo partition needs over
# the second-best partition before its result is trusted without disclosing
# ambiguity. A HEURISTIC decision boundary applied to a directly-measured
# quantity (IoU), not itself a statistically derived confidence level --
# see Task 3's category note in the Phase 23 report.
PARTITION_AMBIGUITY_MARGIN = 0.05


def classify_bucket(bbox_normalized: dict[str, float]) -> str:
    width = bbox_normalized["width"]
    height = bbox_normalized["height"]
    ratio = height / max(width, 1e-9)
    return "standing" if ratio > STANDING_ASPECT_MIN else "flat"


def _protrusion_score(record: dict[str, Any]) -> int:
    """A DIRECTLY MEASURED count (not a confidence): number of detected
    strap candidates plus 1 if a handle was also detected, reusing
    detect_structural_protrusions.detect_protrusions() exactly as the
    production pipeline already does for real top/bottom photos."""
    result = detect_protrusions(record)
    return len(result["straps"]) + (1 if result["handle"] is not None else 0)


def _disambiguate_top_bottom(flat: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, Any]]:
    diag: dict[str, Any] = {"method": None, "supportingCues": [], "ambiguous": False}
    if len(flat) == 2:
        scores = [_protrusion_score(p["record"]) for p in flat]
        diag["supportingCues"] = [
            f"photo {flat[0]['photoIndex']}: strap/handle protrusion score {scores[0]}",
            f"photo {flat[1]['photoIndex']}: strap/handle protrusion score {scores[1]}",
        ]
        if scores[0] != scores[1]:
            top_i, bottom_i = (0, 1) if scores[0] > scores[1] else (1, 0)
            diag["method"] = "strap/handle protrusion evidence (detect_protrusions, reused as-is)"
            return {"top": flat[top_i]["photoIndex"], "bottom": flat[bottom_i]["photoIndex"]}, diag
        diag["method"] = "upload order (fallback -- no differentiating protrusion evidence between the two candidates)"
        diag["ambiguous"] = True
        return {"top": flat[0]["photoIndex"], "bottom": flat[1]["photoIndex"]}, diag
    if len(flat) == 1:
        diag["method"] = "only one flat-bucket photo supplied; assigned top by default, no bottom candidate"
        return {"top": flat[0]["photoIndex"]}, diag
    diag["method"] = "no flat-bucket photos supplied"
    return {}, diag


def _choose_axis_labels(
    standing: list[dict[str, Any]],
    fb_indices: tuple[int, int],
    lr_indices: tuple[int, int],
    top_record: dict[str, Any] | None,
) -> tuple[tuple[int, int], tuple[int, int], dict[str, Any]]:
    """Decide which of the two already-correctly-identified opposing pairs
    is "front/back" (feeds the pipeline's "width") vs "left/right"
    ("depth"). No content-based signal resolves this outright (see module
    docstring) -- but when a top-view candidate exists, its OWN directly-
    measured width:depth ratio (view_footprint, independent of any axis
    assignment) is used as a cross-check: the voxel-occupancy probe
    (depth_calibration._voxel_footprint_ratio, reused as-is) is computed
    under BOTH candidate hypotheses, and whichever hypothesis's voxel
    ratio agrees more closely with the top view's own ratio is chosen.

    This is NOT treating voxel occupancy as ground truth (Task 10) -- it
    never independently sets a physical dimension here, only picks between
    two already-validated pairings, cross-checked against genuine,
    independent photographic evidence (the top view's own bbox). Verified
    on the real fixture: the correct hypothesis's voxel ratio (1.15)
    disagrees with the top view's ratio (1.7212) by 33.2%; the incorrect
    (swapped) hypothesis disagrees by 49.5% -- a clear, measured margin,
    not a coin flip.

    Falls back to the disclosed upload-order convention (earliest-uploaded
    pair -> front/back) when no top-view candidate exists to check
    against."""
    diag: dict[str, Any] = {"method": None, "hypotheses": [], "chosenHypothesis": None}

    if top_record is None:
        diag["method"] = "upload order (fallback -- no top/bottom evidence available to cross-check against)"
        pair_a_first = min(standing[fb_indices[0]]["photoIndex"], standing[fb_indices[1]]["photoIndex"])
        pair_b_first = min(standing[lr_indices[0]]["photoIndex"], standing[lr_indices[1]]["photoIndex"])
        if pair_a_first < pair_b_first:
            return fb_indices, lr_indices, diag
        return lr_indices, fb_indices, diag

    top_ratio = view_footprint(top_record)["ratio"]

    def hypothesis_disagreement(fb: tuple[int, int], lr: tuple[int, int]) -> dict[str, Any] | None:
        records = {
            "front": standing[fb[0]]["record"],
            "back": standing[fb[1]]["record"],
            "left": standing[lr[0]]["record"],
            "right": standing[lr[1]]["record"],
        }
        voxel = _voxel_footprint_ratio(records)
        if voxel is None:
            return None
        return {"voxelRatio": voxel["ratio"], "disagreementVsTop": round(relative_delta(voxel["ratio"], top_ratio), 4)}

    hyp_a = hypothesis_disagreement(fb_indices, lr_indices)
    hyp_b = hypothesis_disagreement(lr_indices, fb_indices)

    if hyp_a is None or hyp_b is None:
        diag["method"] = "upload order (fallback -- voxel probe could not be computed for one or both hypotheses)"
        pair_a_first = min(standing[fb_indices[0]]["photoIndex"], standing[fb_indices[1]]["photoIndex"])
        pair_b_first = min(standing[lr_indices[0]]["photoIndex"], standing[lr_indices[1]]["photoIndex"])
        if pair_a_first < pair_b_first:
            return fb_indices, lr_indices, diag
        return lr_indices, fb_indices, diag

    diag["method"] = "voxel-probe cross-check against the top view's own measured width:depth ratio"
    diag["topViewRatio"] = top_ratio
    diag["hypotheses"] = [
        {"frontBackPair": [standing[i]["photoIndex"] for i in fb_indices], **hyp_a},
        {"frontBackPair": [standing[i]["photoIndex"] for i in lr_indices], **hyp_b},
    ]
    if hyp_a["disagreementVsTop"] <= hyp_b["disagreementVsTop"]:
        diag["chosenHypothesis"] = diag["hypotheses"][0]
        return fb_indices, lr_indices, diag
    diag["chosenHypothesis"] = diag["hypotheses"][1]
    return lr_indices, fb_indices, diag


def _disambiguate_standing_pairs(
    standing: list[dict[str, Any]], top_record: dict[str, Any] | None = None, mask_size: int = MASK_SIZE
) -> tuple[dict[str, int], dict[str, Any]]:
    diag: dict[str, Any] = {"method": None, "partitions": [], "chosenPartition": None, "ambiguous": False}
    if len(standing) != 4:
        diag["method"] = (
            f"upload order (fallback -- {len(standing)} standing photo(s) supplied; evidence-based pairing "
            "requires exactly 4 to test all opposing-pair hypotheses)"
        )
        assignment = {slot: p["photoIndex"] for slot, p in zip(STANDING_SLOT_ORDER, standing)}
        return assignment, diag

    grids = [crop_and_resample_bool_grid(p["record"], mask_size) for p in standing]

    def pair_iou(i: int, j: int) -> float:
        _, _, iou_ij = fuse_opposing(grids[i], grids[j])
        _, _, iou_ji = fuse_opposing(grids[j], grids[i])
        return max(iou_ij, iou_ji)

    partitions = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    scored = []
    for (a, b), (c, d) in partitions:
        s_ab, s_cd = pair_iou(a, b), pair_iou(c, d)
        scored.append(
            {
                "pairs": [[standing[a]["photoIndex"], standing[b]["photoIndex"]], [standing[c]["photoIndex"], standing[d]["photoIndex"]]],
                "iou": [round(s_ab, 4), round(s_cd, 4)],
                "total": round(s_ab + s_cd, 4),
                "_indices": [(a, b), (c, d)],
            }
        )
    scored.sort(key=lambda x: x["total"], reverse=True)
    diag["method"] = "opposing-view IoU maximization (build_hull_descriptor.fuse_opposing, reused as-is)"
    diag["partitions"] = [{k: v for k, v in s.items() if k != "_indices"} for s in scored]
    diag["chosenPartition"] = diag["partitions"][0]
    if len(scored) > 1:
        margin = round(scored[0]["total"] - scored[1]["total"], 4)
        diag["marginOverNextBest"] = margin
        diag["ambiguous"] = margin < PARTITION_AMBIGUITY_MARGIN

    (i1, j1), (i2, j2) = scored[0]["_indices"]
    # WHICH pair is "front/back" (width) vs "left/right" (depth): see
    # _choose_axis_labels -- cross-checked against the top view's own
    # measured ratio when available, falling back to the disclosed
    # upload-order convention otherwise.
    fb_pair, lr_pair, axis_label_diag = _choose_axis_labels(standing, (i1, j1), (i2, j2), top_record)
    diag["axisLabeling"] = axis_label_diag

    # WITHIN each pair, earlier-uploaded -> front/left, later -> back/right
    # -- still arbitrary and, per Task 6's analysis, inconsequential to
    # reconstruction quality (see module docstring): fuse_opposing searches
    # all 4 transforms regardless of which member is "primary", and
    # front/back are treated symmetrically downstream.
    fb_sorted = sorted(fb_pair, key=lambda k: standing[k]["photoIndex"])
    lr_sorted = sorted(lr_pair, key=lambda k: standing[k]["photoIndex"])
    assignment = {
        "front": standing[fb_sorted[0]]["photoIndex"],
        "back": standing[fb_sorted[1]]["photoIndex"],
        "left": standing[lr_sorted[0]]["photoIndex"],
        "right": standing[lr_sorted[1]]["photoIndex"],
    }
    return assignment, diag


def assign_slots(photos_in_order: list[dict[str, Any]]) -> dict[str, Any]:
    """`photos_in_order`: list of {"photoIndex": int, "record": <full
    extract_silhouette.py JSON>} in upload order. Returns the canonical-
    slot assignment plus full orientation diagnostics -- never raises; an
    ambiguous or insufficient upload set is reported, not guessed past
    (Task 5: orientation uncertainty must not cause reconstruction
    failure -- the worst case is falling back to the Phase 22B upload-
    order behavior, never a hard error)."""
    standing: list[dict[str, Any]] = []
    flat: list[dict[str, Any]] = []
    for photo in photos_in_order:
        bucket = classify_bucket(photo["record"]["bboxNormalized"])
        (standing if bucket == "standing" else flat).append(photo)

    # Top/bottom resolved FIRST: the standing-pair axis-labeling
    # disambiguation (front/back vs left/right) cross-checks against the
    # top view's own measured ratio, so it needs to already know which
    # flat-bucket photo is genuinely "top".
    flat_assignment, flat_diag = _disambiguate_top_bottom(flat)
    top_photo_index = flat_assignment.get("top")
    top_record = next((p["record"] for p in flat if p["photoIndex"] == top_photo_index), None)

    standing_assignment, standing_diag = _disambiguate_standing_pairs(standing, top_record)

    slots: dict[str, int] = {**standing_assignment, **flat_assignment}
    used_indices = set(slots.values())
    unassigned = [photo["photoIndex"] for photo in photos_in_order if photo["photoIndex"] not in used_indices]

    warnings: list[str] = []
    if len(standing) < len(STANDING_SLOT_ORDER):
        warnings.append(
            f"only {len(standing)} usable side-profile photo(s) were detected; "
            f"{len(STANDING_SLOT_ORDER)} are needed for a full reconstruction"
        )
    if unassigned:
        warnings.append(f"{len(unassigned)} photo(s) were not used (more were supplied than the pipeline currently uses per category)")

    return {
        "slots": slots,
        "unassignedPhotoIndexes": unassigned,
        "standingCount": len(standing),
        "flatCount": len(flat),
        "sufficientForReconstruction": len(standing) >= len(STANDING_SLOT_ORDER),
        "warnings": warnings,
        "orientationDiagnostics": {
            "standingPairing": standing_diag,
            "topBottom": flat_diag,
        },
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--silhouettes",
        type=Path,
        nargs="+",
        required=True,
        help="silhouette JSON records (extract_silhouette.py output) in upload order",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        photos = []
        for i, path in enumerate(args.silhouettes):
            record = json.loads(path.read_text())
            photos.append({"photoIndex": i, "record": record})
        result = assign_slots(photos)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"slots: {result['slots']}")
        for w in result["warnings"]:
            print(f"  warning: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
