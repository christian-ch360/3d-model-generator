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
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_structural_protrusions import detect_protrusions  # noqa: E402
from build_hull_descriptor import crop_and_resample_bool_grid, fuse_opposing, MASK_SIZE  # noqa: E402
from _shared import relative_delta, unpack_bits  # noqa: E402
from depth_calibration import view_footprint, _voxel_footprint_ratio  # noqa: E402

# height:width > this -> "standing" (front/back/left/right candidate);
# <= this -> "flat" (top/bottom candidate). See module docstring for the
# real-fixture measurements this threshold is grounded in. Unchanged from
# Phase 22B -- this is still the PRIMARY signal; see classify_bucket's own
# docstring for how Phase 29 extends it without replacing it.
STANDING_ASPECT_MIN = 1.0

# Phase 29: a customer's phone is rarely held perfectly level -- a camera
# tilt (or a product photographed slightly askew) rotates the silhouette
# IN THE FRAME without changing what view it actually is. The axis-aligned
# bbox ratio above is NOT rotation-invariant (a genuinely standing product
# rotated ~33-35 degrees in-frame flips its own bbox from taller-than-wide
# to wider-than-tall on the real product fixture -- measured directly, see
# the Phase 29 investigation notes), so relying on it alone silently
# misclassifies a moderately-tilted but otherwise perfectly valid photo.
#
# ELONGATION_TRUST_MIN: minimum principal-axis eigenvalue ratio (see
# _principal_axis_signal) before trusting the axis ORIENTATION over the
# raw bbox ratio -- a near-square/near-circular silhouette has no stable
# principal axis (a small pixel-level change can flip which axis reads as
# "major"), so orientation is only meaningful once the shape is clearly
# elongated one way or the other. Measured on the real fixture: a
# synthetic near-square shape (bbox ratio 1.04) scores ~1.05; every real
# standing OR flat view (front/back/left/right/top/bottom, unrotated)
# scores 1.23-1.90 -- a clear, wide margin, not a close call.
ELONGATION_TRUST_MIN = 1.15

# ORIENTATION_VERTICAL_MAX_DEG: once elongation is trusted, the natural
# (not arbitrarily tuned) bisector between "the shape's own long axis
# points up-down" (standing-oriented) and "points side-to-side" (flat-
# oriented) is the angle exactly between vertical and horizontal. Measured
# on the real fixture: every clean standing view's major axis sits within
# ~11 degrees of vertical; every clean flat (top/bottom) view sits within
# ~1 degree of horizontal -- a wide, safely-separated margin either side
# of 45.
ORIENTATION_VERTICAL_MAX_DEG = 45.0

STANDING_SLOT_ORDER: tuple[str, ...] = ("front", "back", "left", "right")
FLAT_SLOT_ORDER: tuple[str, ...] = ("top", "bottom")

# How much total-IoU margin the winning standing-photo partition needs over
# the second-best partition before its result is trusted without disclosing
# ambiguity. A HEURISTIC decision boundary applied to a directly-measured
# quantity (IoU), not itself a statistically derived confidence level --
# see Task 3's category note in the Phase 23 report.
PARTITION_AMBIGUITY_MARGIN = 0.05


def _principal_axis_signal(record: dict[str, Any]) -> tuple[float, float] | None:
    """Phase 29: a rotation-INVARIANT shape descriptor, derived from the
    same full-frame grid extract_silhouette.py already writes to every
    silhouette record (its GRID_SIZE=128 resample_mask_grid output -- not
    cropped to the bbox, so this sees the mask in the same frame the bbox
    itself was measured in). No new per-image computation is added
    upstream; this only reads data the pipeline already produces.

    Computes the mask's second-order image moments (the classical,
    century-old, fully deterministic technique for shape orientation --
    no ML, no learned weights, no search) and returns
    (elongationRatio, majorAxisAngleFromVerticalDegrees):
      - elongationRatio: sqrt(largest eigenvalue / smallest eigenvalue) of
        the pixel-coordinate covariance matrix -- how elongated the shape
        is, independent of how it's rotated in the frame.
      - majorAxisAngleFromVerticalDegrees: the angle between the shape's
        own dominant axis and the frame's vertical (y) axis, in [0, 90] --
        0 means the shape's long axis points straight up-down, 90 means it
        points straight side-to-side, regardless of the shape's absolute
        rotation.
    Returns None for a degenerate (empty) mask."""
    grid_info = record["grid"]
    w, h = grid_info["width"], grid_info["height"]
    grid = unpack_bits(grid_info["data"], w, h)
    n = 0
    sx = sy = sxx = syy = sxy = 0.0
    for gy in range(h):
        row = grid[gy]
        for gx in range(w):
            if row[gx]:
                n += 1
                sx += gx
                sy += gy
                sxx += gx * gx
                syy += gy * gy
                sxy += gx * gy
    if n == 0:
        return None
    cx, cy = sx / n, sy / n
    mu20 = sxx / n - cx * cx
    mu02 = syy / n - cy * cy
    mu11 = sxy / n - cx * cy
    trace = mu20 + mu02
    diff = mu20 - mu02
    disc = math.sqrt((diff / 2) ** 2 + mu11 ** 2)
    lam_major = trace / 2 + disc
    lam_minor = trace / 2 - disc
    if lam_minor <= 1e-9:
        return None
    elongation = math.sqrt(lam_major / lam_minor)
    theta_deg = math.degrees(0.5 * math.atan2(2 * mu11, diff)) % 180
    angle_from_vertical = min(abs(theta_deg - 90), abs(theta_deg + 90), abs(theta_deg - 270))
    return elongation, angle_from_vertical


def classify_bucket(bbox_normalized: dict[str, float], record: dict[str, Any] | None = None) -> str:
    """Standing (front/back/left/right candidate) vs flat (top/bottom
    candidate). The bbox-ratio check (Phase 22B, unchanged) is still the
    PRIMARY signal and the sole one when `record` is omitted (e.g. this
    module's own boundary unit test, which deliberately exercises the raw
    threshold with a bare bbox, no grid).

    Phase 29: when a full silhouette `record` is given AND the shape is
    elongated enough to trust an orientation reading (see
    ELONGATION_TRUST_MIN), the rotation-invariant principal-axis
    orientation OVERRIDES the bbox-ratio verdict -- this is what lets a
    genuinely standing photo that was moderately tilted in-frame (camera
    tilt, or the product photographed slightly askew) still classify
    correctly, without weakening the check for a genuinely flat/top-down
    shot (whose own major axis is close to horizontal regardless of any
    in-frame tilt). For a near-square/near-circular silhouette (weak
    elongation), orientation is not meaningful and this falls back to the
    exact same bbox-ratio verdict as before -- a strict, backward-
    compatible extension, not a replacement."""
    width = bbox_normalized["width"]
    height = bbox_normalized["height"]
    ratio = height / max(width, 1e-9)
    bbox_verdict = "standing" if ratio > STANDING_ASPECT_MIN else "flat"

    if record is not None:
        signal = _principal_axis_signal(record)
        if signal is not None:
            elongation, angle_from_vertical = signal
            if elongation >= ELONGATION_TRUST_MIN:
                return "standing" if angle_from_vertical <= ORIENTATION_VERTICAL_MAX_DEG else "flat"

    return bbox_verdict


def _protrusion_score(record: dict[str, Any]) -> int:
    """A DIRECTLY MEASURED count (not a confidence): number of detected
    strap candidates plus 1 if a handle was also detected, reusing
    detect_structural_protrusions.detect_protrusions() exactly as the
    production pipeline already does for real top/bottom photos."""
    result = detect_protrusions(record)
    return len(result["straps"]) + (1 if result["handle"] is not None else 0)


def _bool_grid_signature(record: dict[str, Any], mask_size: int = MASK_SIZE) -> tuple[tuple[bool, ...], ...]:
    """A deterministic, exact-equality-comparable fingerprint of a
    silhouette's cropped/resampled mask -- reuses the same normalization
    every other shape comparison in this pipeline already uses
    (crop_and_resample_bool_grid), so two records get the SAME signature
    exactly when fuse_opposing/IoU-based comparisons would already treat
    them as identical shapes. Used only for exact-duplicate detection
    (Phase 27) -- not a similarity/near-duplicate metric."""
    return tuple(tuple(row) for row in crop_and_resample_bool_grid(record, mask_size))


def _photo_diagnostic_entry(photo: dict[str, Any], bucket: str) -> dict[str, Any]:
    """Phase 30: a single photo's own classification-layer measurements,
    computed once per uploaded photo regardless of whether it ends up
    used -- so a future "customer says N valid-looking photos were
    rejected" report can be answered with concrete per-photo evidence
    (bucket, why, which measurement) instead of re-deriving it from
    scratch. Purely diagnostic: nothing here feeds back into any
    classification decision -- it OBSERVES the same signals
    classify_bucket/_protrusion_score/_bool_grid_signature already
    compute for production use, it does not add a new one."""
    record = photo["record"]
    bbox = record["bboxNormalized"]
    signal = _principal_axis_signal(record)
    protrusions = detect_protrusions(record)
    return {
        "photoIndex": photo["photoIndex"],
        "bbox": record.get("bbox"),
        "bboxNormalized": bbox,
        "aspectRatio": record.get("aspectRatio"),
        "foregroundCoverage": record.get("foregroundCoverage"),
        "centroidNormalized": record.get("centroidNormalized"),
        "sourceWidth": record.get("sourceWidth"),
        "sourceHeight": record.get("sourceHeight"),
        "silhouetteWarnings": record.get("warnings", []),
        "orientationAngleFromVertical": signal[1] if signal else None,
        "elongation": signal[0] if signal else None,
        "strapCount": len(protrusions["straps"]),
        "handlePresent": protrusions["handle"] is not None,
        "protrusionScore": len(protrusions["straps"]) + (1 if protrusions["handle"] is not None else 0),
        "duplicateSignatureHash": hash(_bool_grid_signature(record)),
        "bucket": bucket,
    }


def _disambiguate_top_bottom(flat: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, Any]]:
    """Phase 27: a customer may reasonably upload MORE than 2 flat-bucket
    photos (top, bottom, an underside close-up, an angled-flat shot) --
    before this phase, anything other than exactly 2 fell through to "no
    flat-bucket photos supplied" and silently discarded ALL of them (a real
    bug, not a documented limitation: 3+ genuinely-supplied flat photos
    were treated identically to 0). Generalized here to rank every
    flat-bucket candidate by the same directly-measured protrusion score
    the exactly-2 case already used, and take the top 2 by score as top/
    bottom -- for len(flat)==2 this reduces to EXACTLY the original
    algorithm (verified: sorting 2 elements by (-score, index) picks the
    higher-scoring one first, matching the original `scores[0] > scores[1]`
    branch bit-for-bit, including the tie -> upload-order-fallback case).

    Also measured and fixed during the Phase 27 investigation: if a
    customer uploads the SAME top photo twice (or any exact-duplicate
    pair), both copies score identically and, unguarded, the second copy
    would rank as "bottom" -- displacing the genuinely different bottom
    photo entirely (reproduced directly: 4 standing + top + bottom + a
    duplicate top measured depth=0.5168 instead of the correct ~0.46,
    because "bottom" was silently assigned the duplicate top instead of
    the real bottom view). Guarded here by skipping any candidate whose
    normalized mask is an EXACT match (see _bool_grid_signature) of the
    chosen "top" when picking the second (bottom) candidate -- exact
    equality only, not a fuzzy similarity threshold, matching this
    pipeline's existing deterministic-equality standard (Phase 25) rather
    than inventing a new tolerance."""
    diag: dict[str, Any] = {"method": None, "supportingCues": [], "ambiguous": False}
    if len(flat) >= 2:
        scores = [_protrusion_score(p["record"]) for p in flat]
        diag["supportingCues"] = [
            f"photo {p['photoIndex']}: strap/handle protrusion score {s}" for p, s in zip(flat, scores)
        ]
        ranked = sorted(range(len(flat)), key=lambda i: (-scores[i], i))
        top_i = ranked[0]
        top_signature = _bool_grid_signature(flat[top_i]["record"])

        duplicate_of_top: list[int] = []
        bottom_i: int | None = None
        for i in ranked[1:]:
            if _bool_grid_signature(flat[i]["record"]) == top_signature:
                duplicate_of_top.append(i)
            elif bottom_i is None:
                bottom_i = i
        if bottom_i is None:
            # every other candidate is an exact duplicate of "top" -- no
            # genuinely distinct second view exists; there is no better
            # option than using one anyway (functionally identical to
            # single-top-view evidence either way).
            bottom_i = ranked[1]
            duplicate_of_top = [i for i in duplicate_of_top if i != bottom_i]

        excluded = [i for i in ranked[1:] if i != bottom_i]
        if excluded:
            diag["excludedPhotoIndexes"] = [flat[i]["photoIndex"] for i in excluded]
        if duplicate_of_top:
            diag["duplicatesOfTopExcluded"] = [flat[i]["photoIndex"] for i in duplicate_of_top]

        if scores[top_i] == scores[bottom_i]:
            diag["method"] = "upload order (fallback -- no differentiating protrusion evidence between the best two candidates)"
            diag["ambiguous"] = True
        else:
            diag["method"] = (
                "strap/handle protrusion evidence (detect_protrusions, reused as-is)"
                if len(flat) == 2
                else f"best-of-{len(flat)} strap/handle protrusion evidence (highest-scoring 2 of {len(flat)} chosen)"
            )
        return {"top": flat[top_i]["photoIndex"], "bottom": flat[bottom_i]["photoIndex"]}, diag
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


def _pairwise_ious(grids: list) -> dict[tuple[int, int], float]:
    """All-pairs opposing-fusion IoU (Phase 25 order-invariant: max of both
    argument orders), computed once. O(n^2) fuse_opposing calls -- this is
    the one cost driver that actually scales with photo count; everything
    built on top of this cache (both the exactly-4 partition search and
    Phase 27's best-of-N selection below) is then pure lookup/arithmetic,
    not additional fuse_opposing calls."""
    cache: dict[tuple[int, int], float] = {}
    n = len(grids)
    for i in range(n):
        for j in range(i + 1, n):
            _, _, iou_ij = fuse_opposing(grids[i], grids[j])
            _, _, iou_ji = fuse_opposing(grids[j], grids[i])
            cache[(i, j)] = max(iou_ij, iou_ji)
    return cache


def _dedupe_by_signature(
    photos: list[dict[str, Any]], mask_size: int = MASK_SIZE
) -> tuple[list[int], dict[int, list[int]]]:
    """Collapse exact-duplicate silhouettes (the same photo uploaded
    twice, or any two candidates whose normalized masks are identical) to
    a single representative -- first occurrence kept. Returns (kept
    indices into `photos`, {representative index -> [duplicate photoIndex,
    ...]})."""
    seen: dict[tuple, int] = {}
    kept: list[int] = []
    duplicate_groups: dict[int, list[int]] = {}
    for i, p in enumerate(photos):
        sig = _bool_grid_signature(p["record"], mask_size)
        if sig in seen:
            duplicate_groups.setdefault(seen[sig], []).append(p["photoIndex"])
        else:
            seen[sig] = i
            kept.append(i)
    return kept, duplicate_groups


def _select_best_four_standing(
    standing: list[dict[str, Any]], mask_size: int = MASK_SIZE
) -> tuple[list[int], dict[str, Any]]:
    """Phase 27: a customer may reasonably select every useful photo from
    their camera roll, supplying MORE than 4 standing-bucket candidates.
    Before this phase, `_disambiguate_standing_pairs` required EXACTLY 4
    and fell back to plain upload order (via zip + truncation) for any
    other count -- for n>4 this meant upload order, not evidence, decided
    WHICH 4 of the n candidates were used at all (the first 4 uploaded,
    the rest silently unassigned), the opposite of this phase's own
    "evidence over upload order" standard already applied everywhere else
    in this module.

    Generalizes the SAME evidence _disambiguate_standing_pairs already
    uses for the exactly-4 case (fuse_opposing IoU) to select which 4 of n
    candidates form the best two opposing pairs: every 4-combination of
    the n candidates is scored the same way the exactly-4 case scores its
    single (only) combination -- for n<=4 there is only one such
    combination (all of them), so this is a STRICT superset of the
    existing algorithm, not a replacement; nothing changes when exactly 4
    (or fewer) are supplied.

    Also measured and fixed during the Phase 27 investigation: an exact
    duplicate photo scores a deceptive fuse_opposing IoU of 1.0 against
    itself (the "identity" transform trivially matches a mask to itself),
    which can OUTSCORE the genuinely-correct opposing pair and silently
    displace a real, different view -- reproduced directly against the
    real product fixture (a duplicated front photo, paired against
    itself, beat the true front+back pairing and displaced "back"
    entirely from the selected 4). Guarded by collapsing exact-duplicate
    candidates to one representative BEFORE the combinatorial search runs
    (same exact-equality standard as _disambiguate_top_bottom's own
    duplicate guard, not a new tolerance) -- a duplicate is then correctly
    treated as one piece of corroborating evidence, never as a second,
    independent candidate that could be (mis)paired against itself.

    Cost: the pairwise IoU cache is the only O(n^2) fuse_opposing cost;
    enumerating which 4-of-n to use is C(n,4)*3 cheap dict lookups against
    that cache, not additional fuse_opposing calls -- see this module's
    own Phase 27 performance measurement for real numbers at n up to 10."""
    n = len(standing)
    indices = list(range(n))
    if n <= 4:
        return indices, {"method": "no selection needed (<=4 candidates supplied)"}

    kept, duplicate_groups = _dedupe_by_signature(standing, mask_size)
    dup_diag: dict[str, Any] = {}
    if duplicate_groups:
        dup_diag["duplicatesCollapsed"] = {
            standing[rep]["photoIndex"]: dups for rep, dups in duplicate_groups.items()
        }

    if len(kept) <= 4:
        total_dupes = sum(len(v) for v in duplicate_groups.values())
        diag = {
            "method": (
                f"no selection needed (after collapsing {total_dupes} exact-duplicate photo(s), "
                f"{len(kept)} distinct candidate(s) remain)"
            ),
            **dup_diag,
        }
        return kept, diag

    grids = [crop_and_resample_bool_grid(standing[i]["record"], mask_size) for i in kept]
    pair_iou = _pairwise_ious(grids)
    local_indices = list(range(len(kept)))

    best_total = -1.0
    best_subset: tuple[int, ...] = tuple(local_indices[:4])
    for subset in combinations(local_indices, 4):
        a, b, c, d = subset
        for p1, p2 in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
            total = pair_iou[p1] + pair_iou[p2]
            if total > best_total:
                best_total = total
                best_subset = subset

    chosen = [kept[i] for i in best_subset]
    diag = {
        "method": (
            f"best-of-{len(kept)} opposing-pair IoU selection ({len(kept)} distinct candidates after "
            f"collapsing exact duplicates; all {len(kept)}-choose-4 combinations scored via the same "
            "fuse_opposing evidence the exactly-4 partition search uses)"
        ),
        "chosenPhotoIndexes": [standing[i]["photoIndex"] for i in chosen],
        "excludedPhotoIndexes": [standing[i]["photoIndex"] for i in kept if i not in chosen],
        "bestTotalIoU": round(best_total, 4),
        **dup_diag,
    }
    return chosen, diag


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
    per_photo_diagnostics: dict[int, dict[str, Any]] = {}
    for photo in photos_in_order:
        bucket = classify_bucket(photo["record"]["bboxNormalized"], photo["record"])
        (standing if bucket == "standing" else flat).append(photo)
        # Phase 30: recorded for EVERY photo, regardless of bucket or
        # eventual selection -- diagnostic only (see _photo_diagnostic_
        # entry's own docstring); retained/discarded is filled in below,
        # once the final slot assignment is known.
        per_photo_diagnostics[photo["photoIndex"]] = _photo_diagnostic_entry(photo, bucket)

    # Top/bottom resolved FIRST: the standing-pair axis-labeling
    # disambiguation (front/back vs left/right) cross-checks against the
    # top view's own measured ratio, so it needs to already know which
    # flat-bucket photo is genuinely "top".
    flat_assignment, flat_diag = _disambiguate_top_bottom(flat)
    top_photo_index = flat_assignment.get("top")
    top_record = next((p["record"] for p in flat if p["photoIndex"] == top_photo_index), None)

    # Phase 27: if MORE than 4 standing-bucket photos were supplied (a
    # customer selecting every useful photo from their camera roll), first
    # select which 4 form the best two opposing pairs -- evidence-based,
    # not upload order (see _select_best_four_standing's own docstring).
    # For <=4 candidates this is a no-op: `standing_selected` IS `standing`
    # and `_disambiguate_standing_pairs` runs exactly as it always has.
    selected_indices, selection_diag = _select_best_four_standing(standing)
    standing_selected = [standing[i] for i in selected_indices]

    standing_assignment, standing_diag = _disambiguate_standing_pairs(standing_selected, top_record)
    standing_diag["candidateSelection"] = selection_diag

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

    # Phase 30: finalize each photo's diagnostic entry now that the slot
    # assignment is known -- retained (which slot), or discarded (and,
    # where determinable, why): excluded by best-of-N standing selection,
    # excluded as a flat-bucket runner-up, an exact duplicate collapsed
    # into another photo, or simply not needed once required slots were
    # already filled.
    slot_by_index = {idx: slot for slot, idx in slots.items()}
    for photo_idx, entry in per_photo_diagnostics.items():
        if photo_idx in slot_by_index:
            entry["retained"] = True
            entry["discarded"] = False
            entry["discardReason"] = None
            entry["assignedSlot"] = slot_by_index[photo_idx]
        else:
            entry["retained"] = False
            entry["discarded"] = True
            entry["assignedSlot"] = None
            if entry["bucket"] == "standing":
                entry["discardReason"] = (
                    "excluded by best-of-N standing-candidate selection (a better-matching opposing pair "
                    "was available among the other uploaded photos)"
                )
            else:
                entry["discardReason"] = (
                    "excluded as a flat-bucket runner-up (lower strap/handle protrusion evidence, or an "
                    "exact duplicate of the photo chosen as top/bottom)"
                )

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
        "perPhotoDiagnostics": [per_photo_diagnostics[p["photoIndex"]] for p in photos_in_order],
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
