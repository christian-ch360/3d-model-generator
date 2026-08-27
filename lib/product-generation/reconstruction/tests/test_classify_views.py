#!/usr/bin/env python3
"""Phase 22B/23 regression tests for classify_views.py.

Phase 22B: (A) canonical six-photo set classifies as expected, (B) fewer
than 4 standing photos is flagged insufficient, (C) extra photos are
reported as unassigned rather than silently dropped, (E) an all-flat
upload is handled without crashing.

Phase 23 (new): (F) standing-pair identification is evidence-based
(opposing-view IoU maximization) and correctly finds the true axis pairs
even when upload order interleaves them, (G) top/bottom disambiguation via
strap/handle protrusion evidence correctly identifies the true top even
when uploaded second, (H) axis-labeling (which pair is front/back vs
left/right) is cross-checked against the top view's own measured ratio and
stays CONSISTENT across scrambled upload orders -- the single most
important property this phase adds, (I) a tie in protrusion evidence (or
absence of a top-view candidate) falls back to upload order without
crashing, (J) fewer/more than 4 standing photos still falls back
gracefully to upload order (Task 5: uncertainty must not cause failure).

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_classify_views.py

FIXTURES: hand-built silhouette records with REAL pixel content (not just
declared bboxNormalized) -- Phase 23's pairing/disambiguation logic reads
actual mask data (fuse_opposing, detect_protrusions), unlike Phase 22B's
bucket-only classifier, so these fixtures give front/back a shared,
mirrored notch feature (high mutual IoU) and left/right a DIFFERENT
shared, mirrored notch feature, so the two axis-pairs are genuinely
distinguishable by silhouette shape, the same way Phase 23's own
real-fixture verification (Phase 23 report, Task 8) found for the real
product photos.
"""
from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from _shared import pack_bits  # noqa: E402
from classify_views import assign_slots, classify_bucket  # noqa: E402

GRID = 48


def _record(rows: list[list[bool]]) -> dict:
    bits = [v for row in rows for v in row]
    return {
        "slot": "x", "sourceWidth": GRID, "sourceHeight": GRID, "foregroundCoverage": 0.5,
        "bbox": {"x": 0, "y": 0, "width": GRID, "height": GRID},
        "bboxNormalized": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "centroidNormalized": {"x": 0.5, "y": 0.5}, "aspectRatio": 1.0,
        "grid": {"width": GRID, "height": GRID, "encoding": "bitpacked+base64", "data": pack_bits(bits)},
        "warnings": [],
    }


# crop_and_resample_bool_grid crops to exactly the declared bboxNormalized
# region BEFORE resampling -- notches must be placed within it, not the
# full GRID square, or they fall outside the crop and vanish entirely (a
# bug an earlier version of this fixture had).


def _standing_record(notch: str, bbox_width: float = 0.6, bbox_height: float = 0.8, notch_size: int = 6) -> dict:
    """A solid rectangle with a notch cut from one EDGE OF THE CROPPED
    BBOX REGION (not the full pixel grid) -- `notch` in {"left","right",
    "top","bottom", None}. Front/back share a LARGE notch on the left/
    right (SIDE) edges (mirror images of each other under flip-h);
    left/right are left fully solid (notch=None). Critically:
      - a side-edge notch can NEVER become a top/bottom-edge notch under
        any of fuse_opposing's 4 candidate transforms (h/v flips preserve
        which pair of edges a notch sits on), so front/back can never
        spuriously best-match against left/right the way a corner notch
        would (an earlier version of this fixture used corner notches,
        which turned out to be flip-equivalent to EVERY other corner);
      - the notch must be LARGE enough (not a thin sliver) to survive
        build_hull_descriptor.crop_and_resample_bool_grid's independent
        per-view square-normalization, which discards each mask's own
        bbox aspect ratio entirely -- Phase 21's own voxel-audit finding
        (solid, concavity-poor silhouettes give the voxel probe almost no
        signal) applies here too: a thin notch (this fixture's first,
        failed attempt) vanishes into noise after normalization, while a
        substantial missing corner region survives it and gives the
        axis-labeling cross-check real signal to work with."""
    rows = [[True] * GRID for _ in range(GRID)]
    crop_w, crop_h = int(bbox_width * GRID), int(bbox_height * GRID)
    n = notch_size
    band_lo, band_hi = crop_h // 3, crop_h // 3 + 2 * n
    col_lo, col_hi = crop_w // 3, crop_w // 3 + 2 * n
    if notch == "left":
        # FULL-HEIGHT (every row, not just a middle band) so this actually
        # narrows the mask's own occupied bounding box -- a notch confined
        # to a middle band leaves the overall bbox untouched (an earlier
        # version of this fixture made exactly that mistake: internal
        # concavity that never reaches the mask's own outer silhouette
        # edge does not shift _voxel_footprint_ratio's bounding-box-based
        # measurement at all).
        for y in range(crop_h):
            for x in range(0, n):
                rows[y][x] = False
    elif notch == "right":
        for y in range(crop_h):
            for x in range(crop_w - n, crop_w):
                rows[y][x] = False
    elif notch == "top":
        for y in range(0, n):
            for x in range(col_lo, col_hi):
                rows[y][x] = False
    elif notch == "bottom":
        for y in range(crop_h - n, crop_h):
            for x in range(col_lo, col_hi):
                rows[y][x] = False
    rec = _record(rows)
    rec["bboxNormalized"] = {"x": 0.0, "y": 0.0, "width": bbox_width, "height": bbox_height}
    return rec


def _flat_record_with_protrusions() -> dict:
    """A flat-bucket (width > height) record whose first couple of rows
    show two narrow strap-like blobs merging into a wider body -- the same
    generic evidence shape test_top_structure_reconstruction.py's own
    narrow_tip_over_two_straps_mask() uses, reused here for a "flat"-bucket
    aspect ratio so detect_protrusions has real strap/handle evidence to
    find."""
    rows = [[False] * GRID for _ in range(GRID)]
    for y in range(GRID):
        if y < 3:
            for x in range(6, 10):
                rows[y][x] = True
            for x in range(GRID - 10, GRID - 6):
                rows[y][x] = True
        elif y < 12:
            widen = y - 3
            for x in range(6, 16 + widen):
                rows[y][x] = True
            for x in range(GRID - 16 - widen, GRID - 6):
                rows[y][x] = True
        else:
            for x in range(3, GRID - 3):
                rows[y][x] = True
    rec = _record(rows)
    rec["bboxNormalized"] = {"x": 0.0, "y": 0.0, "width": 0.9, "height": 0.6}  # width > height -> "flat"
    return rec


def _flat_record_one_strap() -> dict:
    """A flat-bucket record with a SINGLE narrow strap-like blob (not a
    pair) -- detect_protrusions scores this as 1 strap, no handle (score
    1), a middle rank between _flat_record_with_protrusions (score 3) and
    _flat_record_plain (score 0), for testing best-of-N selection among
    3+ flat candidates."""
    rows = [[False] * GRID for _ in range(GRID)]
    for y in range(GRID):
        if y < 3:
            for x in range(6, 10):
                rows[y][x] = True
        elif y < 12:
            widen = y - 3
            for x in range(6, 16 + widen):
                rows[y][x] = True
        else:
            for x in range(3, GRID - 3):
                rows[y][x] = True
    rec = _record(rows)
    rec["bboxNormalized"] = {"x": 0.0, "y": 0.0, "width": 0.9, "height": 0.6}
    return rec


def _flat_record_plain() -> dict:
    """A flat-bucket solid rectangle with NO protrusion evidence -- the
    "bottom" side of a bag with no hardware visible from underneath."""
    rec = _record([[True] * GRID for _ in range(GRID)])
    rec["bboxNormalized"] = {"x": 0.0, "y": 0.0, "width": 0.9, "height": 0.6}
    return rec


# Real front/back share a top/bottom-edge notch (mirrored via flip-v);
# real left/right share a side-edge notch (mirrored via flip-h) -- so the
# true axis pairs are genuinely distinguishable by shape (a side notch can
# never best-match a top/bottom notch under any of the 4 candidate
# transforms), the way real front/back product photos are more mutually
# similar than front/left. front/back and left/right also get DIFFERENT
# bbox aspect ratios (narrower vs wider), mirroring how the real product's
# own front/back bbox differs from its left/right bbox -- this is what
# gives the axis-labeling voxel-probe cross-check (Phase 23) real signal.
#
# Phase 27: front and back must NOT be byte-identical to each other (they
# previously were, both blank rectangles with notch=None) -- exact
# equality is now also the signal _select_best_four_standing's exact-
# duplicate guard uses to detect a genuinely re-uploaded photo, and two
# DIFFERENT true views that happen to be byte-identical would be
# (correctly, for that guard's own purpose) indistinguishable from a
# duplicate. Giving front/back their own small mirrored notch (like
# left/right already had) fixes this while keeping them each other's best
# match (the defining property these tests exercise).
REAL_FRONT = _standing_record("top", bbox_width=0.65, bbox_height=0.8, notch_size=4)
REAL_BACK = _standing_record("bottom", bbox_width=0.65, bbox_height=0.8, notch_size=4)
REAL_LEFT = _standing_record("left", bbox_width=0.5, bbox_height=0.8, notch_size=10)
REAL_RIGHT = _standing_record("right", bbox_width=0.5, bbox_height=0.8, notch_size=10)
REAL_TOP = _flat_record_with_protrusions()
REAL_BOTTOM = _flat_record_plain()

TRUE_RECORDS = {"front": REAL_FRONT, "back": REAL_BACK, "left": REAL_LEFT, "right": REAL_RIGHT, "top": REAL_TOP, "bottom": REAL_BOTTOM}


def _upload(order: list[str]) -> list[dict]:
    return [{"photoIndex": i, "record": TRUE_RECORDS[true_slot]} for i, true_slot in enumerate(order)]


def _resolved_identity(order: list[str], result: dict) -> dict[str, str]:
    """Maps canonical slot -> the TRUE identity of the photo assigned to
    it, for readable assertions."""
    return {slot: order[idx] for slot, idx in result["slots"].items()}


# ---------------------------------------------------------------------------
# (A) canonical six-photo set
# ---------------------------------------------------------------------------

def test_canonical_six_photo_set() -> None:
    order = ["front", "back", "left", "right", "top", "bottom"]
    result = assign_slots(_upload(order))
    assert result["sufficientForReconstruction"] is True, result
    assert result["standingCount"] == 4 and result["flatCount"] == 2, result
    resolved = _resolved_identity(order, result)
    # front/back must be paired with each other (not left/right), and vice versa
    assert {resolved["front"], resolved["back"]} == {"front", "back"}, resolved
    assert {resolved["left"], resolved["right"]} == {"left", "right"}, resolved
    assert resolved["top"] == "top" and resolved["bottom"] == "bottom", resolved
    print(f"  [confirmed] canonical order resolves correctly: {resolved}")


# ---------------------------------------------------------------------------
# (B) insufficient standing photos
# ---------------------------------------------------------------------------

def test_insufficient_standing_photos_flagged() -> None:
    order = ["front", "back", "top"]
    result = assign_slots(_upload(order))
    assert result["sufficientForReconstruction"] is False
    assert any("usable side-profile" in w for w in result["warnings"])
    print(f"  [confirmed] only 2 standing photos -> flagged insufficient: {result['warnings']}")


# ---------------------------------------------------------------------------
# (C) extra photos reported, not silently dropped
# ---------------------------------------------------------------------------

def test_extra_photos_reported_not_silently_dropped() -> None:
    order = ["front", "back", "left", "right", "top", "bottom", "front"]
    result = assign_slots(_upload(order))
    assert result["unassignedPhotoIndexes"] == [6], result
    assert any("were not used" in w for w in result["warnings"])
    print(f"  [confirmed] 7th extra photo -> unassigned={result['unassignedPhotoIndexes']}")


# ---------------------------------------------------------------------------
# (E) all-flat upload does not crash
# ---------------------------------------------------------------------------

def test_all_flat_upload_does_not_crash() -> None:
    order = ["top", "bottom"]
    result = assign_slots(_upload(order))
    assert result["sufficientForReconstruction"] is False
    assert result["standingCount"] == 0 and result["flatCount"] == 2
    print("  [confirmed] all-flat upload (no standing photos) -> no crash, correctly insufficient")


def test_classify_bucket_boundary() -> None:
    assert classify_bucket({"width": 1.0, "height": 1.01}) == "standing"
    assert classify_bucket({"width": 1.0, "height": 1.0}) == "flat"
    assert classify_bucket({"width": 1.0, "height": 0.99}) == "flat"
    print("  [confirmed] classify_bucket boundary at ratio=1.0 behaves as documented")


# ---------------------------------------------------------------------------
# (F) evidence-based standing-pair identification survives interleaved order
# ---------------------------------------------------------------------------

def test_standing_pairing_survives_interleaved_upload_order() -> None:
    # Interleaved so a naive "first 2 = pair 1, next 2 = pair 2" grouping
    # would be WRONG (it would pair front with left).
    order = ["front", "left", "back", "right", "top", "bottom"]
    result = assign_slots(_upload(order))
    diag = result["orientationDiagnostics"]["standingPairing"]
    assert diag["method"].startswith("opposing-view IoU maximization"), diag
    resolved = _resolved_identity(order, result)
    assert {resolved["front"], resolved["back"]} == {"front", "back"}, resolved
    assert {resolved["left"], resolved["right"]} == {"left", "right"}, resolved
    print(f"  [confirmed] interleaved upload order [front,left,back,right] still pairs correctly: {resolved}")
    print(f"    chosen partition: {diag['chosenPartition']}")


# ---------------------------------------------------------------------------
# (G) top/bottom disambiguation via protrusion evidence, even out of order
# ---------------------------------------------------------------------------

def test_top_bottom_disambiguation_via_protrusion_evidence() -> None:
    # bottom (no protrusions) uploaded BEFORE top (has protrusions) --
    # upload order alone would get this backwards.
    order = ["front", "back", "left", "right", "bottom", "top"]
    result = assign_slots(_upload(order))
    resolved = _resolved_identity(order, result)
    assert resolved["top"] == "top", resolved
    assert resolved["bottom"] == "bottom", resolved
    diag = result["orientationDiagnostics"]["topBottom"]
    assert diag["method"] == "strap/handle protrusion evidence (detect_protrusions, reused as-is)", diag
    assert diag["ambiguous"] is False
    print(f"  [confirmed] bottom-before-top upload order still resolves correctly via protrusion evidence: {resolved}")


def test_top_bottom_tie_falls_back_to_upload_order() -> None:
    # two flat photos with IDENTICAL (zero) protrusion evidence -- genuinely
    # ambiguous, must not crash or fabricate a preference.
    order = ["front", "back", "left", "right", "bottom", "bottom"]
    photos = _upload(order)
    result = assign_slots(photos)
    diag = result["orientationDiagnostics"]["topBottom"]
    assert diag["ambiguous"] is True
    assert diag["method"].startswith("upload order (fallback")
    print(f"  [confirmed] tied protrusion evidence -> disclosed ambiguous fallback: {diag['method']}")


# ---------------------------------------------------------------------------
# (H) axis-labeling stays CONSISTENT across scrambled upload orders -- the
# central Phase 23 property.
# ---------------------------------------------------------------------------

def test_axis_labeling_consistent_across_scrambled_orders() -> None:
    orders = [
        ["front", "back", "left", "right", "top", "bottom"],
        ["left", "top", "front", "bottom", "right", "back"],
        ["bottom", "right", "back", "top", "left", "front"],
    ]
    resolved_sets = []
    for order in orders:
        result = assign_slots(_upload(order))
        resolved = _resolved_identity(order, result)
        resolved_sets.append({"front": resolved["front"], "back": resolved["back"], "left": resolved["left"], "right": resolved["right"]})

    # The AXIS PAIRING (which true identities land in the front/back slots
    # vs the left/right slots) must be identical across all three scrambled
    # orders -- front/back-vs-left/right must not swap depending on upload
    # order. This synthetic fixture's "top" record has no physically
    # consistent relationship to its standing records (unlike the real
    # product, where Phase 23's own real-fixture verification -- see the
    # Phase 23 report -- confirmed the CHOSEN hypothesis is also the
    # physically correct one), so this test asserts CONSISTENCY across
    # scrambled orders, not which specific hypothesis wins -- that the
    # decision is deterministic given the pixel content, not upload order.
    fb_sets = [{r["front"], r["back"]} for r in resolved_sets]
    lr_sets = [{r["left"], r["right"]} for r in resolved_sets]
    assert all(s == fb_sets[0] for s in fb_sets), f"front/back axis identity changed across orders: {fb_sets}"
    assert all(s == lr_sets[0] for s in lr_sets), f"left/right axis identity changed across orders: {lr_sets}"
    assert fb_sets[0] in ({"front", "back"}, {"left", "right"}), fb_sets[0]
    print(f"  [confirmed] axis labeling (front/back vs left/right) stays consistent across 3 scrambled orders: {resolved_sets}")


def test_axis_labeling_falls_back_without_top_evidence() -> None:
    order = ["left", "front", "right", "back"]  # no flat photos at all
    result = assign_slots(_upload(order))
    diag = result["orientationDiagnostics"]["standingPairing"]["axisLabeling"]
    assert diag["method"].startswith("upload order (fallback"), diag
    print(f"  [confirmed] no top/bottom evidence -> axis-labeling discloses upload-order fallback: {diag['method']}")


# ---------------------------------------------------------------------------
# (J) fewer-than-4 standing photos falls back gracefully (insufficient);
# (K) Phase 27: MORE than 4 selects the best 4 by evidence, not upload order
# ---------------------------------------------------------------------------

def test_five_standing_photos_with_exact_duplicate_collapses_correctly() -> None:
    """Phase 27: this fixture's 5th photo is an EXACT DUPLICATE of "front"
    (the identical record) appended last -- before Phase 27, exactly-4
    logic required exactly 4 candidates and fell back to plain upload
    order (first 4 uploaded) for any other count, so this duplicate would
    have silently DISPLACED the true "right" view (uploaded 4th, pushed
    out by taking only the first 4 of 5).

    Also directly measured during the Phase 27 investigation (against the
    real product fixture, not just this synthetic case): naively scoring
    a duplicate photo AGAINST ITSELF as a candidate "opposing pair" gives
    a deceptive fuse_opposing IoU of 1.0 (an exact self-match), which can
    beat the true, genuinely-different opposing pair's real-but-imperfect
    IoU and wrongly win selection. Guarded by collapsing exact duplicates
    to one representative BEFORE the combinatorial search -- for this
    fixture that immediately leaves exactly 4 distinct candidates (front,
    back, left, right), so no combinatorial search is even needed."""
    order = ["front", "back", "left", "right", "front"]
    result = assign_slots(_upload(order))
    resolved = _resolved_identity(order, result)
    diag = result["orientationDiagnostics"]["standingPairing"]["candidateSelection"]
    assert diag["method"].startswith("no selection needed (after collapsing"), diag
    assert diag["duplicatesCollapsed"] == {0: [4]}, diag  # photo 4 collapsed into photo 0 (both "front")
    assert {resolved["front"], resolved["back"]} == {"front", "back"}, resolved
    assert {resolved["left"], resolved["right"]} == {"left", "right"}, resolved
    print(f"  [confirmed] 5 standing photos (1 exact duplicate) -> collapses to the 4 true distinct "
          f"views, not a self-paired duplicate: {diag}")


def test_five_standing_photos_with_distinct_extra_selects_best_four_by_evidence() -> None:
    """A genuinely DIFFERENT (not a duplicate) 5th standing candidate --
    a plain, notch-free rectangle that doesn't cleanly mirror-match any
    of the 4 real axis members -- exercises the actual combinatorial
    best-of-N search (not the exact-duplicate fast path above), and must
    still correctly exclude the weaker/extraneous 5th candidate rather
    than any true axis member."""
    order = ["front", "back", "left", "right", "extra"]
    photos = _upload(order[:4]) + [{"photoIndex": 4, "record": _standing_record(None, bbox_width=0.65, bbox_height=0.8)}]
    result = assign_slots(photos)
    diag = result["orientationDiagnostics"]["standingPairing"]["candidateSelection"]
    assert diag["method"].startswith("best-of-5 opposing-pair IoU selection"), diag
    assert diag["excludedPhotoIndexes"] == [4], diag  # the genuinely extra photo, not a true axis member
    resolved = _resolved_identity(order, result)
    assert {resolved["front"], resolved["back"]} == {"front", "back"}, resolved
    assert {resolved["left"], resolved["right"]} == {"left", "right"}, resolved
    print(f"  [confirmed] 5 standing photos (1 genuinely distinct extra) -> best-of-5 IoU selection "
          f"correctly excludes the weaker extra, not a true axis member: {diag}")


def test_fewer_than_four_standing_photos_still_insufficient() -> None:
    order = ["front", "back", "left"]
    result = assign_slots(_upload(order))
    assert result["sufficientForReconstruction"] is False
    diag = result["orientationDiagnostics"]["standingPairing"]["candidateSelection"]
    assert diag["method"] == "no selection needed (<=4 candidates supplied)", diag
    print("  [confirmed] fewer than 4 standing photos -> still correctly flagged insufficient, "
          "no selection needed")


def test_exactly_four_standing_photos_selection_is_noop() -> None:
    """The Phase 27 selection step must be a strict no-op for the existing
    exactly-4 case -- verified here at the diagnostic level (in addition
    to test_canonical_six_photo_set's own end-to-end assertion, which
    already proves the resolved identities are unaffected)."""
    order = ["front", "back", "left", "right"]
    result = assign_slots(_upload(order))
    diag = result["orientationDiagnostics"]["standingPairing"]["candidateSelection"]
    assert diag == {"method": "no selection needed (<=4 candidates supplied)"}, diag
    print("  [confirmed] exactly-4 standing photos -> Phase 27 selection step is a documented no-op")


# ---------------------------------------------------------------------------
# (L) Phase 27: MORE than 2 flat-bucket photos selects the best 2 by
# protrusion evidence, not "no flat-bucket photos supplied" (the real bug
# this phase fixes -- see _disambiguate_top_bottom's own docstring).
# ---------------------------------------------------------------------------

def test_three_flat_photos_selects_best_two_by_evidence() -> None:
    order = ["front", "back", "left", "right", "bottom", "top", "one_strap"]
    records = {**TRUE_RECORDS, "one_strap": _flat_record_one_strap()}
    photos = [{"photoIndex": i, "record": records[name]} for i, name in enumerate(order)]
    result = assign_slots(photos)
    resolved = {slot: order[idx] for slot, idx in result["slots"].items()}
    diag = result["orientationDiagnostics"]["topBottom"]

    assert result["flatCount"] == 3, result
    assert resolved["top"] == "top", resolved  # score 3, correctly still wins
    assert resolved["bottom"] == "one_strap", resolved  # score 1 beats plain "bottom" (score 0)
    assert diag["method"].startswith("best-of-3 strap/handle protrusion evidence"), diag
    assert diag["excludedPhotoIndexes"] == [order.index("bottom")], diag
    print(f"  [confirmed] 3 flat photos (scores 3/0/1) -> best-2-by-evidence correctly picks top+one_strap, "
          f"excludes the weakest (plain 'bottom', score 0): {diag}")


def test_two_flat_photos_behavior_unchanged_by_generalization() -> None:
    """Regression guard: the Phase 27 generalization must not alter the
    exactly-2 case at all (already covered end-to-end by
    test_top_bottom_disambiguation_via_protrusion_evidence and
    test_top_bottom_tie_falls_back_to_upload_order; this asserts the new
    diagnostic field's absence specifically, since len(flat)==2 must never
    set `excludedPhotoIndexes`)."""
    order = ["front", "back", "left", "right", "bottom", "top"]
    result = assign_slots(_upload(order))
    diag = result["orientationDiagnostics"]["topBottom"]
    assert "excludedPhotoIndexes" not in diag, diag
    print("  [confirmed] exactly-2 flat photos -> no 'excludedPhotoIndexes' field, generalization is a no-op")


def test_duplicate_top_photo_does_not_displace_real_bottom() -> None:
    """Phase 27's own directly-measured regression: a customer uploading
    the SAME top photo twice (both score identically on protrusion
    evidence) previously ranked the duplicate as "bottom", displacing the
    genuinely different real bottom photo entirely -- reproduced against
    the real product fixture during the Phase 27 investigation (measured
    depth 0.5168 instead of the correct ~0.46). Fixed via exact-duplicate
    exclusion in _disambiguate_top_bottom; this is the synthetic-fixture
    regression guard for that fix."""
    order = ["front", "back", "left", "right", "top", "top", "bottom"]
    result = assign_slots(_upload(order))
    resolved = _resolved_identity(order, result)
    diag = result["orientationDiagnostics"]["topBottom"]
    assert resolved["top"] == "top", resolved
    assert resolved["bottom"] == "bottom", resolved  # NOT the duplicate top
    assert diag["duplicatesOfTopExcluded"] == [order.index("top", order.index("top") + 1)], diag
    print(f"  [confirmed] duplicate top photo does not displace the real bottom: {resolved}, diag={diag}")


def main() -> int:
    tests = [
        test_canonical_six_photo_set,
        test_insufficient_standing_photos_flagged,
        test_extra_photos_reported_not_silently_dropped,
        test_all_flat_upload_does_not_crash,
        test_classify_bucket_boundary,
        test_standing_pairing_survives_interleaved_upload_order,
        test_top_bottom_disambiguation_via_protrusion_evidence,
        test_top_bottom_tie_falls_back_to_upload_order,
        test_axis_labeling_consistent_across_scrambled_orders,
        test_axis_labeling_falls_back_without_top_evidence,
        test_five_standing_photos_with_exact_duplicate_collapses_correctly,
        test_five_standing_photos_with_distinct_extra_selects_best_four_by_evidence,
        test_fewer_than_four_standing_photos_still_insufficient,
        test_exactly_four_standing_photos_selection_is_noop,
        test_three_flat_photos_selects_best_two_by_evidence,
        test_two_flat_photos_behavior_unchanged_by_generalization,
        test_duplicate_top_photo_does_not_displace_real_bottom,
    ]
    try:
        for t in tests:
            t()
        print("PASS: classify_views test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
