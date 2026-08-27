#!/usr/bin/env python3
"""Phase 22B regression tests for classify_views.py: (A) canonical six-photo
set classifies as expected (matching the real fixture's own measured
aspect ratios), (B) fewer than 4 standing photos is flagged insufficient,
(C) extra photos beyond the 4+2 the pipeline uses are reported as
unassigned rather than silently dropped without a trace, (D) order is
preserved for slot assignment within each bucket, (E) an all-flat upload
(no standing photos at all) is handled without crashing.

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_classify_views.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from classify_views import assign_slots, classify_bucket  # noqa: E402

# Real-fixture-derived bboxNormalized width/height (Phases 18-21).
REAL_BBOX = {
    "front": {"width": 0.5714, "height": 0.7372},
    "back": {"width": 0.576, "height": 0.708},
    "left": {"width": 0.6356, "height": 0.7435},
    "right": {"width": 0.6529, "height": 0.7574},
    "top": {"width": 0.5868, "height": 0.3913},
    "bottom": {"width": 0.7086, "height": 0.3587},
}


def _photo(index: int, slot_like: str) -> dict:
    return {"photoIndex": index, "bboxNormalized": REAL_BBOX[slot_like]}


def test_canonical_six_photo_set() -> None:
    # uploaded in a DELIBERATELY scrambled order -- classification must not
    # depend on the user uploading in front/back/left/right/top/bottom order.
    photos = [_photo(0, "left"), _photo(1, "top"), _photo(2, "front"), _photo(3, "bottom"), _photo(4, "right"), _photo(5, "back")]
    result = assign_slots(photos)
    assert result["sufficientForReconstruction"] is True, result
    assert result["standingCount"] == 4, result
    assert result["flatCount"] == 2, result
    assert set(result["slots"].keys()) == {"front", "back", "left", "right", "top", "bottom"}, result
    assert not result["warnings"], result
    print(f"  [confirmed] scrambled six-photo upload -> slots={result['slots']}, no warnings")


def test_four_standing_only() -> None:
    photos = [_photo(0, "front"), _photo(1, "back"), _photo(2, "left"), _photo(3, "right")]
    result = assign_slots(photos)
    assert result["sufficientForReconstruction"] is True
    assert "top" not in result["slots"] and "bottom" not in result["slots"]
    assert not result["warnings"]
    print(f"  [confirmed] 4 standing-only photos -> sufficient, slots={result['slots']}")


def test_insufficient_standing_photos_flagged() -> None:
    photos = [_photo(0, "front"), _photo(1, "back"), _photo(2, "top")]
    result = assign_slots(photos)
    assert result["sufficientForReconstruction"] is False
    assert any("usable side-profile" in w for w in result["warnings"])
    print(f"  [confirmed] only 2 standing photos -> flagged insufficient: {result['warnings']}")


def test_extra_photos_reported_not_silently_dropped() -> None:
    photos = [
        _photo(0, "front"), _photo(1, "back"), _photo(2, "left"), _photo(3, "right"),
        _photo(4, "top"), _photo(5, "bottom"),
        _photo(6, "front"),  # a 7th, extra standing-bucket photo
    ]
    result = assign_slots(photos)
    assert result["unassignedPhotoIndexes"] == [6], result
    assert any("were not used" in w for w in result["warnings"])
    print(f"  [confirmed] 7th extra photo -> unassigned={result['unassignedPhotoIndexes']}, reported in warnings")


def test_order_preserved_within_bucket() -> None:
    # two standing photos uploaded in a specific order must map to front
    # then back in THAT order, not resorted.
    photos = [_photo(0, "right"), _photo(1, "left"), _photo(2, "back"), _photo(3, "front")]
    result = assign_slots(photos)
    assert result["slots"]["front"] == 0  # first uploaded standing photo -> "front" slot
    assert result["slots"]["back"] == 1
    assert result["slots"]["left"] == 2
    assert result["slots"]["right"] == 3
    print(f"  [confirmed] slot assignment follows upload order, not content: {result['slots']}")


def test_all_flat_upload_does_not_crash() -> None:
    photos = [_photo(0, "top"), _photo(1, "bottom")]
    result = assign_slots(photos)
    assert result["sufficientForReconstruction"] is False
    assert result["standingCount"] == 0
    assert result["flatCount"] == 2
    print(f"  [confirmed] all-flat upload (no standing photos) -> no crash, correctly insufficient")


def test_classify_bucket_boundary() -> None:
    assert classify_bucket({"width": 1.0, "height": 1.01}) == "standing"
    assert classify_bucket({"width": 1.0, "height": 1.0}) == "flat"  # exactly 1.0 is NOT > threshold
    assert classify_bucket({"width": 1.0, "height": 0.99}) == "flat"
    print("  [confirmed] classify_bucket boundary at ratio=1.0 behaves as documented")


def main() -> int:
    tests = [
        test_canonical_six_photo_set,
        test_four_standing_only,
        test_insufficient_standing_photos_flagged,
        test_extra_photos_reported_not_silently_dropped,
        test_order_preserved_within_bucket,
        test_all_flat_upload_does_not_crash,
        test_classify_bucket_boundary,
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
