#!/usr/bin/env python3
"""Phase 11: detect the handle and straps as distinct silhouette
protrusions, from each view's RAW (pre-fusion) mask -- not the descriptor's
fused mask.

Not vendored -- new code.

ROOT CAUSE THIS ADDRESSES: `build_hull_descriptor.py`'s opposing-view
fusion (`fuse_opposing`) ANDs front's and back's masks together on the
assumption that a real feature agrees in both views. Reading front.json's
and back.json's own RAW masks directly (not the descriptor) shows the
handle IS present in both -- but as genuinely DIFFERENT shapes (front: a
wide arch that persists to about row 14 of its own bbox; back: a narrow
"tent" that closes by row 8-9). AND-ing two different-shaped silhouettes
together destroys whichever is narrower at each row -- confirmed by
reading the actual descriptor mask, which is already solid by row 8, well
before either raw view's own signal disappears. The fix is not a better
fusion or a higher resolution: it is reading each view's own raw mask
directly, the same way extract_surface_features.py already does for
zipper/seam detection, and cross-checking across views AFTER independent
detection rather than before.

METHOD: per-row connected-segment tracking in the object's own top region
(where straps and handle live). A STRAP is a segment that starts near the
very top of the bbox, is wide, and stays wide as it descends. A HANDLE is
the segment BETWEEN the two strap segments: on this class of product it
starts as a narrow arc (top of the loop) and widens as it descends toward
its base, then merges into the neighboring straps/body -- the row where it
merges is read as "height above the body," its own width just before
merging as "width," and the columns where it meets its neighbors as
candidate attachment points. This is silhouette-protrusion + narrow-width +
connected-component analysis, run on real per-view pixel data, not assumed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import unpack_bits  # noqa: E402

# how far down the object's own bbox to look for strap/handle protrusions --
# generous enough to capture a handle that merges later than expected, but
# bounded so the main body's own width doesn't get mistaken for a "strap".
TOP_REGION_FRACTION = 0.35

MIN_STRAP_WIDTH_FRACTION = 0.10  # of the object's own bbox width
MAX_HANDLE_WIDTH_FRACTION = 0.35  # a handle segment narrower than this, relative to the body


def _row_segments(mask_row: list[bool]) -> list[tuple[int, int]]:
    """Contiguous foreground runs in one row, as (start, end_inclusive)."""
    segments: list[tuple[int, int]] = []
    start = None
    for x, on in enumerate(mask_row):
        if on and start is None:
            start = x
        elif not on and start is not None:
            segments.append((start, x - 1))
            start = None
    if start is not None:
        segments.append((start, len(mask_row) - 1))
    return segments


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _find_split_events(row_segments: list[list[tuple[int, int]]], bbox_w: int) -> list[dict[str, Any]]:
    """Phase 17 (Task 2/3): finds every row where a SINGLE segment overlaps
    TWO OR MORE segments in the next row -- a real, unambiguous parent blob
    dividing into separate legs. The ordinary best-overlap thread-tracker
    (used elsewhere in this module for straps/handle-material continuity)
    only ever continues ONE child as "the same thread", silently discarding
    the fact the other child(ren) came from that exact same parent -- this
    is a SEPARATE, independent pass over the same row data specifically to
    recover that discarded evidence, not a replacement for the tracker.

    Confirmed against the real fixture: back.json's own row 1 is a single
    6px-wide, near-centred blob; row 2 shows it has become two separate
    legs. The parent's own row-1 width/position IS real handle-tip
    evidence -- the current tracker just never reports it again once the
    split happens. Front's own raw mask never exhibits this pattern (its
    straps are already separate from row 1), which is exactly why front's
    handle-material detection already worked and back's didn't."""
    events: list[dict[str, Any]] = []
    for row_index in range(len(row_segments) - 1):
        this_row = row_segments[row_index]
        next_row = row_segments[row_index + 1]
        for parent in this_row:
            children = [seg for seg in next_row if _overlaps(parent, seg)]
            if len(children) >= 2:
                width = parent[1] - parent[0] + 1
                centre = (parent[0] + parent[1]) / 2 / bbox_w if bbox_w else 0.5
                events.append(
                    {
                        "row": row_index,
                        "parentSegment": list(parent),
                        "childSegments": [list(c) for c in children],
                        "widthFraction": round(width / bbox_w, 4) if bbox_w else 0.0,
                        "centreFraction": round(centre, 4),
                    }
                )
    return events


def detect_protrusions(record: dict[str, Any]) -> dict[str, Any]:
    """Returns {straps: [...], handle: {...} | None} in the view's own
    bbox-normalized [0,1] frame -- reusable directly by the same alignment
    machinery Phase 9/10 already use for world-frame conversion."""
    grid_info = record["grid"]
    full_mask = unpack_bits(grid_info["data"], grid_info["width"], grid_info["height"])
    bbox = record["bboxNormalized"]
    grid = grid_info["width"]
    x0 = int(bbox["x"] * grid)
    x1 = max(x0 + 1, int((bbox["x"] + bbox["width"]) * grid))
    y0 = int(bbox["y"] * grid)
    bbox_h = max(1, int(bbox["height"] * grid))
    bbox_w = x1 - x0
    max_row = min(grid - y0, int(bbox_h * TOP_REGION_FRACTION))

    rows = [full_mask[y0 + dy][x0:x1] for dy in range(max_row)]
    row_segments = [_row_segments(row) for row in rows]

    # thread active segments row-to-row by column overlap
    threads: list[dict[str, Any]] = []  # each: {segments: [(row, start, end)], alive: bool}
    active: list[int] = []  # index into threads, one per currently-tracked segment
    for row_index, segments in enumerate(row_segments):
        matched = [False] * len(segments)
        new_active: list[int] = []
        for thread_index in active:
            last_row, last_start, last_end = threads[thread_index]["segments"][-1]
            best = None
            best_overlap = -1
            for seg_index, seg in enumerate(segments):
                if matched[seg_index]:
                    continue
                if _overlaps((last_start, last_end), seg):
                    overlap = min(last_end, seg[1]) - max(last_start, seg[0])
                    if overlap > best_overlap:
                        best, best_overlap = seg_index, overlap
            if best is not None:
                threads[thread_index]["segments"].append((row_index, *segments[best]))
                matched[best] = True
                new_active.append(thread_index)
        for seg_index, seg in enumerate(segments):
            if not matched[seg_index]:
                threads.append({"segments": [(row_index, *seg)]})
                new_active.append(len(threads) - 1)
        active = new_active

    # a thread that starts within the first couple of rows (visible from
    # very near the object's own top edge -- row 0 itself is sometimes
    # blank due to antialiasing/bbox rounding at the object's true top
    # pixel) and survives at least 2 rows is a real protrusion candidate,
    # not noise.
    candidates = [t for t in threads if t["segments"][0][0] <= 2 and len(t["segments"]) >= 2]

    def width_of(thread: dict[str, Any], row_i: int) -> int:
        _row, s, e = thread["segments"][row_i]
        return e - s + 1

    straps = []
    # Phase 13 (Task 3): the handle's own MATERIAL width -- as opposed to
    # the gap-between-straps width already tracked below -- was never
    # measured at all; build_handle_geometry had no choice but to span a
    # solid tube across the FULL strap-to-strap distance, filling in real
    # negative space the photo shows as open on both sides of the loop's
    # own tip. Traced via the projection diagnostic: front's real row-1
    # silhouette is three separate blobs (left strap tip, then a gap, then
    # a narrow ~5px central blob -- the loop's own tip -- then a gap, then
    # the right strap tip), not one continuous elevated span. That central
    # blob is already tracked here as an ordinary thread (the same
    # candidate-thread tracking used for straps) -- it just fails the
    # strap test because it stays near-centre rather than off to one side,
    # so it was being silently discarded. Reusing it directly, the same
    # way a strap's own width is read from its thread, gives the handle's
    # real material width instead of assuming it fills the whole gap.
    handle_material_candidates: list[dict[str, Any]] = []
    for thread in candidates:
        first_width = width_of(thread, 0)
        # not just the first row's width: some products show the strap
        # already wide at the very top (this bag's front view), others show
        # it narrowing to a point at the top and WIDENING as it descends
        # (this bag's own back view) -- both are real strap profiles, so the
        # width test uses whichever row is widest across the whole thread,
        # not just row 0.
        # exclude rows where the thread has already absorbed most of the
        # object's own width -- that's the thread merging into the general
        # body, not the strap's own width. The row where its width is
        # closest to that "pure own width" measurement is also the most
        # representative row for its POSITION -- consistent with the width
        # figure, rather than the first row (which can be a near-centre
        # apex point for a strap profile that only diverges outward as it
        # descends -- this bag's own back view) or the last row (which may
        # already be merging into neighboring material).
        widths_per_row = [width_of(thread, i) for i in range(len(thread["segments"]))]
        plausible = [(i, w) for i, w in enumerate(widths_per_row) if w < 0.5 * bbox_w]
        if plausible:
            max_width = max(w for _i, w in plausible)
            representative_row = max(plausible, key=lambda item: item[1])[0]
        else:
            max_width = widths_per_row[0]
            representative_row = 0
        width_fraction = max_width / bbox_w if bbox_w else 0.0
        merge_row = thread["segments"][-1][0]
        merge_fraction = merge_row / max_row if max_row else 1.0
        _row, rep_s, rep_e = thread["segments"][representative_row]
        centre = (rep_s + rep_e) / 2 / bbox_w if bbox_w else 0.5
        # Phase 13 (Task 5/7): how far above the object's own top edge this
        # strap's OWN material is already visible -- traced via the
        # projection diagnostic: front's real row-1 silhouette shows both
        # strap tips elevated almost as high as the handle's own tip (the
        # strap thread starts within the first 1-2 scanned rows, same as
        # the handle-material thread above), but the 3D CARVED strap
        # component's own bbox tops out several rows lower -- the same
        # opposing-view-fusion signal loss Phase 11 already fixed for the
        # handle, just never applied to the straps' own vertical extent.
        # Converted to the same top-region-fraction frame as
        # heightAboveBodyFraction, from the FIRST row this thread is
        # tracked (near the object's own top), not the last.
        tip_row = thread["segments"][0][0]
        tip_height_above_body_fraction = round(((max_row - tip_row) / max_row) * TOP_REGION_FRACTION, 4) if max_row else 0.0
        entry = {
            "widthFraction": round(width_fraction, 4),
            "mergeRowFraction": round(merge_fraction, 4),
            "centreFraction": round(centre, 4),
            "tipHeightAboveBodyFraction": tip_height_above_body_fraction,
            "segments": thread["segments"],
        }
        # a strap sits toward one side, not centred (that's the handle's
        # own position) -- but some real strap profiles start near-centre
        # at a narrow apex and diverge outward as they descend (this bag's
        # own back view), so "off-centre" is checked across the thread's
        # WHOLE history, not just its first row.
        max_deviation = max(
            abs((s + e) / 2 / bbox_w - 0.5) if bbox_w else 0.0 for (_row, s, e) in thread["segments"]
        )
        off_centre = max_deviation > 0.15
        sustained = len(thread["segments"]) >= 3
        if width_fraction >= MIN_STRAP_WIDTH_FRACTION and off_centre and sustained:
            straps.append(entry)
        elif not off_centre and first_width > 0 and (first_width / bbox_w if bbox_w else 0.0) <= MAX_HANDLE_WIDTH_FRACTION:
            # near-centre, narrow, visible from the object's own top edge --
            # exactly the loop-tip's own signature, not a strap candidate.
            # Phase 15 (Task 1/2): this thread's OWN start row, converted
            # the SAME way straps' own tipHeightAboveBodyFraction is --
            # traced directly against the real photo (not assumed): the
            # handle-material thread and BOTH strap threads start at the
            # SAME row (row 1 of the scanned region, on the real fixture),
            # meaning the handle's own peak sits at essentially the SAME
            # height as the strap tips, not the ~16% ABOVE them that the
            # gap-closure-based heightAboveBodyFraction below was being
            # used to imply -- that field measures how tall the NEGATIVE
            # SPACE (gap) persists before the object goes solid, a
            # different physical quantity from "how high the handle's own
            # material rises above the strap's own top", conflated in
            # Phase 11-14. This is the correct measurement for the latter.
            material_tip_row = thread["segments"][0][0]
            material_height_above_body_fraction = (
                round(((max_row - material_tip_row) / max_row) * TOP_REGION_FRACTION, 4) if max_row else 0.0
            )
            handle_material_candidates.append(
                {
                    "widthFraction": round(first_width / bbox_w, 4) if bbox_w else 0.0,
                    "centreFraction": round(centre, 4),
                    "heightAboveBodyFraction": material_height_above_body_fraction,
                }
            )
    straps.sort(key=lambda s: s["centreFraction"])
    # narrowest near-centre candidate is the most representative of the
    # loop's own TIP (the widest rows of that same thread are already
    # picked up by the gap-width profile below as it widens/merges).
    handle_material = min(handle_material_candidates, key=lambda c: c["widthFraction"]) if handle_material_candidates else None
    handle_material_source = "thread" if handle_material is not None else None

    # Phase 17 (Task 2/3): evidence recovery -- when the off-centre-thread
    # method above found nothing (this view's own handle tip got absorbed
    # into one of its two diverging legs before it could be classified as
    # "not off-centre"; confirmed directly on the real fixture's back.json),
    # recover the same measurement from the split-event pass instead. Only
    # used as a FALLBACK, never overriding a thread-based measurement that
    # already exists, and only when the recovered blob is itself handle-
    # like (narrow, near-centre) -- a wide or off-centre split is a body
    # seam or something else, not a handle tip.
    if handle_material is None:
        split_events = _find_split_events(row_segments, bbox_w)
        candidates = [
            e for e in split_events
            if e["row"] <= 2
            and e["widthFraction"] <= MAX_HANDLE_WIDTH_FRACTION
            and abs(e["centreFraction"] - 0.5) <= 0.15
        ]
        if candidates:
            earliest = min(candidates, key=lambda e: e["row"])
            recovered_row = earliest["row"]
            recovered_height_above_body_fraction = (
                round(((max_row - recovered_row) / max_row) * TOP_REGION_FRACTION, 4) if max_row else 0.0
            )
            handle_material = {
                "widthFraction": earliest["widthFraction"],
                "centreFraction": earliest["centreFraction"],
                "heightAboveBodyFraction": recovered_height_above_body_fraction,
            }
            handle_material_source = "split_event_recovery"

    # The handle is NOT tracked as its own thread: its silhouette splits
    # asymmetrically as it descends (confirmed on the real photos -- one
    # side merges into its neighboring strap several rows before the
    # other), so thread-tracking through that split is fragile. Far more
    # robust: once the two straps are known, the handle is simply
    # whatever gap of BACKGROUND sits between them, row by row. Its width
    # is that gap's width near the object's own top edge; its "height
    # above body" is the row at which that gap fully closes (the two
    # straps' own silhouettes -- or material genuinely belonging to the
    # handle -- become one continuous foreground run).
    handle = None
    if len(straps) >= 2:
        left_strap, right_strap = straps[0], straps[1]
        left_start_col = left_strap["segments"][0][1]
        right_start_col = right_strap["segments"][0][2]
        first_gap_width: float | None = None
        merge_row = max_row
        # Phase 12: the FULL per-row gap-width profile, not just its first
        # value -- lets build_handle_geometry trace an actual measured
        # curve (the handle's own real cross-section-height shape) instead
        # of assuming a pure parabola.
        width_profile: list[tuple[float, float]] = []

        for row_index, segments in enumerate(row_segments):
            # the segment that currently contains (or is nearest to) each
            # strap's own known starting column -- tracks that strap's own
            # silhouette forward without needing a full thread object.
            def nearest(segments: list[tuple[int, int]], col: int) -> tuple[int, int] | None:
                containing = [seg for seg in segments if seg[0] <= col <= seg[1]]
                if containing:
                    return containing[0]
                if not segments:
                    return None
                return min(segments, key=lambda seg: min(abs(seg[0] - col), abs(seg[1] - col)))

            if not segments:
                continue  # a leading blank row (antialiasing at the object's true top edge) -- not a merge
            left_seg = nearest(segments, left_start_col)
            right_seg = nearest(segments, right_start_col)
            if left_seg is None or right_seg is None:
                break
            if left_seg == right_seg:
                # the two straps' own segments have become one continuous
                # run -- the handle (or whatever filled the gap) has fully
                # merged into the body by this row.
                merge_row = row_index
                break
            gap_width = right_seg[0] - left_seg[1] - 1
            if first_gap_width is None:
                first_gap_width = max(0, gap_width)
            gap_centre = (right_seg[0] + left_seg[1]) / 2 / bbox_w if bbox_w else 0.5
            width_profile.append(
                (round(row_index / max_row, 4) if max_row else 0.0, round(max(0, gap_width) / bbox_w, 4) if bbox_w else 0.0, round(gap_centre, 4))
            )

        if first_gap_width is not None and first_gap_width > 0:
            handle = {
                "widthFraction": round(first_gap_width / bbox_w, 4) if bbox_w else 0.0,
                "heightAboveBodyFraction": round((merge_row / max_row) * TOP_REGION_FRACTION, 4) if max_row else 0.0,
                "centreFraction": round((left_strap["centreFraction"] + right_strap["centreFraction"]) / 2, 4),
                # (rowFraction within the scanned top region, gapWidthFraction
                # of body width, gapCentreFraction) per row -- the measured
                # profile a curve can be traced through, not assumed.
                "widthProfile": width_profile,
                # Phase 13 (Task 3): the loop-tip's own measured material
                # width/position, distinct from widthFraction above (which
                # is the GAP between the straps, not the handle's own
                # substance) -- None when no separate near-centre thread was
                # found (e.g. the handle merges into the gap-closure signal
                # too quickly to track as its own thread), reported honestly
                # rather than assumed equal to the gap.
                "materialWidthFraction": handle_material["widthFraction"] if handle_material else None,
                "materialCentreFraction": handle_material["centreFraction"] if handle_material else None,
                # Phase 15: the handle's own peak height above the strap
                # tops, distinct from heightAboveBodyFraction above (which
                # measures the negative-space gap's own depth, not the
                # handle material's own height) -- None when no separate
                # thread was found for it.
                "materialHeightAboveBodyFraction": handle_material["heightAboveBodyFraction"] if handle_material else None,
                "source": "gap_tracking",
            }

    # Phase 17 (Task 2/6): the gap-tracking path above can fail ENTIRELY
    # (not just its materialWidthFraction sub-measurement) when the two
    # "straps" it anchors on are themselves contaminated remnants of the
    # same split blob (confirmed on the real fixture: back's own two
    # thread anchors both derive from the SAME row-1 undivided blob, so
    # `nearest()` finds the identical segment for both anchor columns at
    # row 1 and the loop reads that as an immediate, spurious full merge
    # before any real gap is ever measured -- this is exactly why back's
    # handle came back None, not because back's photo lacks the evidence).
    # When that happens, the split-event recovery above is the only
    # surviving measurement of the handle's own material -- used directly,
    # clearly labeled by its own provenance, not blended in as if it were
    # gap-tracking evidence.
    if handle is None and handle_material is not None and handle_material_source == "split_event_recovery":
        handle = {
            "widthFraction": handle_material["widthFraction"],
            "heightAboveBodyFraction": handle_material["heightAboveBodyFraction"],
            "centreFraction": handle_material["centreFraction"],
            "widthProfile": [],
            "materialWidthFraction": handle_material["widthFraction"],
            "materialCentreFraction": handle_material["centreFraction"],
            "materialHeightAboveBodyFraction": handle_material["heightAboveBodyFraction"],
            "source": "split_event_recovery",
        }

    return {
        "straps": [
            {
                "widthFraction": s["widthFraction"],
                "mergeRowFraction": s["mergeRowFraction"],
                "centreFraction": s["centreFraction"],
                "tipHeightAboveBodyFraction": s["tipHeightAboveBodyFraction"],
            }
            for s in straps
        ],
        "handle": handle,
    }


def main(argv: list[str]) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("silhouette", type=Path, help="a <slot>.json silhouette record from extract_silhouette.py")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        record = json.loads(args.silhouette.read_text())
        result = detect_protrusions(record)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"straps: {len(result['straps'])}")
        for s in result["straps"]:
            print(f"  {s}")
        print(f"handle: {result['handle']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
