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
        entry = {
            "widthFraction": round(width_fraction, 4),
            "mergeRowFraction": round(merge_fraction, 4),
            "centreFraction": round(centre, 4),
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
    straps.sort(key=lambda s: s["centreFraction"])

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
            }

    return {
        "straps": [{"widthFraction": s["widthFraction"], "mergeRowFraction": s["mergeRowFraction"], "centreFraction": s["centreFraction"]} for s in straps],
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
