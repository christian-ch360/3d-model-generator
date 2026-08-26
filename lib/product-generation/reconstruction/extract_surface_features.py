#!/usr/bin/env python3
"""Phase 10: detect strong, long, internal image features (zipper lines,
panel/flap seams) that a binary silhouette mask cannot see, because they
never change the object's outer boundary.

Not vendored -- new code, but reuses the vendored decoding/luma primitives
(load_image, srgb_luma from extract_pbr_evidence.py) rather than adding a
second image-decoding path, and reuses extract_silhouette.py's own
GRID_SIZE/full-frame-normalized convention so this module's output lines up
cell-for-cell with the silhouette mask already computed for the same view.

WHY A DIRECTIONAL SCAN, NOT A GENERAL HOUGH TRANSFORM: the real features
this pipeline needs to recover -- a zipper, a panel seam -- run close to
vertical or close to horizontal in ordinary product photography (the object
is shot upright, and panel seams follow the object's own vertical/horizontal
construction lines). A full generalized Hough transform handles arbitrary
angles but costs an extra dimension of search; a directional column/row
scan finds the same long, confident lines this pipeline actually needs at a
fraction of the pure-Python cost, and is easier to reason about (Step 1's
"do not treat every texture/shadow edge as geometry" requirement needs a
transparent confidence calculation, not a black-box accumulator).

CONFIDENCE, NOT CERTAINTY: every candidate carries a confidence in [0, 1]
derived from the image's OWN internal-gradient statistics (never an
absolute magic number, so a dim photo and a bright photo are judged on the
same relative scale) and how much of the object's own extent the candidate
actually spans (a real seam runs the length of the panel; a shadow or
texture edge usually doesn't). Two thresholds apply: MIN_CONFIDENCE (below
this, discarded entirely -- not even reported) and
GEOMETRY_CONFIDENCE_THRESHOLD (below this, reported but never converted to
mesh geometry -- "if a deterministic technique cannot reliably infer a
feature, mark it uncertain and leave it unchanged").
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import unpack_bits  # noqa: E402

_VENDOR_STAGE1 = Path(__file__).resolve().parent.parent / "img2threejs-vendor" / "forge" / "stage1_intake"
sys.path.insert(0, str(_VENDOR_STAGE1))
from extract_pbr_evidence import load_image, srgb_luma  # noqa: E402

GRID_SIZE = 128  # matches extract_silhouette.py's GRID_SIZE exactly -- see module docstring.
ERODE_MARGIN = 3  # cells excluded from the mask edge, so the silhouette's own outline is never a candidate.

MIN_CONFIDENCE = 0.35
GEOMETRY_CONFIDENCE_THRESHOLD = 0.55

# A vertical line's gradient points mostly horizontally; this is the
# max |sin| of the angle between the gradient and the horizontal axis
# still counted as "vertical-edge-like." Loose enough to tolerate the
# gentle waviness of a real photographed seam, tight enough to reject
# diagonal texture noise (the snake/croc leather grain).
ORIENTATION_TOLERANCE = 0.5

# How many grid cells a candidate line/curve must span, as a fraction of
# the object's own bbox extent along that axis, to count as "long" rather
# than a short local texture edge.
MIN_SPAN_FRACTION = 0.35


def _grayscale_grid(width: int, height: int, pixels: list[tuple[int, int, int, int]], grid: int) -> list[list[float]]:
    """Box-downsample luma onto a grid x grid square in the image's own
    full-frame [0,1) space -- same convention as resample_mask_grid, so
    this lines up cell-for-cell with the silhouette mask grid."""
    out: list[list[float]] = []
    for gy in range(grid):
        y0 = int(gy * height / grid)
        y1 = max(y0 + 1, int((gy + 1) * height / grid))
        row: list[float] = []
        for gx in range(grid):
            x0 = int(gx * width / grid)
            x1 = max(x0 + 1, int((gx + 1) * width / grid))
            total = 0.0
            count = 0
            for py in range(y0, min(y1, height)):
                base = py * width
                for px in range(x0, min(x1, width)):
                    r, g, b, _a = pixels[base + px]
                    total += srgb_luma((r, g, b))
                    count += 1
            row.append(total / count if count else 0.0)
        out.append(row)
    return out


def _erode_mask(mask: list[list[bool]], grid: int, margin: int) -> list[list[bool]]:
    if margin <= 0:
        return mask
    eroded = [[False] * grid for _ in range(grid)]
    for y in range(grid):
        for x in range(grid):
            if not mask[y][x]:
                continue
            ok = True
            for dy in range(-margin, margin + 1):
                ny = y + dy
                if ny < 0 or ny >= grid or not mask[ny][x]:
                    ok = False
                    break
            if ok:
                for dx in range(-margin, margin + 1):
                    nx = x + dx
                    if nx < 0 or nx >= grid or not mask[y][nx]:
                        ok = False
                        break
            eroded[y][x] = ok
    return eroded


def _sobel(luma: list[list[float]], grid: int) -> tuple[list[list[float]], list[list[float]]]:
    """Returns (magnitude, orientation) grids. orientation is the angle (radians)
    of the gradient vector; edges perpendicular to gradient direction."""
    magnitude = [[0.0] * grid for _ in range(grid)]
    orientation = [[0.0] * grid for _ in range(grid)]
    for y in range(1, grid - 1):
        for x in range(1, grid - 1):
            gx = (
                luma[y - 1][x + 1] + 2 * luma[y][x + 1] + luma[y + 1][x + 1]
                - luma[y - 1][x - 1] - 2 * luma[y][x - 1] - luma[y + 1][x - 1]
            )
            gy = (
                luma[y + 1][x - 1] + 2 * luma[y + 1][x] + luma[y + 1][x + 1]
                - luma[y - 1][x - 1] - 2 * luma[y - 1][x] - luma[y - 1][x + 1]
            )
            magnitude[y][x] = math.hypot(gx, gy)
            orientation[y][x] = math.atan2(gy, gx)
    return magnitude, orientation


def _gradient_stats(magnitude: list[list[float]], mask: list[list[bool]], grid: int) -> tuple[float, float]:
    values = [magnitude[y][x] for y in range(grid) for x in range(grid) if mask[y][x]]
    if not values:
        return 0.0, 0.0
    values.sort()
    mean = sum(values) / len(values)
    p90 = values[int(0.9 * (len(values) - 1))]
    return mean, max(p90, 1e-6)


def _is_vertical_edge(theta: float, tolerance: float) -> bool:
    # gradient of a vertical edge points mostly along x (horizontal): sin(theta) small
    return abs(math.sin(theta)) < tolerance


def _is_horizontal_edge(theta: float, tolerance: float) -> bool:
    # gradient of a horizontal edge points mostly along y (vertical): cos(theta) small
    return abs(math.cos(theta)) < tolerance


def _mask_row_range(mask: list[list[bool]], grid: int) -> tuple[int, int]:
    rows = [y for y in range(grid) if any(mask[y])]
    return (min(rows), max(rows)) if rows else (0, grid - 1)


def _mask_col_range(mask: list[list[bool]], grid: int) -> tuple[int, int]:
    cols = [x for x in range(grid) if any(mask[y][x] for y in range(grid))]
    return (min(cols), max(cols)) if cols else (0, grid - 1)


def _find_vertical_lines(
    magnitude: list[list[float]], orientation: list[list[float]], mask: list[list[bool]], grid: int, p90: float
) -> list[dict[str, Any]]:
    """A zipper's own alternating metal-teeth pattern regularly interrupts
    the vertical gradient orientation along its length, so the meaningful
    span is "first hit row to last hit row" within a column, not the
    single longest UNBROKEN run (which a plain smooth seam has, but a
    zipper usually doesn't). `coverage` (hit rows / span) still rejects
    two coincidentally-aligned but unrelated edges far apart in the same
    column, which a naive min/max span alone would wrongly accept."""
    row_lo, row_hi = _mask_row_range(mask, grid)
    span_needed = MIN_SPAN_FRACTION * max(1, row_hi - row_lo)

    col_strength: list[float] = [0.0] * grid
    col_hit_rows: list[list[int]] = [[] for _ in range(grid)]
    for x in range(grid):
        for y in range(grid):
            hit = mask[y][x] and _is_vertical_edge(orientation[y][x], ORIENTATION_TOLERANCE) and magnitude[y][x] > 0.5 * p90
            if hit:
                col_strength[x] += magnitude[y][x]
                col_hit_rows[x].append(y)

    candidates: list[dict[str, Any]] = []
    used_cols: set[int] = set()
    order = sorted(range(grid), key=lambda x: col_strength[x], reverse=True)
    for x in order:
        if x in used_cols or not col_hit_rows[x]:
            continue
        hits = col_hit_rows[x]
        row_range = (min(hits), max(hits))
        length = row_range[1] - row_range[0]
        coverage = len(hits) / max(1, length)
        if length < span_needed or coverage < 0.25:
            continue
        # suppress neighboring columns that are really the same physical line
        for nx in range(max(0, x - 2), min(grid, x + 3)):
            used_cols.add(nx)
        confidence = _line_confidence(length, row_hi - row_lo, col_strength[x], p90)
        if confidence < MIN_CONFIDENCE:
            continue
        candidates.append(
            {
                "type": "vertical-line",
                "column": x,
                "rowRange": list(row_range),
                "points": [[x / grid, row_range[0] / grid], [x / grid, row_range[1] / grid]],
                "confidence": confidence,
                "strength": round(col_strength[x], 4),
                "coverage": round(coverage, 4),
            }
        )
    return candidates


def _stable_row_range(mask: list[list[bool]], grid: int, row_lo: int, row_hi: int) -> tuple[int, int]:
    """Rows where the silhouette is close to its own maximum width -- i.e.
    the object's main, non-tapered/non-notched cross-section. A seam
    search seeded outside this range tends to lock onto the outline itself
    near a strap gap or a tapered top/bottom, not a real internal feature;
    this is a self-calibrating exclusion (no fixed pixel margin to tune
    per-product) since it's derived from the silhouette's own shape."""
    row_width = [sum(1 for x in range(grid) if mask[y][x]) for y in range(grid)]
    max_width = max(row_width) if row_width else 0
    if max_width <= 0:
        return row_lo, row_hi
    # 0.97, not 0.85: a row right at the notch-to-body transition can
    # already reach ~95% of max width while still carrying residual
    # outline-kink gradient from the transition itself (confirmed
    # empirically -- a looser threshold let a few transition rows through,
    # which out-scored the real internal seam because a silhouette kink is
    # higher-contrast than a same-color leather-panel seam). A few extra
    # rows of margin past the first qualifying row clears the transition
    # band entirely.
    stable_rows = [y for y in range(row_lo, row_hi + 1) if row_width[y] >= 0.97 * max_width]
    if not stable_rows:
        return row_lo, row_hi
    margin = 4
    return (min(stable_rows) + margin, max(stable_rows) - margin) if max(stable_rows) - min(stable_rows) > 2 * margin else (min(stable_rows), max(stable_rows))


def _find_horizontal_curve(
    magnitude: list[list[float]], orientation: list[list[float]], mask: list[list[bool]], grid: int, p90: float
) -> dict[str, Any] | None:
    col_lo, col_hi = _mask_col_range(mask, grid)
    row_lo, row_hi = _mask_row_range(mask, grid)
    stable_lo, stable_hi = _stable_row_range(mask, grid, row_lo, row_hi)
    span_needed = MIN_SPAN_FRACTION * max(1, col_hi - col_lo)

    row_strength: list[float] = [0.0] * grid
    for y in range(stable_lo, stable_hi + 1):
        for x in range(col_lo, col_hi + 1):
            if mask[y][x] and _is_horizontal_edge(orientation[y][x], ORIENTATION_TOLERANCE) and magnitude[y][x] > 0.5 * p90:
                row_strength[y] += magnitude[y][x]

    if not any(row_strength):
        return None
    start_row = max(range(stable_lo, stable_hi + 1), key=lambda y: row_strength[y])
    if row_strength[start_row] <= 0:
        return None

    # greedy curve trace outward from the strongest row, column by column
    search_window = 3
    points_by_col: dict[int, int] = {start_row_col(start_row, mask, grid, col_lo, col_hi): start_row}

    def best_row_near(x: int, near_row: int) -> int | None:
        best_y, best_val = None, 0.0
        # clamped to the stable range, not the full object range: the trace
        # must not be allowed to wander back into a notched/tapered region
        # near the top or bottom, which is exactly where a spurious outline
        # kink (not a real internal seam) lives.
        for y in range(max(stable_lo, near_row - search_window), min(stable_hi, near_row + search_window) + 1):
            if not mask[y][x] or not _is_horizontal_edge(orientation[y][x], ORIENTATION_TOLERANCE):
                continue
            if magnitude[y][x] > best_val:
                best_val, best_y = magnitude[y][x], y
        return best_y

    start_col = start_row_col(start_row, mask, grid, col_lo, col_hi)
    current_row = start_row
    covered_cols = 1
    total_strength = magnitude[start_row][start_col]
    curve_points: list[tuple[int, int]] = [(start_col, start_row)]
    for x in range(start_col + 1, col_hi + 1):
        candidate = best_row_near(x, current_row)
        if candidate is None:
            break
        curve_points.append((x, candidate))
        current_row = candidate
        covered_cols += 1
        total_strength += magnitude[candidate][x]
    current_row = start_row
    for x in range(start_col - 1, col_lo - 1, -1):
        candidate = best_row_near(x, current_row)
        if candidate is None:
            break
        curve_points.insert(0, (x, candidate))
        current_row = candidate
        covered_cols += 1
        total_strength += magnitude[candidate][x]

    span = curve_points[-1][0] - curve_points[0][0] if len(curve_points) > 1 else 0
    if span < span_needed:
        return None
    confidence = _line_confidence(span, col_hi - col_lo, total_strength, p90)
    if confidence < MIN_CONFIDENCE:
        return None
    return {
        "type": "horizontal-curve",
        "points": [[x / grid, y / grid] for x, y in curve_points],
        "confidence": confidence,
        "strength": round(total_strength, 4),
    }


def start_row_col(start_row: int, mask: list[list[bool]], grid: int, col_lo: int, col_hi: int) -> int:
    """The column nearest the object's own horizontal centre that is
    foreground at start_row -- an arbitrary but stable seed column."""
    centre = (col_lo + col_hi) // 2
    for offset in range(grid):
        for x in (centre - offset, centre + offset):
            if col_lo <= x <= col_hi and mask[start_row][x]:
                return x
    return centre


def _line_confidence(length: float, extent: float, strength: float, p90: float) -> float:
    span_fraction = min(1.0, length / max(1, extent))
    strength_fraction = min(1.0, strength / (length * p90 * 2)) if length > 0 else 0.0
    return round(max(0.0, min(1.0, 0.5 * span_fraction + 0.5 * strength_fraction)), 4)


def _along_line_variance(luma: list[list[float]], grid: int, column: int, row_range: list[int]) -> float:
    values = [luma[y][column] for y in range(row_range[0], row_range[1] + 1) if 0 <= y < grid]
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def classify_vertical_line(luma: list[list[float]], grid: int, candidate: dict[str, Any]) -> str:
    column, row_range = candidate["column"], candidate["rowRange"]
    on_line = _along_line_variance(luma, grid, column, row_range)
    offset = min(grid - 1, column + 4)
    beside = _along_line_variance(luma, grid, offset, row_range)
    # a zipper's alternating teeth produce markedly higher along-line
    # variance than a smooth seam edge -- a real, principled discriminator,
    # not a guess.
    return "zipper" if on_line > 3.0 * max(beside, 1e-6) else "seam"


def extract_features(image_path: Path, mask_grid_flat: list[bool], grid: int = GRID_SIZE) -> dict[str, Any]:
    width, height, pixels, _warnings = load_image(image_path)
    luma = _grayscale_grid(width, height, pixels, grid)
    mask = [mask_grid_flat[y * grid:(y + 1) * grid] for y in range(grid)]
    mask = _erode_mask(mask, grid, ERODE_MARGIN)
    magnitude, orientation = _sobel(luma, grid)
    _mean, p90 = _gradient_stats(magnitude, mask, grid)

    features: list[dict[str, Any]] = []
    for candidate in _find_vertical_lines(magnitude, orientation, mask, grid, p90):
        candidate["classification"] = classify_vertical_line(luma, grid, candidate)
        candidate["geometryEligible"] = candidate["confidence"] >= GEOMETRY_CONFIDENCE_THRESHOLD
        features.append(candidate)

    curve = _find_horizontal_curve(magnitude, orientation, mask, grid, p90)
    if curve is not None:
        curve["classification"] = "panel-boundary"
        curve["geometryEligible"] = curve["confidence"] >= GEOMETRY_CONFIDENCE_THRESHOLD
        features.append(curve)

    return {"features": features, "gridSize": grid}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--silhouette", type=Path, required=True, help="the view's own <slot>.json silhouette record (for the mask grid)")
    parser.add_argument("--slot", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        record = json.loads(args.silhouette.read_text())
        grid_info = record["grid"]
        mask_flat_2d = unpack_bits(grid_info["data"], grid_info["width"], grid_info["height"])
        mask_flat = [cell for row in mask_flat_2d for cell in row]
        result = extract_features(args.image.expanduser().resolve(), mask_flat, grid_info["width"])
        result["slot"] = args.slot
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
