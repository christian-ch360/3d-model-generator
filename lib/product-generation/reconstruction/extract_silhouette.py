#!/usr/bin/env python3
"""Phase 2 of the deterministic multi-view reconstruction pipeline: per-view
silhouette extraction.

Not vendored -- this is new code, but it deliberately reuses the same
foreground-segmentation primitives the admission gate already validated the
image against (forge/stage1_intake/extract_pbr_evidence.py), rather than
re-implementing background subtraction. An image that was admitted in
Phase 1 is, by construction, one this mask builder already handles well.

Output is a JSON silhouette record (bbox, coverage, centroid, aspect ratio,
and a low-resolution boolean grid of the mask for later phases -- view
alignment and visual-hull carving in Phase 3+ -- to consume without needing
to re-decode the source image) plus a black/white preview PNG for manual QA.

Pure Python stdlib, no PIL/numpy, matching the vendored scripts' constraint.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

_VENDOR_STAGE1 = Path(__file__).resolve().parent.parent / "img2threejs-vendor" / "forge" / "stage1_intake"
sys.path.insert(0, str(_VENDOR_STAGE1))
from extract_pbr_evidence import build_foreground_mask, load_image, write_png_rgb  # noqa: E402

GRID_SIZE = 128


def mask_bbox_px(width: int, height: int, mask: list[bool]) -> tuple[int, int, int, int]:
    """Tight pixel-space bbox of the foreground mask, no padding (Phase 3
    alignment needs the real extent, not the display-padded crop
    extract_pbr_evidence.mask_bbox produces for material sampling)."""
    xs: list[int] = []
    ys: list[int] = []
    for index, on in enumerate(mask):
        if on:
            ys.append(index // width)
            xs.append(index % width)
    if not xs or not ys:
        return (0, 0, width, height)
    return (min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)


def centroid_normalized(width: int, height: int, mask: list[bool]) -> tuple[float, float]:
    total = 0
    sum_x = 0
    sum_y = 0
    for index, on in enumerate(mask):
        if on:
            total += 1
            sum_x += index % width
            sum_y += index // width
    if total == 0:
        return (0.5, 0.5)
    return ((sum_x / total + 0.5) / width, (sum_y / total + 0.5) / height)


def resample_mask_grid(width: int, height: int, mask: list[bool], grid: int) -> list[bool]:
    """Nearest-neighbor downsample of the full-frame mask onto a grid x grid
    square, in the image's own normalized [0,1) coordinate space (not
    cropped to the bbox) -- so every view's grid shares the same frame and
    Phase 3 can compare/align them without re-deriving crops."""
    out: list[bool] = []
    for gy in range(grid):
        source_y = min(height - 1, int((gy + 0.5) * height / grid))
        for gx in range(grid):
            source_x = min(width - 1, int((gx + 0.5) * width / grid))
            out.append(mask[source_y * width + source_x])
    return out


def pack_bits(bits: list[bool]) -> str:
    byte_values = bytearray((len(bits) + 7) // 8)
    for i, bit in enumerate(bits):
        if bit:
            byte_values[i // 8] |= 1 << (i % 8)
    return base64.b64encode(bytes(byte_values)).decode("ascii")


def render_preview(path: Path, width: int, height: int, mask: list[bool]) -> None:
    rgb = bytearray(width * height * 3)
    for index, on in enumerate(mask):
        value = 0 if on else 255
        rgb[index * 3] = value
        rgb[index * 3 + 1] = value
        rgb[index * 3 + 2] = value
    write_png_rgb(path, width, height, bytes(rgb))


def extract_silhouette(image_path: Path, slot: str) -> tuple[dict[str, Any], int, int, list[bool]]:
    width, height, pixels, load_warnings = load_image(image_path)
    mask, mask_diag, mask_warnings = build_foreground_mask(width, height, pixels)

    bx, by, bw, bh = mask_bbox_px(width, height, mask)
    cx, cy = centroid_normalized(width, height, mask)
    grid = resample_mask_grid(width, height, mask, GRID_SIZE)

    record = {
        "slot": slot,
        "sourceWidth": width,
        "sourceHeight": height,
        "foregroundCoverage": mask_diag["foregroundCoverage"],
        "bbox": {"x": bx, "y": by, "width": bw, "height": bh},
        "bboxNormalized": {
            "x": round(bx / width, 4),
            "y": round(by / height, 4),
            "width": round(bw / width, 4),
            "height": round(bh / height, 4),
        },
        "centroidNormalized": {"x": round(cx, 4), "y": round(cy, 4)},
        "aspectRatio": round(bw / max(1, bh), 4),
        "grid": {
            "width": GRID_SIZE,
            "height": GRID_SIZE,
            "encoding": "base64-bitpacked-row-major",
            "data": pack_bits(grid),
        },
        "warnings": load_warnings + mask_warnings,
    }
    return record, width, height, mask


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--slot", required=True, help="view slot name (front/back/left/right/top/bottom)")
    parser.add_argument("--out", type=Path, required=True, help="path to write the silhouette JSON record")
    parser.add_argument("--preview", type=Path, default=None, help="optional path to write a black/white mask preview PNG")
    parser.add_argument("--json", action="store_true", help="also print the record to stdout")
    args = parser.parse_args(argv)

    try:
        image_path = args.image.expanduser().resolve()
        record, width, height, mask = extract_silhouette(image_path, args.slot)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False))

    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        render_preview(args.preview, width, height, mask)

    if args.json:
        print(json.dumps(record, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
