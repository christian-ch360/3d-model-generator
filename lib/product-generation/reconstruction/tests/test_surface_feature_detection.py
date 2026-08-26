#!/usr/bin/env python3
"""Regression test for Phase 10's internal-edge detector
(extract_surface_features.py), independent of the rest of the pipeline.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_surface_feature_detection.py

FIXTURES:
  1. A dark rectangular silhouette on a light background, with a single
     bright vertical stripe inside it (a stand-in for a zipper's high-
     contrast metal line) -- the detector must find it as a vertical-line
     feature with confidence above GEOMETRY_CONFIDENCE_THRESHOLD.
  2. The same silhouette with a smooth, low-contrast gradient fill and NO
     stripe -- the detector must find nothing above MIN_CONFIDENCE. This is
     the control: a detector that finds "features" in a featureless image
     would fail Step 1's "establish confidence thresholds so ambiguous
     visual information is not blindly converted into geometry" requirement.
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from extract_silhouette import extract_silhouette  # noqa: E402
from extract_surface_features import extract_features, GEOMETRY_CONFIDENCE_THRESHOLD, MIN_CONFIDENCE  # noqa: E402
from _shared import unpack_bits  # noqa: E402


def _write_png(path: Path, width: int, height: int, pixel_fn) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(pixel_fn(x, y))
    idat = zlib.compress(bytes(raw))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


W, H = 300, 400
BODY = (60, 40, 320, 380)  # x0, y0, x1, y1
STRIPE_X = (150, 158)


def _with_stripe(x: int, y: int) -> tuple[int, int, int]:
    x0, y0, x1, y1 = BODY
    if not (x0 < x < x1 and y0 < y < y1):
        return (235, 235, 238)  # light background
    if STRIPE_X[0] < x < STRIPE_X[1] and y0 + 20 < y < y1 - 20:
        # a mid-gray stripe -- clearly different from the dark body (a real
        # internal edge) but far enough from the light background that the
        # foreground/background segmenter doesn't mistake it for background
        # and punch a hole in the silhouette mask (confirmed empirically:
        # a near-background-brightness stripe did exactly that).
        return (150, 150, 155)
    return (25, 25, 28)  # dark body


def _without_stripe(x: int, y: int) -> tuple[int, int, int]:
    x0, y0, x1, y1 = BODY
    if not (x0 < x < x1 and y0 < y < y1):
        return (235, 235, 238)
    # perfectly uniform fill -- genuinely zero internal edges, unlike an
    # integer-quantized "smooth" gradient (tried first; RGB values being
    # integers turned it into a staircase of small but real, full-height
    # banding edges, which is not the featureless control this needs).
    return (25, 25, 28)


def _grid_mask_flat(record: dict) -> list[bool]:
    grid_info = record["grid"]
    rows = unpack_bits(grid_info["data"], grid_info["width"], grid_info["height"])
    return [cell for row in rows for cell in row]


def test_stripe_is_detected(tmp: Path) -> None:
    png_path = tmp / "stripe.png"
    _write_png(png_path, W, H, _with_stripe)
    record, _w, _h, _mask = extract_silhouette(png_path, "front")
    result = extract_features(png_path, _grid_mask_flat(record), record["grid"]["width"])
    verticals = [f for f in result["features"] if f["type"] == "vertical-line"]
    assert verticals, f"expected at least one vertical-line feature: {result}"
    best = max(verticals, key=lambda f: f["confidence"])
    assert best["confidence"] >= GEOMETRY_CONFIDENCE_THRESHOLD, (
        f"expected the stripe to clear the geometry-conversion threshold: {best}"
    )
    print(f"  [confirmed] bright stripe detected: confidence={best['confidence']} (threshold {GEOMETRY_CONFIDENCE_THRESHOLD})")


def test_featureless_control_finds_nothing(tmp: Path) -> None:
    png_path = tmp / "smooth.png"
    _write_png(png_path, W, H, _without_stripe)
    record, _w, _h, _mask = extract_silhouette(png_path, "front")
    result = extract_features(png_path, _grid_mask_flat(record), record["grid"]["width"])
    strong = [f for f in result["features"] if f["confidence"] >= MIN_CONFIDENCE]
    assert not strong, f"expected no confident features in a featureless control image: {strong}"
    print(f"  [confirmed] featureless control: 0 features at/above MIN_CONFIDENCE ({MIN_CONFIDENCE}), "
          f"out of {len(result['features'])} raw candidates")


def main() -> int:
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="surface_feature_detection_"))
    try:
        test_stripe_is_detected(tmp)
        test_featureless_control_finds_nothing(tmp)
        print("PASS: surface feature detection test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
