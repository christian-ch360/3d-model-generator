#!/usr/bin/env python3
"""Regression test for build_hull_descriptor.py's opposing-view fusion
(Phase 8): auto-detecting whichever mirror/flip of a secondary view best
agrees (by IoU) with the primary view, rather than assuming a fixed
chirality convention.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_opposing_view_fusion.py

These were originally verified ad hoc against a running dev server during
Phase 8's implementation; this formalizes the same two cases (an
asymmetric notch requiring a horizontal flip, and an identical pair
requiring no flip) as a standalone, repeatable check on the underlying
function directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from build_hull_descriptor import crop_and_resample_bool_grid, fuse_opposing  # noqa: E402
from extract_silhouette import extract_silhouette  # noqa: E402


def _make_notch_png(path: Path, notch_on_left: bool) -> None:
    import struct
    import zlib

    width, height = 300, 500

    def draw(x: int, y: int) -> tuple[int, int, int]:
        main_body = 80 < x < 220 and 60 < y < 440
        if notch_on_left:
            notch = 80 < x < 130 and 60 < y < 140
        else:
            notch = 170 < x < 220 and 60 < y < 140
        on = main_body and not notch
        return (30, 60, 120) if on else (255, 255, 255)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(draw(x, y))
    idat = zlib.compress(bytes(raw))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def test_asymmetric_notch_requires_flip_h(tmp_path: Path) -> None:
    front_png = tmp_path / "front.png"
    back_png = tmp_path / "back.png"
    _make_notch_png(front_png, notch_on_left=True)
    _make_notch_png(back_png, notch_on_left=False)  # true back photo of the same real notch: mirrored

    front_record, *_ = extract_silhouette(front_png, "front")
    back_record, *_ = extract_silhouette(back_png, "back")

    front_grid = crop_and_resample_bool_grid(front_record, 48)
    back_grid = crop_and_resample_bool_grid(back_record, 48)
    _, transform, score = fuse_opposing(front_grid, back_grid)

    assert transform == "flip-h", f"expected flip-h for a genuinely mirrored asymmetric pair, got {transform}"
    assert score > 0.9, f"expected high IoU once correctly aligned, got {score}"
    print(f"  [confirmed] asymmetric notch pair correctly detected flip-h (IoU {score:.4f})")


def test_identical_pair_requires_no_flip(tmp_path: Path) -> None:
    front_png = tmp_path / "front.png"
    _make_notch_png(front_png, notch_on_left=True)

    record_a, *_ = extract_silhouette(front_png, "front")
    record_b, *_ = extract_silhouette(front_png, "front")

    grid_a = crop_and_resample_bool_grid(record_a, 48)
    grid_b = crop_and_resample_bool_grid(record_b, 48)
    _, transform, score = fuse_opposing(grid_a, grid_b)

    assert transform == "identity", f"expected identity for an unmirrored identical pair, got {transform}"
    assert score == 1.0, f"expected perfect IoU for an identical pair, got {score}"
    print(f"  [confirmed] identical pair correctly detected identity (IoU {score:.4f})")


def main() -> int:
    import shutil
    import tempfile

    tmp_dir = Path(tempfile.mkdtemp(prefix="fusion_regression_"))
    try:
        test_asymmetric_notch_requires_flip_h(tmp_dir)
        test_identical_pair_requires_no_flip(tmp_dir)
        print("PASS: opposing-view fusion regression test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
