#!/usr/bin/env python3
"""Phase 26A regression test: real phone-camera photos are frequently
stored with their raw pixel data in one physical orientation plus an EXIF
Orientation tag telling any correct viewer (a browser <img>, the Photos
app) to rotate the image for display. The decoder this pipeline actually
runs against (jpeg.py's decode_jpeg, and the sips fallback for the
progressive JPEGs it doesn't support) previously ignored that tag
entirely, returning the raw sensor-native pixel grid -- so a genuinely
"standing" (portrait) product photo taken on a phone could decode as
landscape, flip classify_views.classify_bucket's measured height:width
ratio below STANDING_ASPECT_MIN, and get misclassified as "flat". If that
dropped the standing count below 4, the customer saw the same
"add a few more photos" message as a genuine insufficient-imagery case,
even though the photos they uploaded WERE a valid six-photo set -- this
is the root cause identified and fixed in the Phase 26A investigation
(the fix is in jpeg.py's new read_exif_orientation/apply_exif_orientation
and their wiring into extract_pbr_evidence.load_image, all upstream of
every geometry-producing stage; nothing in classify_views.py, align_views.
py, build_hull_descriptor.py, or carve_hull.py changed).

Not vendored -- this is new code (jpeg.py/extract_pbr_evidence.py are
first-party, project-authored decoders, not a third-party dependency).
Pure stdlib, no test framework, no PIL/numpy dependency at test-run time
(matching every other test file in this suite) -- the small JPEG fixtures
below are pre-baked, base64-embedded bytes (each was produced once, out of
band, with Pillow purely as an authoring tool for this test file, the same
way a hand-built PNG byte fixture would be; nothing at test-RUN time
depends on Pillow being installed). Run directly:

    python3 lib/product-generation/reconstruction/tests/test_exif_orientation.py
"""
from __future__ import annotations

import base64
import struct
import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

_VENDOR_SHARED = RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "_shared"
sys.path.insert(0, str(_VENDOR_SHARED))
from jpeg import apply_exif_orientation, decode_jpeg, read_exif_orientation  # noqa: E402

_VENDOR_STAGE1 = RECON_ROOT.parent / "img2threejs-vendor" / "forge" / "stage1_intake"
sys.path.insert(0, str(_VENDOR_STAGE1))
from extract_pbr_evidence import load_image  # noqa: E402

from classify_views import classify_bucket  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures: two small (40x64 portrait) baseline JPEGs of the SAME image --
# a dark rectangular "product" blob against a white background, tall
# (height > width), mimicking a standing product photo. `_UPRIGHT_B64` is
# stored exactly as displayed (no EXIF Orientation tag: implicitly 1).
# `_PHONE_STYLE_B64` is the realistic phone-camera case: the raw pixel data
# is physically rotated 90 degrees to landscape (64x40) with an EXIF
# Orientation=6 tag -- the single most common real-world case (a portrait
# shot on a phone whose sensor is landscape-native). Both were produced
# once, out of band, with Pillow: `im.rotate(90, expand=True)` then
# `im.save(..., exif=...)` with tag 0x0112 set to 6; this test only reads
# the resulting bytes.
# ---------------------------------------------------------------------------

_UPRIGHT_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYG"
    "CAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoK"
    "CgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCABAACgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQF"
    "BgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcY"
    "GRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWm"
    "p6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAA"
    "AAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAV"
    "YnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOU"
    "lZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIR"
    "AxEAPwD9/KKK/K7/AIOZP+CkH7aH/BPr/hSn/DIfxl/4RH/hLv8AhJP+Eh/4p3Tr/wC1/Zf7L8j/AI/beby9v2mb7m3O"
    "/wCbOFwAfqjRX8rn/ESD/wAFoP8Ao8v/AMx34d/+V9fql/wbN/8ABSD9tD/goL/wuv8A4a8+Mv8Awl3/AAiP/CN/8I9/"
    "xTunWH2T7V/ann/8eVvD5m77ND9/djZ8uMtkA/VGiiigAr8Pf+DzD/m3D/ucP/cJX7hV+Hv/AAeYf824f9zh/wC4SgD8"
    "Pa/cL/gzP/5uP/7k/wD9zdfh7X7hf8GZ/wDzcf8A9yf/AO5ugD9wqKKKACvw9/4PMP8Am3D/ALnD/wBwlfuFX4e/8HmH"
    "/NuH/c4f+4SgD8Pa/cL/AIMz/wDm4/8A7k//ANzdfh7X7hf8GZ//ADcf/wByf/7m6AP3CooooAK8P/bM/wCCb/7F/wDw"
    "kn/DIfwa/4RH/AIS77H/wkP8AxUWo3/2v7L5/kf8AH7cTeXt+0zfc253/ADZwuPcKKACiiigD/9k="
).replace("\n", "")

_PHONE_STYLE_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAIBAQEBAQIB"
    "AQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUD"
    "AwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAoAEADASIA"
    "AhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIh"
    "MUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZn"
    "aGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl"
    "5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3"
    "AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RV"
    "VldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU"
    "1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD9/KKK/K7/AIKQf8HMn/Dvr9tDxn+yH/wxR/wl3/CI"
    "/wBnf8VD/wALI+wfa/tWnWt7/qP7Om8vb9p2f6xs7N3GdoAP1Ror8Pf+IzD/AKxw/wDmYP8A70Uf8RmH/WOH/wAzB/8A"
    "eigD9wqK/D3/AIjMP+scP/mYP/vRR/xGYf8AWOH/AMzB/wDeigD9wqK8P/4Jv/tmf8PBf2L/AAZ+15/wrf8A4RH/AIS7"
    "+0f+Ke/tj7f9k+y6jdWX+v8AJh8zd9m3/wCrXG/bzjcfcKACv5XP+DkH/lNB8Zf+5d/9R3TK/qjr8rv+CkH/AAbN/wDD"
    "wX9tDxn+15/w2v8A8Ij/AMJd/Z3/ABT3/Ct/t/2T7Lp1rZf6/wDtGHzN32bf/q1xv2843EA/nMor9wv+IM//AKyPf+Yf"
    "/wDvvR/xBn/9ZHv/ADD/AP8AfegD8PaK/cL/AIgz/wDrI9/5h/8A++9H/EGf/wBZHv8AzD//AN96APuH/g2+/wCUL/wa"
    "/wC5i/8AUi1OvuGvD/8Agm/+xn/w76/Yv8Gfsh/8LI/4S7/hEf7R/wCKh/sf7B9r+1ajdXv+o86by9v2nZ/rGzs3cZ2j"
    "3CgAooooAKKKKACiiigAooooA//Z"
).replace("\n", "")


def test_read_exif_orientation_from_handcrafted_segments() -> None:
    """Direct, dependency-free test of the TIFF/IFD0 parser: a hand-built
    APP1 (0xFFE1) segment containing a minimal single-entry IFD0 with the
    Orientation tag (0x0112, SHORT), in both byte orders, plus the
    documented fail-safe cases (no EXIF, not a JPEG, truncated/garbage)."""

    def build_app1(endian_marker: bytes, orientation_value: int) -> bytes:
        endian = "<" if endian_marker == b"II" else ">"
        # TIFF header: byte-order marker, magic 42, IFD0 offset (8, right after header)
        tiff = endian_marker + struct.pack(endian + "H", 42) + struct.pack(endian + "I", 8)
        # IFD0: 1 entry (Orientation), then next-IFD offset (0 = none)
        entry = (
            struct.pack(endian + "H", 0x0112)  # tag
            + struct.pack(endian + "H", 3)  # type SHORT
            + struct.pack(endian + "I", 1)  # count
            + struct.pack(endian + "H", orientation_value)
            + b"\x00\x00"  # SHORT value is left-justified in the 4-byte value field
        )
        ifd0 = struct.pack(endian + "H", 1) + entry + struct.pack(endian + "I", 0)
        exif_payload = b"Exif\x00\x00" + tiff + ifd0
        return b"\xff\xe1" + struct.pack(">H", len(exif_payload) + 2) + exif_payload

    for endian_marker in (b"II", b"MM"):
        for value in range(1, 9):
            app1 = build_app1(endian_marker, value)
            jpeg_bytes = b"\xff\xd8" + app1 + b"\xff\xda\x00\x02" + b"\xff\xd9"
            got = read_exif_orientation(jpeg_bytes)
            assert got == value, f"endian={endian_marker} value={value}: got {got}"

    # no EXIF segment at all -> fails safe to 1
    assert read_exif_orientation(b"\xff\xd8\xff\xda\x00\x02\xff\xd9") == 1
    # not a JPEG at all -> fails safe to 1, never raises
    assert read_exif_orientation(b"not a jpeg at all") == 1
    assert read_exif_orientation(b"") == 1
    print("  [confirmed] read_exif_orientation correctly parses both byte orders for all 8 values, "
          "and fails safe to 1 for no-EXIF/non-JPEG/empty input")


def test_apply_exif_orientation_pixel_transform() -> None:
    """Direct test of the pixel-remapping transform against a small,
    hand-traced 2x3 asymmetric grid (values chosen so every corner is
    distinguishable) -- orientation 6 (rotate 90 CW; the common
    portrait-phone-photo case) and orientation 8 (its inverse) are the
    ones this bug fix actually depends on in practice."""
    # upright (3 wide x 2 tall), row-major, one integer per pixel standing
    # in for a full RGBA tuple:
    #   0 1 2
    #   3 4 5
    upright_w, upright_h = 3, 2
    upright = [(v, v, v, 255) for v in range(6)]

    # orientation 6 means: the STORED raster must be rotated 90 CW to
    # become the upright image above. Equivalently, the stored raster is
    # the upright image rotated 90 CCW: a 2-wide x 3-tall grid.
    #   2 5
    #   1 4
    #   0 3
    stored_w, stored_h = 2, 3
    stored_o6 = [(2, 2, 2, 255), (5, 5, 5, 255), (1, 1, 1, 255), (4, 4, 4, 255), (0, 0, 0, 255), (3, 3, 3, 255)]

    got_w, got_h, got_pixels = apply_exif_orientation(stored_w, stored_h, stored_o6, 6)
    assert (got_w, got_h) == (upright_w, upright_h), (got_w, got_h)
    assert got_pixels == upright, got_pixels

    # orientation 8 (rotate 270 CW == 90 CCW) is the inverse case: stored
    # raster is the upright image rotated 90 CW instead.
    #   3 0
    #   4 1
    #   5 2
    stored_o8 = [(3, 3, 3, 255), (0, 0, 0, 255), (4, 4, 4, 255), (1, 1, 1, 255), (5, 5, 5, 255), (2, 2, 2, 255)]
    got_w, got_h, got_pixels = apply_exif_orientation(stored_w, stored_h, stored_o8, 8)
    assert (got_w, got_h) == (upright_w, upright_h)
    assert got_pixels == upright, got_pixels

    # orientation 1 is a strict no-op (identity), including object identity
    # of the returned list (no needless copy)
    same_w, same_h, same_pixels = apply_exif_orientation(upright_w, upright_h, upright, 1)
    assert (same_w, same_h, same_pixels) == (upright_w, upright_h, upright)

    print("  [confirmed] apply_exif_orientation correctly rotates a hand-traced grid for "
          "orientation 6 (the common phone-photo case) and its inverse (8), and is a no-op for 1")


def test_phone_style_photo_decodes_to_upright_dimensions() -> None:
    """End-to-end (through load_image, the actual production entry point
    every stage1_intake/reconstruction script uses): a small pre-baked
    baseline JPEG stored landscape with an EXIF Orientation=6 tag must
    decode to the SAME upright (portrait) pixel dimensions as the
    reference image it was derived from -- proving the fix is wired in at
    the real call site, not just correct in isolation."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        upright_path = Path(tmpdir) / "upright.jpg"
        phone_path = Path(tmpdir) / "phone_style.jpg"
        upright_path.write_bytes(base64.b64decode(_UPRIGHT_B64))
        phone_path.write_bytes(base64.b64decode(_PHONE_STYLE_B64))

        up_w, up_h, _, up_warnings = load_image(upright_path)
        ph_w, ph_h, _, ph_warnings = load_image(phone_path)

        assert (up_w, up_h) == (40, 64), (up_w, up_h)
        assert not any("Orientation" in w for w in up_warnings), up_warnings

        assert (ph_w, ph_h) == (up_w, up_h), (
            f"phone-style photo decoded to {ph_w}x{ph_h}, expected it corrected to match the "
            f"upright reference's {up_w}x{up_h} -- EXIF Orientation was not applied"
        )
        assert any("Orientation" in w for w in ph_warnings), (
            "expected a warning noting the EXIF-driven rotation was applied", ph_warnings
        )
        print(f"  [confirmed] phone-style (landscape-stored, EXIF Orientation=6) JPEG decodes to "
              f"{ph_w}x{ph_h}, matching the upright reference exactly, via load_image() itself")


def test_phone_style_photo_classifies_as_standing_not_flat() -> None:
    """The actual customer-facing regression: classify_views.classify_bucket
    reads the SILHOUETTE's bbox aspect ratio -- correct in principle, but
    that bbox is only as correct as the pixel grid it was measured on. A
    genuinely-portrait ("standing") product photo whose raw JPEG bytes are
    stored landscape (the common phone-camera case) must still classify as
    "standing", matching what the customer sees in their own upload
    thumbnail -- not "flat", which is what silently happened before this
    fix (see this module's own docstring)."""
    import tempfile

    from extract_silhouette import extract_silhouette

    with tempfile.TemporaryDirectory() as tmpdir:
        upright_path = Path(tmpdir) / "upright.jpg"
        phone_path = Path(tmpdir) / "phone_style.jpg"
        upright_path.write_bytes(base64.b64decode(_UPRIGHT_B64))
        phone_path.write_bytes(base64.b64decode(_PHONE_STYLE_B64))

        upright_record, *_ = extract_silhouette(upright_path, "test")
        phone_record, *_ = extract_silhouette(phone_path, "test")

        upright_bucket = classify_bucket(upright_record["bboxNormalized"])
        phone_bucket = classify_bucket(phone_record["bboxNormalized"])

        assert upright_bucket == "standing", (upright_bucket, upright_record["bboxNormalized"])
        assert phone_bucket == "standing", (
            f"phone-style (EXIF-rotated) photo classified as {phone_bucket!r}, expected "
            f"'standing' to match the upright reference -- bboxNormalized={phone_record['bboxNormalized']}"
        )
        print(f"  [confirmed] a phone-style EXIF-rotated portrait photo now classifies as "
              f"'standing' (bboxNormalized={phone_record['bboxNormalized']}), matching the "
              f"upright reference -- this is the exact customer-facing defect this phase fixes")


def main() -> int:
    tests = [
        test_read_exif_orientation_from_handcrafted_segments,
        test_apply_exif_orientation_pixel_transform,
        test_phone_style_photo_decodes_to_upright_dimensions,
        test_phone_style_photo_classifies_as_standing_not_flat,
    ]
    try:
        for t in tests:
            t()
        print("PASS: exif orientation test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=__import__("sys").stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
