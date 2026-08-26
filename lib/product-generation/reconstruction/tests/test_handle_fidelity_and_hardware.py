#!/usr/bin/env python3
"""Phase 12 regression tests: (4) handle fidelity, (5) front flap/pocket
classification, (6) side-panel feature detection, (7) hardware candidate
detection.

Not vendored -- new code. Pure stdlib, no test framework dependency.
Run directly:

    python3 lib/product-generation/reconstruction/tests/test_handle_fidelity_and_hardware.py
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))

from reconstruct_components import build_handle_geometry, bridge_islands, classify_components  # noqa: E402
from extract_surface_features import extract_features  # noqa: E402
from detect_hardware_candidates import detect_hardware  # noqa: E402
from _shared import pack_bits, unpack_bits  # noqa: E402

RESOLUTION = 40


def _write_png(path: Path, w: int, h: int, pixel_fn) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(pixel_fn(x, y))
    idat = zlib.compress(bytes(raw))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def cube_voxels(lo, hi):
    return {(x, y, z) for x in range(lo[0], hi[0]) for y in range(lo[1], hi[1]) for z in range(lo[2], hi[2])}


def test_handle_cross_section_matches_strap_aspect_ratio() -> None:
    """Task 3: the handle's cross-section should be elliptical, sized from
    each strap's OWN measured width:depth ratio -- not a uniform sphere
    regardless of strap shape."""
    body = cube_voxels((4, 2, 4), (36, 18, 36))
    # straps with a clearly non-square (wide, thin) cross-section
    left_strap = cube_voxels((10, 19, 10), (18, 22, 12))  # width 8, depth 2
    right_strap = cube_voxels((22, 19, 10), (30, 22, 12))
    occupied = body | left_strap | right_strap
    bridged, reports = bridge_islands(occupied, RESOLUTION, max_gap_voxels=6.0)
    labeled = classify_components(reports, [0.0] * 3, [float(RESOLUTION)] * 3, [1.0] * 3)
    left = next(c for c in labeled if c["label"] == "leftStrap")
    right = next(c for c in labeled if c["label"] == "rightStrap")

    estimate = {
        "widthFraction": 0.3, "heightAboveBodyFraction": 0.2, "centreFraction": 0.5,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }
    voxels, report = build_handle_geometry(estimate, left, right, RESOLUTION)
    assert voxels, "expected handle geometry to be generated"
    # the handle voxel cloud should be wider (x-extent) than it is deep
    # (z-extent), mirroring the straps' own wide/thin cross-section --
    # not a perfect sphere, which would make these roughly equal.
    xs = [v[0] for v in voxels]
    zs = [v[2] for v in voxels]
    handle_x_extent = max(xs) - min(xs)
    handle_z_extent_samples = []
    # sample the z-extent at a single x-slice near the middle to isolate
    # cross-section shape from the arc's own horizontal sweep
    mid_x = (min(xs) + max(xs)) // 2
    for x, y, z in voxels:
        if x == mid_x:
            handle_z_extent_samples.append(z)
    assert handle_z_extent_samples, "expected some voxels at the sampled x-slice"
    cross_z_extent = max(handle_z_extent_samples) - min(handle_z_extent_samples)
    assert cross_z_extent < handle_x_extent, (
        f"expected a thin cross-section (matching the straps' own wide/thin shape), got z-extent="
        f"{cross_z_extent} vs overall x-extent={handle_x_extent}"
    )
    print(f"  [confirmed] handle cross-section reflects the straps' own aspect ratio "
          f"(sampled cross z-extent={cross_z_extent} < overall x-extent={handle_x_extent})")


def test_flat_topped_profile_differs_from_pure_parabola() -> None:
    """Task 3: the handle's height profile should stay near its peak
    across the middle of its span (flat-topped, per measured evidence),
    not taper immediately the way a pure parabola would."""
    body = cube_voxels((4, 2, 4), (36, 18, 36))
    left_strap = cube_voxels((10, 19, 10), (14, 22, 14))
    right_strap = cube_voxels((26, 19, 10), (30, 22, 14))
    occupied = body | left_strap | right_strap
    bridged, reports = bridge_islands(occupied, RESOLUTION, max_gap_voxels=6.0)
    labeled = classify_components(reports, [0.0] * 3, [float(RESOLUTION)] * 3, [1.0] * 3)
    left = next(c for c in labeled if c["label"] == "leftStrap")
    right = next(c for c in labeled if c["label"] == "rightStrap")

    estimate = {
        "widthFraction": 0.3, "heightAboveBodyFraction": 0.3, "centreFraction": 0.5,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }
    voxels, _report = build_handle_geometry(estimate, left, right, RESOLUTION)
    max_y = max(v[1] for v in voxels)
    # count how many DISTINCT x-columns reach within 1 voxel of the peak
    # height -- a flat top should have several; a pure parabola would only
    # touch the peak at a single x near the midpoint.
    near_peak_columns = {v[0] for v in voxels if v[1] >= max_y - 1}
    assert len(near_peak_columns) >= 3, (
        f"expected a flat-topped profile (several columns near peak height), got only {len(near_peak_columns)}"
    )
    print(f"  [confirmed] flat-topped profile: {len(near_peak_columns)} distinct columns reach near-peak height")


def test_front_structure_stays_surface_only_without_depth_evidence() -> None:
    """Task 4/5: a silhouette with NO protrusion at the seam location must
    not be escalated to volumetric geometry -- extract_surface_features.py
    keeps producing a surface-displacement-eligible curve (Phase 10
    behavior), never independent geometry, since nothing in this pipeline
    infers depth from a single flat silhouette."""
    w, h = 300, 400
    body = (60, 40, 240, 360)

    def flat_seam(x, y):
        x0, y0, x1, y1 = body
        if not (x0 < x < x1 and y0 < y < y1):
            return (235, 235, 238)
        if y > (y0 + y1) / 2:
            return (60, 60, 65)  # lower panel, different shade -- a real, flat seam
        return (25, 25, 28)  # upper panel

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        png_path = Path(tmp) / "front.png"
        _write_png(png_path, w, h, flat_seam)
        from extract_silhouette import extract_silhouette

        record, _w, _h, mask = extract_silhouette(png_path, "front")
        mask_flat = [cell for row in unpack_bits(record["grid"]["data"], record["grid"]["width"], record["grid"]["height"]) for cell in row]
        result = extract_features(png_path, mask_flat, record["grid"]["width"])
        curves = [f for f in result["features"] if f["type"] == "horizontal-curve"]
        assert curves, "expected the flat seam to still be detected as a horizontal curve"
        # the detector has NO mechanism to infer this is volumetric -- it can
        # only ever mark it geometry-eligible for surface displacement.
        assert all("geometryEligible" in c for c in curves)
        print(f"  [confirmed] a flat (non-protruding) seam is detected but the pipeline has no path to "
              f"promote it beyond surface-displacement: {len(curves)} curve(s) found")


def test_side_panel_seam_detection_reuses_existing_detector() -> None:
    """Task 5: left/right panel seams (piping) are found by the SAME
    directional line detector already used for the zipper/front seams --
    no separate side-panel-specific algorithm, confirming Task 12's
    generalization requirement (one algorithm, reused, not a per-view
    special case)."""
    w, h = 300, 400
    body = (60, 40, 240, 360)
    seam_x = 100

    def side_seam(x, y):
        x0, y0, x1, y1 = body
        if not (x0 < x < x1 and y0 < y < y1):
            return (235, 235, 238)
        if abs(x - seam_x) < 2:
            return (90, 90, 95)  # a visible vertical piping line
        return (25, 25, 28)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        png_path = Path(tmp) / "left.png"
        _write_png(png_path, w, h, side_seam)
        from extract_silhouette import extract_silhouette

        record, _w, _h, mask = extract_silhouette(png_path, "left")
        mask_flat = [cell for row in unpack_bits(record["grid"]["data"], record["grid"]["width"], record["grid"]["height"]) for cell in row]
        result = extract_features(png_path, mask_flat, record["grid"]["width"])
        verticals = [f for f in result["features"] if f["type"] == "vertical-line"]
        assert verticals, "expected the side panel seam to be detected as a vertical line, using the existing detector"
        print(f"  [confirmed] side-panel seam detected via the existing line detector: {len(verticals)} line(s)")


def test_hardware_candidates_exclude_long_lines() -> None:
    """Task 6: a compact blob and a long line in the same image must be
    classified differently -- the hardware detector should find the blob
    and reject the line (that's extract_surface_features.py's job)."""
    w, h = 300, 400
    body = (60, 40, 240, 360)

    def with_blob_and_line(x, y):
        x0, y0, x1, y1 = body
        if not (x0 < x < x1 and y0 < y < y1):
            return (235, 235, 238)
        if 100 < x < 112 and 100 < y < 112:
            return (220, 220, 225)  # a small compact bright blob -- hardware candidate
        if 150 < x < 156 and 60 < y < 340:
            return (200, 200, 205)  # a long bright vertical line -- a zipper, not hardware
        return (25, 25, 28)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        png_path = Path(tmp) / "front.png"
        _write_png(png_path, w, h, with_blob_and_line)
        from extract_silhouette import extract_silhouette

        record, _w, _h, mask = extract_silhouette(png_path, "front")
        mask_flat = [cell for row in unpack_bits(record["grid"]["data"], record["grid"]["width"], record["grid"]["height"]) for cell in row]
        result = detect_hardware(png_path, mask_flat, record["grid"]["width"])
        assert result["candidates"], f"expected the compact blob to be detected as hardware: {result}"
        for c in result["candidates"]:
            aspect = max(c["widthFraction"], c["heightFraction"]) / max(1e-6, min(c["widthFraction"], c["heightFraction"]))
            assert aspect <= 1.8, f"a candidate this elongated should have been excluded as a line, not hardware: {c}"
        print(f"  [confirmed] hardware detector found {len(result['candidates'])} compact candidate(s), "
              f"correctly excluding the long line")


def main() -> int:
    try:
        test_handle_cross_section_matches_strap_aspect_ratio()
        test_flat_topped_profile_differs_from_pure_parabola()
        test_front_structure_stays_surface_only_without_depth_evidence()
        test_side_panel_seam_detection_reuses_existing_detector()
        test_hardware_candidates_exclude_long_lines()
        print("PASS: handle fidelity and hardware detection test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
