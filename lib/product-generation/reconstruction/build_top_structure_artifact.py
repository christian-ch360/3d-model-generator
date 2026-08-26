#!/usr/bin/env python3
"""Phase 13 (Task 14, mandatory): builds a focused REFERENCE / GENERATED /
DIFFERENCE crop around the handle/strap/top-body region specifically --
the region this phase's own mandate ("close the largest geometric
discrepancy identified by Phase 12") targets -- for front and back (the
views this pipeline treats as reliable geometry signal; see
diagnose_reconstruction.py's CAMERA_UNCERTAIN_VIEWS).

Not vendored -- new code, and NOT part of the deterministic reconstruction
algorithm itself (unchanged: silhouette extraction, feature detection,
voxel carving, and mesh generation all stay pure-stdlib) -- this is a
debug/visualization tool only, built on top of the same
diagnose_reconstruction.py output build_comparison_artifact.py already
uses, cropped and enlarged to the top region instead of showing the whole
object.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

_RECON_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_RECON_ROOT))
from diagnose_reconstruction import diagnose  # noqa: E402

SLOTS = ("front", "back")
# how much of the object's own top, by row fraction, to crop into -- wide
# enough to show the handle, both strap tips, and the transition into the
# main body in one frame, not tuned to any one product's own proportions.
TOP_CROP_FRACTION = 0.35


def _crop_mask(mask: list[list[bool]], row_fraction: float) -> list[list[bool]]:
    rows = max(1, round(len(mask) * row_fraction))
    return [row[:] for row in mask[:rows]]


def _mask_to_image(mask: list[list[bool]], on_color=(40, 40, 45), off_color=(255, 255, 255)) -> Image.Image:
    h = len(mask)
    w = len(mask[0]) if h else 0
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = on_color if mask[y][x] else off_color
    return img


def _diff_image(masks: dict[str, list[list[bool]]]) -> Image.Image:
    h = len(masks["overlap"])
    w = len(masks["overlap"][0]) if h else 0
    img = Image.new("RGB", (w, h), (255, 255, 255))
    px = img.load()
    for y in range(h):
        for x in range(w):
            if masks["overlap"][y][x]:
                px[x, y] = (210, 210, 215)
            elif masks["missing"][y][x]:
                px[x, y] = (220, 50, 50)  # photo has it, mesh doesn't
            elif masks["excess"][y][x]:
                px[x, y] = (50, 130, 220)  # mesh has it, photo doesn't
    return img


def build_artifact(
    diagnostic: dict[str, Any],
    reference_dir: Path,
    out_path: Path,
    cell_width: int = 320,
    row_fraction: float = TOP_CROP_FRACTION,
) -> None:
    pad, label_h, cols = 10, 20, 3
    cell_height = cell_width  # square cells; the crop itself is the top slice, not a re-aspect of it
    width = cols * cell_width + (cols + 1) * pad
    height = len(SLOTS) * (cell_height + label_h + pad) + pad + label_h

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 2), f"TOP STRUCTURE (top {round(row_fraction * 100)}% of the object) -- Phase 13", fill=(0, 0, 0))
    header_y = label_h + 2
    for i, header in enumerate(("REFERENCE", "GENERATED", "DIFFERENCE (red=missing, blue=excess)")):
        draw.text((pad + i * (cell_width + pad), header_y), header, fill=(0, 0, 0))

    for row, slot in enumerate(SLOTS):
        y0 = 2 * label_h + row * (cell_height + label_h + pad) + pad
        masks = diagnostic["_projectionMasks"].get(slot, {}).get("masks")
        if masks is None:
            continue
        mesh_crop = _crop_mask(masks["mesh"], row_fraction)
        photo_crop = _crop_mask(masks["photo"], row_fraction)
        overlap_crop = _crop_mask(masks["overlap"], row_fraction)
        missing_crop = _crop_mask(masks["missing"], row_fraction)
        excess_crop = _crop_mask(masks["excess"], row_fraction)
        crop_h = len(mesh_crop)
        crop_w = len(mesh_crop[0]) if crop_h else 1

        ref_path = reference_dir / f"{slot}.png"
        if ref_path.exists():
            ref_img = Image.open(ref_path).convert("RGB")
            ref_img = ref_img.crop((0, 0, ref_img.width, round(ref_img.height * row_fraction)))
        else:
            ref_img = Image.new("RGB", (crop_w, crop_h), (240, 240, 240))
        ref_img = ref_img.resize((cell_width, cell_height), Image.LANCZOS)

        gen_img = _mask_to_image(mesh_crop).resize((cell_width, cell_height), Image.NEAREST)
        diff_img = _diff_image({"overlap": overlap_crop, "missing": missing_crop, "excess": excess_crop}).resize(
            (cell_width, cell_height), Image.NEAREST
        )

        canvas.paste(ref_img, (pad, y0))
        canvas.paste(gen_img, (pad * 2 + cell_width, y0))
        canvas.paste(diff_img, (pad * 3 + cell_width * 2, y0))
        draw.text((pad, y0 - label_h + 2), slot.upper(), fill=(0, 0, 0))

        del photo_crop  # only used implicitly via the diff masks above

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main(argv: list[str]) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--carve-summary", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--silhouettes-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True, help="directory containing <slot>.png reference photos")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        mesh = json.loads(args.mesh.read_text())
        descriptor = json.loads(args.descriptor.read_text())
        carve_summary = json.loads(args.carve_summary.read_text())
        alignment = json.loads(args.alignment.read_text())
        records = {}
        for slot in ("front", "back", "left", "right", "top", "bottom"):
            path = args.silhouettes_dir / f"{slot}.json"
            if path.exists():
                records[slot] = json.loads(path.read_text())
        diagnostic = diagnose(mesh, descriptor, carve_summary, alignment, records)
        build_artifact(diagnostic, args.reference_dir, args.out)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
