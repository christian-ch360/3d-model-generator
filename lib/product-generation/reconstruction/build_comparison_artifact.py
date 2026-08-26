#!/usr/bin/env python3
"""Phase 12 (Task 11): builds the six-view REFERENCE / GENERATED /
DIFFERENCE comparison artifact from a diagnose_reconstruction.py result.

Not vendored -- new code, and NOT part of the deterministic reconstruction
algorithm itself (silhouette extraction, feature detection, voxel carving,
and mesh generation all stay pure-stdlib throughout, unchanged) -- this is
a debug/test visualization tool only, the artifact the user explicitly
asked to be able to look at directly. It uses PIL purely to composite and
resize images for human viewing, the same scope of exception this project
has already made for its own ad-hoc visual debugging throughout Phases
9-12, never for anything that feeds back into the geometry.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

_RECON_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_RECON_ROOT))
from diagnose_reconstruction import diagnose  # noqa: E402

SLOTS = ("front", "back", "left", "right", "top", "bottom")


def _mask_to_image(mask: list[list[bool]], size: int, on_color=(40, 40, 45), off_color=(255, 255, 255)) -> Image.Image:
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            px[x, y] = on_color if mask[y][x] else off_color
    return img


def _diff_image(masks: dict[str, list[list[bool]]], size: int) -> Image.Image:
    img = Image.new("RGB", (size, size), (255, 255, 255))
    px = img.load()
    for y in range(size):
        for x in range(size):
            if masks["overlap"][y][x]:
                px[x, y] = (210, 210, 215)  # both agree
            elif masks["missing"][y][x]:
                px[x, y] = (220, 50, 50)  # photo has it, mesh doesn't
            elif masks["excess"][y][x]:
                px[x, y] = (50, 130, 220)  # mesh has it, photo doesn't
    return img


def build_artifact(diagnostic: dict[str, Any], reference_dir: Path, out_path: Path, cell_size: int = 180) -> None:
    pad, label_h, cols = 10, 20, 3
    width = cols * cell_size + (cols + 1) * pad
    height = len(SLOTS) * (cell_size + label_h + pad) + pad

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, header in enumerate(("REFERENCE", "GENERATED", "DIFFERENCE (red=missing, blue=excess)")):
        draw.text((pad + i * (cell_size + pad), 2), header, fill=(0, 0, 0))

    for row, slot in enumerate(SLOTS):
        y0 = label_h + row * (cell_size + label_h + pad) + pad
        masks = diagnostic["_projectionMasks"].get(slot, {}).get("masks")
        if masks is None:
            continue
        size = len(masks["mesh"])

        ref_path = reference_dir / f"{slot}.png"
        ref_img = Image.open(ref_path).convert("RGB") if ref_path.exists() else Image.new("RGB", (size, size), (240, 240, 240))
        ref_img.thumbnail((cell_size, cell_size))
        ref_canvas = Image.new("RGB", (cell_size, cell_size), (255, 255, 255))
        ref_canvas.paste(ref_img, ((cell_size - ref_img.width) // 2, (cell_size - ref_img.height) // 2))

        gen_img = _mask_to_image(masks["mesh"], size).resize((cell_size, cell_size), Image.NEAREST)
        diff_img = _diff_image(masks, size).resize((cell_size, cell_size), Image.NEAREST)

        canvas.paste(ref_canvas, (pad, y0))
        canvas.paste(gen_img, (pad * 2 + cell_size, y0))
        canvas.paste(diff_img, (pad * 3 + cell_size * 2, y0))
        draw.text((pad, y0 - label_h + 2), slot.upper(), fill=(0, 0, 0))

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
        for slot in SLOTS:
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
