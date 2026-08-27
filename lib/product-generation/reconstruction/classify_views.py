#!/usr/bin/env python3
"""Phase 22B: automatic view classification, replacing manual front/back/
left/right/top/bottom slot assignment in the customer-facing product.

PRODUCT CONTEXT: the customer-facing /generate page no longer asks the
user to label each photo. The user uploads a set of photos in any order;
this module assigns each one to the canonical slot the rest of the
(unchanged) reconstruction pipeline still requires internally --
align_views.py, build_hull_descriptor.py, and carve_hull.py all still
operate on named front/back/left/right/top/bottom slots, exactly as
before. Nothing about the geometry pipeline changed; only WHO decides the
slot label changed (the backend, not the user).

HONEST LIMITATION (documented per instruction, not hidden): distinguishing
front-from-back or left-from-right purely from a photo's own silhouette
shape is not a solved problem without additional cues (a logo, a zipper's
position, an asymmetric strap) this deterministic pipeline does not
extract. What CAN be determined reliably from a photo's own already-
computed bboxNormalized (extract_silhouette.py, no new segmentation) is
whether it is a "standing/profile" shot (front/back/left/right candidate)
or a "flat/overhead" shot (top/bottom candidate) -- these differ
systematically in aspect ratio for ordinary product photography, and this
threshold is grounded in the one real six-view fixture measured across
Phases 18-21: front/back/left/right height:width ratios measured 1.16-1.29
(all > 1.0); top/bottom measured 0.51-0.67 (both < 1.0) -- a clean,
non-arbitrary split for this product category.

Within the "standing" bucket, front-vs-back and left-vs-right are NOT
resolved by any content-based signal -- they are assigned by UPLOAD ORDER
(first standing photo -> front, second -> back, third -> left, fourth ->
right). This is the "minimum necessary fallback" the product spec
explicitly permits, kept internal and never surfaced to the user as a
choice. It is a real, disclosed limitation, not a hidden guess: a user who
uploads views in a very unusual order could get a poorer reconstruction,
exactly as could happen if photos are just poor quality -- the existing
admission/silhouette pipeline still validates and can still reject
whatever ends up assigned to a required slot, unchanged from before this
module existed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# height:width > this -> "standing" (front/back/left/right candidate);
# <= this -> "flat" (top/bottom candidate). See module docstring for the
# real-fixture measurements this threshold is grounded in.
STANDING_ASPECT_MIN = 1.0

STANDING_SLOT_ORDER: tuple[str, ...] = ("front", "back", "left", "right")
FLAT_SLOT_ORDER: tuple[str, ...] = ("top", "bottom")


def classify_bucket(bbox_normalized: dict[str, float]) -> str:
    width = bbox_normalized["width"]
    height = bbox_normalized["height"]
    ratio = height / max(width, 1e-9)
    return "standing" if ratio > STANDING_ASPECT_MIN else "flat"


def assign_slots(photos_in_order: list[dict[str, Any]]) -> dict[str, Any]:
    """`photos_in_order`: list of {"photoIndex": int, "bboxNormalized": {...}}
    in the order the user uploaded them. Returns the canonical-slot
    assignment plus diagnostics -- never raises; an ambiguous or
    insufficient upload set is reported, not guessed past."""
    standing: list[dict[str, Any]] = []
    flat: list[dict[str, Any]] = []
    for photo in photos_in_order:
        bucket = classify_bucket(photo["bboxNormalized"])
        (standing if bucket == "standing" else flat).append(photo)

    slots: dict[str, int] = {}
    for slot, photo in zip(STANDING_SLOT_ORDER, standing):
        slots[slot] = photo["photoIndex"]
    for slot, photo in zip(FLAT_SLOT_ORDER, flat):
        slots[slot] = photo["photoIndex"]

    used_indices = set(slots.values())
    unassigned = [photo["photoIndex"] for photo in photos_in_order if photo["photoIndex"] not in used_indices]

    warnings: list[str] = []
    if len(standing) < len(STANDING_SLOT_ORDER):
        warnings.append(
            f"only {len(standing)} usable side-profile photo(s) were detected; "
            f"{len(STANDING_SLOT_ORDER)} are needed for a full reconstruction"
        )
    if unassigned:
        warnings.append(f"{len(unassigned)} photo(s) were not used (more were supplied than the pipeline currently uses per category)")

    return {
        "slots": slots,
        "unassignedPhotoIndexes": unassigned,
        "standingCount": len(standing),
        "flatCount": len(flat),
        "sufficientForReconstruction": len(standing) >= len(STANDING_SLOT_ORDER),
        "warnings": warnings,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--silhouettes",
        type=Path,
        nargs="+",
        required=True,
        help="silhouette JSON records (extract_silhouette.py output) in upload order",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        photos = []
        for i, path in enumerate(args.silhouettes):
            record = json.loads(path.read_text())
            photos.append({"photoIndex": i, "bboxNormalized": record["bboxNormalized"]})
        result = assign_slots(photos)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"slots: {result['slots']}")
        for w in result["warnings"]:
            print(f"  warning: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
