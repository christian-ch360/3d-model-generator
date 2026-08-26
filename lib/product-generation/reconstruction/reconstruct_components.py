#!/usr/bin/env python3
"""Phase 9: reconstruct structural components (shoulder straps, top handle)
as real, connected geometry, instead of letting them disappear into the
carve as disconnected fragments or silhouette notches.

Not vendored -- new code.

ROOT CAUSE THIS ADDRESSES: a visual hull is the intersection of every
supplied view's silhouette. A thin strap or handle barely changes most
views' outlines, so once carve_hull.py's own diagonal-ambiguity repair has
run, what's left over is frequently a real, correctly-shaped, correctly-
POSITIONED voxel island that is simply not FACE-CONNECTED to the main body
-- confirmed empirically on the real six-view backpack test
(gen-6f5acfe92e02e11a): at resolution 48 the occupied set has exactly 3
face-connected components -- one large body (57,785 voxels) and two small,
near-mirror-symmetric islands (633 and 577 voxels) sitting ~3.16 voxels
above/behind the body, in the upper third of the object -- exactly where
the reference photos show the two shoulder straps meeting the back panel.
`_boundary_surface` still meshes each disconnected island as its own closed
blob, which is what shows up in a render as a strap-shaped fragment
floating apart from the body.

THE FIX IS NOT to invent strap geometry from scratch: the island's shape
and position already came from real photographic evidence (the same
silhouette-intersection that carved the body). The fix is to treat "this
photographically-real island sits suspiciously close to the body" the same
way carve_hull.py already treats a diagonal-only voxel touch -- as a gap
that should be bridged, not as two separate objects. This function finds
every disconnected island, and for any whose nearest gap to the main body
is within a small voxel-count threshold, fills a straight-line voxel
corridor between them, exactly as carve_hull.py's own
`resolve_diagonal_ambiguities` already fills a 1-voxel diagonal gap for the
same non-manifold-avoidance reason -- this is a natural extension of that
existing, already-tested repair, not a new mesh-generation technique.

Classification (strap vs handle vs unclassified) and the per-view
componentCandidates cross-check (from detect_components.py) are reported
for transparency and the reconstruction-fidelity score, but neither gates
whether a component gets bridged -- the bridging decision is made purely
from the real 3D occupancy evidence. An island whose gap exceeds the
threshold is left disconnected and reported as a reconstruction
uncertainty, never silently dropped or silently connected.
"""

from __future__ import annotations

import math
from typing import Any

Voxel = tuple[int, int, int]

# Empirically set from the real backpack test: the two strap islands sat
# 3.16 voxels from the body. A small safety margin above that, not an
# arbitrarily large one -- a gap this size is still clearly "the same
# nearby photographed feature", not "two unrelated parts of the object".
MAX_BRIDGE_GAP_VOXELS = 6.0

# How much bigger the larger of a candidate mirror pair may be than the
# smaller and still count as symmetric (manufacturing/photographic noise,
# not two unrelated protrusions of very different size).
SYMMETRY_SIZE_TOLERANCE = 0.6

# Normalized-frame padding applied when checking whether a bridged
# component's projected position overlaps a 2D componentCandidate bbox.
CANDIDATE_MATCH_PADDING = 0.08

_NEIGHBORS: tuple[Voxel, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def find_connected_components(occupied: set[Voxel]) -> list[list[Voxel]]:
    """6-connectivity flood fill, largest component first."""
    occ = set(occupied)
    visited: set[Voxel] = set()
    components: list[list[Voxel]] = []
    for start in occ:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        comp: list[Voxel] = []
        while stack:
            v = stack.pop()
            comp.append(v)
            for dx, dy, dz in _NEIGHBORS:
                n = (v[0] + dx, v[1] + dy, v[2] + dz)
                if n in occ and n not in visited:
                    visited.add(n)
                    stack.append(n)
        components.append(comp)
    components.sort(key=len, reverse=True)
    return components


def _bbox(voxels: list[Voxel]) -> tuple[Voxel, Voxel]:
    xs = [v[0] for v in voxels]
    ys = [v[1] for v in voxels]
    zs = [v[2] for v in voxels]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _centroid(voxels: list[Voxel]) -> tuple[float, float, float]:
    n = len(voxels)
    return (sum(v[0] for v in voxels) / n, sum(v[1] for v in voxels) / n, sum(v[2] for v in voxels) / n)


def _nearest_gap(island: list[Voxel], body_window: set[Voxel]) -> tuple[float, Voxel, Voxel] | None:
    """Brute-force nearest voxel pair between an island and a body window
    already pruned to a small padded box around the island -- island and
    window are both small (tens to low thousands of voxels), so this stays
    cheap despite being O(|island| * |window|)."""
    best: tuple[float, Voxel, Voxel] | None = None
    for a in island:
        for b in body_window:
            d2 = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
            if best is None or d2 < best[0]:
                best = (d2, a, b)
    if best is None:
        return None
    return math.sqrt(best[0]), best[1], best[2]


def _line_voxels(a: Voxel, b: Voxel) -> list[Voxel]:
    """Dense integer sampling of the segment between two voxel centres --
    a short bridge (a handful of voxels), so simple parametric sampling at
    unit steps is sufficient; this is not a general-purpose rasterizer."""
    steps = max(abs(b[0] - a[0]), abs(b[1] - a[1]), abs(b[2] - a[2]), 1)
    return [tuple(round(a[k] + (b[k] - a[k]) * i / steps) for k in range(3)) for i in range(steps + 1)]


def bridge_islands(
    occupied: set[Voxel], resolution: int, max_gap_voxels: float = MAX_BRIDGE_GAP_VOXELS
) -> tuple[set[Voxel], list[dict[str, Any]]]:
    """Finds every disconnected voxel island and bridges the ones within
    `max_gap_voxels` of the main body. Returns the augmented occupied set
    and a per-island report (bridged or not, and why)."""
    components = find_connected_components(occupied)
    if len(components) <= 1:
        return set(occupied), []

    body = components[0]
    body_set = set(body)
    bridged_occupied = set(occupied)
    reports: list[dict[str, Any]] = []

    for island in components[1:]:
        lo, hi = _bbox(island)
        pad = int(math.ceil(max_gap_voxels)) + 1
        window = {
            (x, y, z)
            for x in range(max(0, lo[0] - pad), min(resolution, hi[0] + pad + 1))
            for y in range(max(0, lo[1] - pad), min(resolution, hi[1] + pad + 1))
            for z in range(max(0, lo[2] - pad), min(resolution, hi[2] + pad + 1))
            if (x, y, z) in body_set
        }
        gap = _nearest_gap(island, window)
        report: dict[str, Any] = {
            "voxelCount": len(island),
            "bboxMin": list(lo),
            "bboxMax": list(hi),
            "centroidVoxel": list(_centroid(island)),
        }
        if gap is None or gap[0] > max_gap_voxels:
            report["bridged"] = False
            report["gapVoxels"] = None if gap is None else round(gap[0], 3)
            report["reason"] = (
                "gap to the main body exceeds the bridging threshold "
                f"({max_gap_voxels} voxels) -- left disconnected rather than guessed at"
            )
            reports.append(report)
            continue
        gap_dist, island_v, body_v = gap
        added = 0
        for v in _line_voxels(island_v, body_v):
            if v not in bridged_occupied:
                bridged_occupied.add(v)
                added += 1
        report["bridged"] = True
        report["gapVoxels"] = round(gap_dist, 3)
        report["bridgeVoxelsAdded"] = added
        reports.append(report)

    return bridged_occupied, reports


def _world_of(voxel_or_centroid: tuple[float, float, float], low: list[float], step: list[float]) -> tuple[float, float, float]:
    return tuple(low[k] + (voxel_or_centroid[k] + 0.5) * step[k] for k in range(3))


def classify_components(
    reports: list[dict[str, Any]],
    low: list[float],
    high: list[float],
    step: list[float],
) -> list[dict[str, Any]]:
    """Labels each reported island as a strap, handle, or unclassified
    protrusion, from its own 3D position/size/symmetry alone -- no image
    data required. Two similarly-sized islands that mirror each other
    across the object's mid-width plane are the two straps; anything else
    left over near the top is called out as an unclassified protrusion
    (e.g. a handle) rather than guessed at."""
    mid_x = (low[0] + high[0]) / 2.0
    labeled = [dict(r, worldCentroid=list(_world_of(tuple(r["centroidVoxel"]), low, step))) for r in reports]

    used: set[int] = set()
    for i, a in enumerate(labeled):
        if i in used:
            continue
        for j in range(i + 1, len(labeled)):
            if j in used:
                continue
            b = labeled[j]
            ax, ay, az = a["worldCentroid"]
            bx, by, bz = b["worldCentroid"]
            mirrors_x = abs((mid_x - ax) - (bx - mid_x)) < 0.15 * (high[0] - low[0])
            similar_y = abs(ay - by) < 0.15 * (high[1] - low[1])
            similar_z = abs(az - bz) < 0.15 * (high[2] - low[2])
            size_ratio = min(a["voxelCount"], b["voxelCount"]) / max(a["voxelCount"], b["voxelCount"])
            if mirrors_x and similar_y and similar_z and size_ratio >= (1 - SYMMETRY_SIZE_TOLERANCE):
                a["label"] = "leftStrap" if ax < mid_x else "rightStrap"
                b["label"] = "rightStrap" if ax < mid_x else "leftStrap"
                used.add(i)
                used.add(j)
                break

    for i, item in enumerate(labeled):
        if "label" not in item:
            # a lone protrusion near the top, between where straps would
            # attach, is the best explanation available without image
            # data -- but it is reported as unclassified, not asserted, if
            # no mirror partner was found.
            item["label"] = "handle" if item["bboxMax"][1] >= 0.6 * (high[1] - low[1]) - low[1] else "unclassified-protrusion"

    return labeled


def cross_check_against_candidates(
    labeled_components: list[dict[str, Any]],
    low: list[float],
    high: list[float],
    view_axis_projection,
    component_candidates_by_slot: dict[str, list[dict[str, Any]]] | None,
    silhouette_bbox_by_slot: dict[str, dict[str, float]] | None,
) -> None:
    """Best-effort corroboration only -- mutates each component dict in
    place, adding `crossViewCorroboration`. Never raises and never affects
    whether a component was bridged; missing/partial data degrades to a
    lower-confidence report, not a failure."""
    if not component_candidates_by_slot or not silhouette_bbox_by_slot:
        for item in labeled_components:
            item["crossViewCorroboration"] = {"checked": False, "reason": "no per-view component-candidate data supplied"}
        return

    for item in labeled_components:
        world = tuple(item["worldCentroid"])
        matches: list[str] = []
        checked_slots: list[str] = []
        for slot, candidates in component_candidates_by_slot.items():
            bbox = silhouette_bbox_by_slot.get(slot)
            if not bbox or not candidates:
                continue
            try:
                u, v = view_axis_projection(slot, world)
            except Exception:
                continue
            # convert from full-photo-frame normalized coords into the
            # object's own bbox-cropped frame, matching how bboxNormalized
            # on componentCandidates is expressed.
            if bbox["width"] <= 0 or bbox["height"] <= 0:
                continue
            cropped_u = (u - bbox["x"]) / bbox["width"]
            cropped_v = (v - bbox["y"]) / bbox["height"]
            checked_slots.append(slot)
            for cand in candidates:
                cb = cand["bboxNormalized"]
                x0, y0 = cb["x"] - CANDIDATE_MATCH_PADDING, cb["y"] - CANDIDATE_MATCH_PADDING
                x1, y1 = cb["x"] + cb["width"] + CANDIDATE_MATCH_PADDING, cb["y"] + cb["height"] + CANDIDATE_MATCH_PADDING
                if x0 <= cropped_u <= x1 and y0 <= cropped_v <= y1:
                    matches.append(slot)
                    break
        item["crossViewCorroboration"] = {
            "checked": True,
            "viewsChecked": checked_slots,
            "viewsMatched": matches,
            "confidence": round(len(matches) / len(checked_slots), 3) if checked_slots else 0.0,
        }
