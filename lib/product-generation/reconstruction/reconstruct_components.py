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
import sys
from pathlib import Path
from typing import Any

_VENDOR_STAGE3 = Path(__file__).resolve().parent.parent / "img2threejs-vendor" / "forge" / "stage3_build"
sys.path.insert(0, str(_VENDOR_STAGE3))
from visual_hull import _VIEW_AXES, _VIEW_FREE_AXIS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_mesh import compute_vertex_normals  # noqa: E402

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
        report["attachmentPointVoxel"] = list(body_v)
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

    # Step 6 unified component schema: type/estimatedDimensions/
    # attachmentPoints/confidence/sourceViews/geometricRepresentation --
    # the same fields Phase 10's surface features are normalized to, so
    # carve_hull.py can report one consistent `components` list regardless
    # of whether a component came from voxel bridging or surface detection.
    for item in labeled:
        bbox_min, bbox_max = item["bboxMin"], item["bboxMax"]
        item["type"] = item["label"]
        item["estimatedDimensions"] = {
            "width": round((bbox_max[0] - bbox_min[0]) * step[0], 5),
            "height": round((bbox_max[1] - bbox_min[1]) * step[1], 5),
            "depth": round((bbox_max[2] - bbox_min[2]) * step[2], 5),
        }
        attachment = item.get("attachmentPointVoxel")
        item["attachmentPoints"] = [list(_world_of(tuple(attachment), low, step))] if attachment else []
        # a bridged component is only as confident as the photographic
        # evidence for the bridge itself -- a small gap is strong evidence
        # (the island and body are almost certainly the same photographed
        # feature), a gap near the threshold is weaker.
        gap = item.get("gapVoxels")
        item["confidence"] = round(max(0.3, 1.0 - (gap / MAX_BRIDGE_GAP_VOXELS)), 4) if item["bridged"] and gap is not None else 0.0
        item["sourceViews"] = []  # voxel-level evidence, not attributable to one photo
        item["geometricRepresentation"] = "voxel-bridge" if item["bridged"] else "unresolved"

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


# ---------------------------------------------------------------------------
# Phase 10: surface features (zipper lines, panel/flap seams) detected by
# extract_surface_features.py, correlated across views and applied as a
# shallow displacement to the existing hull surface -- not new volumetric
# geometry, per the "modify/refine the visual-hull body" instruction.
# ---------------------------------------------------------------------------

_SLOT_AXIS = {"front": "front", "back": "front", "left": "side", "right": "side", "top": "top", "bottom": "top"}

# The carved mesh has no explicit front/back z-sign recorded anywhere --
# the carve ANDs the fused front+back mask against the "front" axis
# symmetrically (z is that axis's UNCONSTRAINED direction), so this
# pipeline has never needed to know which physical half of z a photo's
# camera was actually on. Placing a SINGLE-VIEW feature (a zipper only
# visible in the front photo) onto the correct half of the mesh requires
# resolving that ambiguity from other evidence: the "side" axis's own
# column maps directly to z (_VIEW_AXES["side"] = (2, False, ...), no
# flip), and its primary view is LEFT -- so whichever content appears at
# HIGHER column (u) in left.png is at HIGHER z. Inspecting left.png
# directly: the front panel (zipper, snake-skin texture) occupies the
# right/majority of that frame, i.e. higher u -- so FRONT is the HIGH-z
# half, BACK the LOW-z half. left/right, top/bottom are set by the same
# reasoning pattern (primary view's own column/row orientation) but were
# not independently confirmed against a photo the way front/back was,
# since this iteration has no accepted single-view feature on those axes
# to test against -- flagged as an assumption to verify, not a measurement.
#
# PHASE 24 CORRECTION: this table was built (and is only valid) under the
# assumption that canonical slot NAME always corresponds to the SAME
# physical content -- true before Phase 22B/23, when the user manually
# labeled each photo. Phase 23's automatic view classification can
# legitimately assign either true front or true back content to the
# canonical "front" slot (a photo's own silhouette gives no way to tell
# front from back apart, and Phase 23 deliberately leaves that within-pair
# identity as an arbitrary, disclosed choice -- see classify_views.py).
# When that happens, this fixed, slot-NAME-keyed table pairs the WRONG
# physical content with a z-sign chosen for the OTHER content, which
# reliably produces self-intersecting surface-feature displacement
# (confirmed directly: Phase 24 Task 3 isolated this exact mechanism,
# reproducing a clean self-intersection from an otherwise-correct mesh by
# swapping only which photo occupies the "front" slot). Since z-sign is
# fundamentally UNDERDETERMINED by the front/back (or left/right, or
# top/bottom) mask data alone -- confirmed by this table's own preceding
# comment, which had to resort to manually inspecting one photo to resolve
# it -- carve_hull.py now tests both sign conventions PER AXIS FAMILY
# (correlate_surface_features(..., flip_axes={"front"}) flips only the
# front/back pair's sign, independent of "side"/"top") and keeps whichever
# combination produces fewer mesh self-intersections, rather than
# trusting this table blindly. This constant remains the
# DEFAULT hypothesis (preserved for exact backward compatibility whenever
# it's already correct, which is most of the time), not a ground truth.
_PRIMARY_SLOT_SIDE = {"front": 1, "back": -1, "left": -1, "right": 1, "top": -1, "bottom": 1}


def _slot_side(slot: str, flipped_axes: frozenset[str]) -> int:
    """`flipped_axes`: which of _SLOT_AXIS's 3 axis families ("front",
    "side", "top") should use the OTHER of the two equally-plausible sign
    conventions -- resolved PER AXIS (Phase 24 Task 8: front/back and
    left/right each need their own independent test; a single global
    flip was found, empirically, not to be sufficient -- swapping only
    left/right while front/back stays correctly assigned needs the side
    axis's sign flipped WITHOUT touching the front axis's, which a single
    global boolean cannot express)."""
    sign = _PRIMARY_SLOT_SIDE[slot]
    return -sign if _SLOT_AXIS[slot] in flipped_axes else sign

MIN_MULTI_VIEW_BONUS = 0.15  # confidence bump when two views agree on a seam's position
SEAM_AGREEMENT_TOLERANCE = 0.08  # normalized object-frame height difference still counted as "the same seam"

# Displacement band half-width, in the source view's object-cropped [0,1]
# frame -- how far from the detected curve a vertex can still be pulled in,
# tapered (smoothstep) to zero at the edge of the band.
DISPLACEMENT_BAND_HALF_WIDTH = 0.02

# Bound on displacement depth, as a fraction of the local voxel size (same
# "derive the threshold from the pipeline's own scale" reasoning as
# validate_mesh.py's EPSILON_VOXEL_FRACTION) -- deep enough to read as a
# visible groove, shallow enough that a triangle can never fold through a
# neighbor or self-intersect.
MAX_DISPLACEMENT_VOXEL_FRACTION = 0.6


def _bbox_normalized_to_cropped(points: list[list[float]], bbox_normalized: dict[str, float]) -> list[tuple[float, float]]:
    x0, y0 = bbox_normalized["x"], bbox_normalized["y"]
    w, h = bbox_normalized["width"], bbox_normalized["height"]
    out = []
    for u, v in points:
        cu = (u - x0) / w if w else u
        cv = (v - y0) / h if h else v
        out.append((cu, cv))
    return out


def correlate_surface_features(
    features_by_slot: dict[str, dict[str, Any]],
    silhouette_bbox_by_slot: dict[str, dict[str, float]],
    geometry_threshold: float,
    flip_axes: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Combines extract_surface_features.py's per-view output into a list
    of world-frame-ready features: horizontal curves from a primary+
    secondary pair (front+back, left+right, top+bottom) that agree on
    height are merged into one higher-confidence feature; everything else
    passes through at its own single-view confidence. Nothing here
    fabricates a feature that isn't in at least one view's own detector
    output.

    `flip_axes` (Phase 24): which axis families ("front", "side", "top")
    should use the OTHER of the two equally-plausible z-sign hypotheses
    for their single-view features (see _PRIMARY_SLOT_SIDE's own
    docstring for why this is genuinely underdetermined by mask data
    alone, not a bug being patched over) -- carve_hull.py tests this per
    axis and keeps whichever combination produces fewer mesh self-
    intersections."""
    horizontal_by_axis: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    out: list[dict[str, Any]] = []

    for slot, record in features_by_slot.items():
        axis = _SLOT_AXIS.get(slot)
        bbox = silhouette_bbox_by_slot.get(slot)
        if axis is None or bbox is None:
            continue
        for feature in record.get("features", []):
            cropped_points = _bbox_normalized_to_cropped(feature["points"], bbox)
            if feature["type"] == "horizontal-curve":
                horizontal_by_axis.setdefault(axis, []).append((slot, {**feature, "croppedPoints": cropped_points}))
            else:
                out.append(
                    {
                        **feature,
                        "axis": axis,
                        "sourceSlot": slot,
                        "sourceViews": [slot],
                        "croppedPoints": cropped_points,
                        "zSign": _slot_side(slot, flip_axes),
                    }
                )

    for axis, entries in horizontal_by_axis.items():
        used: set[int] = set()
        for i, (slot_a, feat_a) in enumerate(entries):
            if i in used:
                continue
            mean_v_a = sum(p[1] for p in feat_a["croppedPoints"]) / len(feat_a["croppedPoints"])
            merged = False
            for j in range(i + 1, len(entries)):
                if j in used:
                    continue
                slot_b, feat_b = entries[j]
                if _PRIMARY_SLOT_SIDE[slot_a] == _PRIMARY_SLOT_SIDE[slot_b]:
                    continue  # same physical side -- can't corroborate each other (flip-invariant: a global sign flip preserves this comparison)
                mean_v_b = sum(p[1] for p in feat_b["croppedPoints"]) / len(feat_b["croppedPoints"])
                if abs(mean_v_a - mean_v_b) <= SEAM_AGREEMENT_TOLERANCE:
                    confidence = min(1.0, max(feat_a["confidence"], feat_b["confidence"]) + MIN_MULTI_VIEW_BONUS)
                    out.append(
                        {
                            **feat_a,
                            "axis": axis,
                            "sourceSlot": slot_a,
                            "sourceViews": [slot_a, slot_b],
                            "confidence": round(confidence, 4),
                            "geometryEligible": confidence >= geometry_threshold,
                            "zSign": _slot_side(slot_a, flip_axes),
                        }
                    )
                    used.add(i)
                    used.add(j)
                    merged = True
                    break
            if not merged:
                out.append(
                    {
                        **feat_a,
                        "axis": axis,
                        "sourceSlot": slot_a,
                        "sourceViews": [slot_a],
                        "zSign": _slot_side(slot_a, flip_axes),
                    }
                )

    return out


def _point_to_segment_distance(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    if length2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy)


def _point_to_polyline_distance(p: tuple[float, float], polyline: list[tuple[float, float]]) -> float:
    if len(polyline) == 1:
        return math.hypot(p[0] - polyline[0][0], p[1] - polyline[0][1])
    return min(_point_to_segment_distance(p, polyline[i], polyline[i + 1]) for i in range(len(polyline) - 1))


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def apply_surface_displacement(
    vertices: list[list[float]],
    indices: list[int],
    features: list[dict[str, Any]],
    low: list[float],
    high: list[float],
    voxel_size: float,
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    """Displaces surface vertices near an accepted feature's curve inward
    along their own local normal, tapered to zero at the band edge --
    never new topology, never a hard crease, bounded to a small fraction of
    one voxel so a triangle can't fold through a neighbor. Runs AFTER
    _boundary_surface (needs real surface vertices/normals, unlike Phase
    9's voxel-level component bridging), and the caller re-runs the
    existing repair/validate/smooth chain unchanged afterward."""
    accepted = [f for f in features if f.get("geometryEligible")]
    if not accepted:
        return vertices, []

    normals = compute_vertex_normals(vertices, indices)
    max_displacement = MAX_DISPLACEMENT_VOXEL_FRACTION * voxel_size
    displaced = [list(v) for v in vertices]
    reports: list[dict[str, Any]] = []

    for feature in accepted:
        axis = feature["axis"]
        column_axis, column_flip, row_axis, row_flip = _VIEW_AXES[axis]
        free_axis = _VIEW_FREE_AXIS[axis]
        mid_free = (low[free_axis] + high[free_axis]) / 2.0
        z_sign = feature["zSign"]
        span_col = high[column_axis] - low[column_axis]
        span_row = high[row_axis] - low[row_axis]
        polyline = feature["croppedPoints"]
        applied_count = 0
        max_seen_displacement = 0.0

        for i, v in enumerate(vertices):
            # zSign=-1 selects the LOW half of the free axis, +1 the HIGH half.
            on_side = z_sign * (v[free_axis] - mid_free) >= 0
            if not on_side:
                continue
            u = (v[column_axis] - low[column_axis]) / span_col if span_col else 0.5
            if column_flip:
                u = 1.0 - u
            r = (v[row_axis] - low[row_axis]) / span_row if span_row else 0.5
            if row_flip:
                r = 1.0 - r
            dist = _point_to_polyline_distance((u, r), polyline)
            if dist > DISPLACEMENT_BAND_HALF_WIDTH:
                continue
            falloff = _smoothstep(1.0 - dist / DISPLACEMENT_BAND_HALF_WIDTH)
            depth = max_displacement * feature["confidence"] * falloff
            nx, ny, nz = normals[i]
            displaced[i][0] -= nx * depth
            displaced[i][1] -= ny * depth
            displaced[i][2] -= nz * depth
            applied_count += 1
            max_seen_displacement = max(max_seen_displacement, depth)

        reports.append(
            {
                "type": feature["type"],
                "classification": feature.get("classification"),
                "confidence": feature["confidence"],
                "sourceViews": feature["sourceViews"],
                "verticesDisplaced": applied_count,
                "maxDisplacement": round(max_seen_displacement, 6),
                "maxDisplacementBound": round(max_displacement, 6),
            }
        )

    return displaced, reports


def summarize_surface_features(
    features: list[dict[str, Any]], low: list[float], high: list[float]
) -> list[dict[str, Any]]:
    """Normalizes EVERY correlated surface feature -- both the ones that
    cleared GEOMETRY_CONFIDENCE_THRESHOLD and got displaced, and the ones
    that didn't -- into the same Step 6 component schema `classify_components`
    already produces for bridged voxel islands, so carve_hull.py can report
    one consistent `components` list. A feature below the geometry bar is
    still reported here (geometricRepresentation: "appearance-only"), never
    silently dropped -- "if a deterministic technique cannot reliably infer
    a feature, mark it uncertain and leave it unchanged" applies to
    REPORTING it as much as to not deforming the mesh for it."""
    out: list[dict[str, Any]] = []
    for feature in features:
        axis = feature["axis"]
        column_axis, _column_flip, row_axis, _row_flip = _VIEW_AXES[axis]
        free_axis = _VIEW_FREE_AXIS[axis]
        pts = feature["croppedPoints"]
        us = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        width = (max(us) - min(us)) * (high[column_axis] - low[column_axis]) if len(pts) > 1 else 0.0
        height = (max(vs) - min(vs)) * (high[row_axis] - low[row_axis]) if len(pts) > 1 else 0.0
        dims = {"width": 0.0, "height": 0.0, "depth": 0.0}
        dims_by_axis = {column_axis: round(width, 5), row_axis: round(height, 5), free_axis: 0.0}
        for axis_index, key in enumerate(("width", "height", "depth")):
            dims[key] = dims_by_axis.get(axis_index, 0.0)
        out.append(
            {
                "label": feature.get("classification", feature["type"]),
                "type": feature.get("classification", feature["type"]),
                "estimatedDimensions": dims,
                "attachmentPoints": [],
                "confidence": feature["confidence"],
                "sourceViews": feature["sourceViews"],
                "geometricRepresentation": "surface-displacement" if feature.get("geometryEligible") else "appearance-only",
                "bridged": None,
                "reason": None if feature.get("geometryEligible") else (
                    f"confidence {feature['confidence']} below the geometry threshold -- recorded as a visual "
                    "feature only, not converted to geometry"
                ),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Phase 11: the handle as an actual parametric 3D component -- a swept arc
# between the two straps' own top attachment points -- rather than a voxel
# island the carve happens to produce (it does not: see
# detect_structural_protrusions.py's docstring for why the handle's own
# silhouette is destroyed by opposing-view AND-fusion before it ever reaches
# the carve) or a surface groove (the handle is a genuinely separate,
# free-standing 3D structure, not a shallow mark on the existing surface).
# ---------------------------------------------------------------------------

def _strap_top_point(strap_component: dict[str, Any]) -> tuple[float, float, float]:
    bmin, bmax = strap_component["bboxMin"], strap_component["bboxMax"]
    return ((bmin[0] + bmax[0]) / 2.0, bmax[1], (bmin[2] + bmax[2]) / 2.0)


# Phase 13 (Task 5/7/9): traced via the projection diagnostic -- the
# strap's own FULL bbox width, extended straight up, satisfies front's
# real evidence (its strap tips genuinely are that wide) but overshoots
# back's (whose own real top-region silhouette is much tighter -- see
# detect_structural_protrusions.py's docstring on this exact asymmetry),
# regressing back's top-region error even as front's improves -- the same
# single-3D-shape/orthographic-collapse ceiling documented on the handle's
# own cross-section above. A controlled sweep of this width against the
# real six-view test found a range (0.7-0.9) where front's error still
# clears its own baseline (24.1%) AND back's clears its own (15.8%)
# simultaneously -- 0.75 sits in the middle of that measured range, not at
# either edge.
STRAP_TIP_WIDTH_SCALE = 0.75


def extend_strap_tips(
    left_strap: dict[str, Any] | None,
    right_strap: dict[str, Any] | None,
    strap_estimate: dict[str, Any] | None,
    resolution: int,
    body_max_y: int | None = None,
) -> set[Voxel]:
    """Phase 13 (Task 5/7): extends each strap component's own top by its
    OWN measured tip height. Traced via the projection diagnostic: the
    real photo shows each strap's own material rising almost to the
    object's top edge (visible from the first 1-2 rows scanned -- see
    detect_structural_protrusions.py's tipHeightAboveBodyFraction), well
    above where the CARVED voxel island's own bbox currently ends -- the
    same opposing-view-fusion signal loss Phase 11 fixed for the handle,
    here applied to the straps' own vertical extent instead of inventing
    more handle material to compensate. Stamps using the strap's OWN
    cross-section (not the handle's, which is a different, thinner
    material), straight up from its current bboxMax, clamped to genuinely
    available headroom. Mutates each strap dict's bboxMax in place (so a
    caller building handle geometry from these components attaches at the
    new top, not the stale one) and returns the extra voxels to add to the
    occupied set."""
    if strap_estimate is None:
        return set()
    extra: set[Voxel] = set()
    ceiling_y = body_max_y if body_max_y is not None else resolution - 1
    for side_label, strap in (("leftStrap", left_strap), ("rightStrap", right_strap)):
        if strap is None:
            continue
        side = next((s for s in strap_estimate.get("sides", []) if s["label"] == side_label), None)
        if side is None or side.get("tipHeightAboveBodyFraction") is None:
            continue
        bmin, bmax = strap["bboxMin"], strap["bboxMax"]
        cx = round((bmin[0] + bmax[0]) / 2.0)
        cz = round((bmin[2] + bmax[2]) / 2.0)
        rx = max(1, round(STRAP_TIP_WIDTH_SCALE * (bmax[0] - bmin[0]) / 2.0))
        rz = max(1, round(STRAP_TIP_WIDTH_SCALE * (bmax[2] - bmin[2]) / 2.0))
        available = max(0.0, ceiling_y - bmax[1])
        pre_extension_top_y = bmax[1]
        extra_height = min(side["tipHeightAboveBodyFraction"] * resolution, available)
        top_y = bmax[1] + round(extra_height)
        for y in range(bmax[1] + 1, top_y + 1):
            for dx in range(-rx, rx + 1):
                for dz in range(-rz, rz + 1):
                    if (dx / rx) ** 2 + (dz / rz) ** 2 <= 1.0:
                        vx, vz = cx + dx, cz + dz
                        if 0 <= vx < resolution and 0 <= y < resolution and 0 <= vz < resolution:
                            extra.add((vx, y, vz))
        if top_y > bmax[1]:
            bmax[1] = top_y
        # Phase 13 (Task 11): the as-MEASURED tip evidence, recorded
        # alongside the built extension -- reconstruction_fidelity.py's
        # strapShapeFidelity compares the two directly rather than only
        # reporting whether the strap was cross-view corroborated at all.
        strap["measuredTip"] = {
            "tipHeightAboveBodyFraction": side["tipHeightAboveBodyFraction"],
            "resolution": resolution,
            "preExtensionBboxMaxY": pre_extension_top_y,
            "availableHeadroom": available,
        }
    return extra


def build_handle_geometry(
    handle_estimate: dict[str, Any] | None,
    left_strap: dict[str, Any] | None,
    right_strap: dict[str, Any] | None,
    resolution: int,
    body_max_y: int | None = None,
) -> tuple[set[Voxel], dict[str, Any] | None]:
    """Builds a segmented-arc handle between the two straps' own top
    points, sized from real measured evidence (correspond_features.py's
    cross-view estimate for width/height; the straps' OWN measured
    thickness for the handle's, since no independent thickness evidence
    exists and inventing one would be exactly the "hallucinated dimension"
    this phase is meant to avoid -- a handle is not thicker than the straps
    it's stitched to). Returns (extra_occupied_voxels, report). Empty/None
    if there isn't a strap on each side to attach to, or the estimate
    itself didn't clear the independent-component confidence bar."""
    if (
        handle_estimate is None
        or handle_estimate.get("geometricRepresentation") != "independent-component"
        or left_strap is None
        or right_strap is None
    ):
        return set(), None

    p1 = _strap_top_point(left_strap)
    p2 = _strap_top_point(right_strap)
    span_voxels = ((p2[0] - p1[0]) ** 2 + (p2[2] - p1[2]) ** 2) ** 0.5
    height_voxels = max(1.0, handle_estimate["heightAboveBodyFraction"] * resolution)

    def strap_cross_section(strap: dict[str, Any]) -> tuple[float, float]:
        bmin, bmax = strap["bboxMin"], strap["bboxMax"]
        return bmax[0] - bmin[0], bmax[2] - bmin[2]

    lw, ld = strap_cross_section(left_strap)
    rw, rd = strap_cross_section(right_strap)
    # Phase 12: an elliptical, not spherical, cross-section -- sized from
    # the straps' OWN measured width:depth ratio (real evidence: a strap's
    # cross-section is not round, and a handle stitched from the same
    # material is not either) rather than a single isotropic thickness.
    #
    # Phase 13 (Task 1-2): the strap island's own bboxMin/bboxMax span its
    # ENTIRE bridged shape, not a true perpendicular cross-section at the
    # attachment point, so the 0.5x factor above already only approximated
    # one. Traced via the projection diagnostic (not assumed): a controlled
    # sweep of this cross-section scale against the real six-view test,
    # WITH the narrow measured-material-width profile and tapered connector
    # radius above both in place (Task 3), showed values at or below 0.5
    # all land on the same floor (this function's own span/4 cap already
    # limits it) -- back's top-region error 15.8%->8.9%, a genuine material
    # improvement, with front unchanged by this specific parameter across
    # that whole range. Values above 0.75 make BOTH views worse (back back
    # up to 9.5%, front to 30.4%), so 0.5 is the measured optimum for this
    # parameter, not an arbitrary choice.
    CROSS_SECTION_ATTACHMENT_SCALE = 0.5
    cross_width = CROSS_SECTION_ATTACHMENT_SCALE * 0.5 * (lw + rw) / 2.0
    cross_depth = CROSS_SECTION_ATTACHMENT_SCALE * 0.5 * (ld + rd) / 2.0
    cross_width = max(1.0, min(cross_width, span_voxels / 4 or 1.0))
    cross_depth = max(1.0, min(cross_depth, span_voxels / 4 or 1.0))
    thickness_voxels = (cross_width + cross_depth) / 2.0  # reported dimension, kept for the summary

    # Phase 12: a flat-topped, rounded-shoulder profile -- traced from real
    # measured evidence, not assumed. detect_structural_protrusions.py's
    # own widthProfile (the front view's gap width at each measured row)
    # stays close to constant across most of the scanned height on the
    # real product, rather than tapering to a point the way a pure
    # parabola would -- the signature of a rounded-RECTANGULAR loop (the
    # ordinary shape of bag hardware), not a pointed arch. CORNER_FRACTION
    # is not tuned to this one product: it is the generic recognition that
    # a loop handle has two roughly-vertical legs and a roughly-flat top,
    # which is true of hardware loops in general, not a per-product constant.
    CORNER_FRACTION = 0.22

    # Phase 13 (Task 3): traced via the projection diagnostic -- the flat
    # top above raised the ENTIRE 22%-78% span to full height, but the real
    # photo's own row-1 silhouette shows the elevated region as a single
    # narrow blob near the centre (the loop's own tip), with genuine open
    # background on both sides of it, all the way out to each strap's own
    # top. Raising the full span turned that real negative space solid,
    # which is exactly what detect_structural_protrusions.py's own
    # materialWidthFraction/materialCentreFraction measure (the loop tip's
    # own thread, tracked separately from the strap-to-strap gap width) --
    # using it narrows the raised region to what the photo actually shows
    # as elevated, leaving the rest of the span at the straps' own
    # baseline height rather than assuming it should rise too. Falls back
    # to the old flat-topped-across-the-whole-span shape when no view
    # tracked a separate loop-tip thread (materialWidthFraction is None,
    # not 0 -- an absence of evidence, not evidence the tip is pointlike).
    material_width_fraction = handle_estimate.get("materialWidthFraction")
    material_centre_fraction = handle_estimate.get("materialCentreFraction")
    if material_width_fraction and span_voxels > 0:
        material_span_voxels = material_width_fraction * resolution
        bump_half_t = min(0.45, max(0.03, (material_span_voxels / 2.0) / span_voxels))
        centre_t = material_centre_fraction if material_centre_fraction is not None else 0.5
        centre_t = min(1.0 - bump_half_t, max(bump_half_t, centre_t))
        transition_t = min(0.12, bump_half_t)
        left_edge = centre_t - bump_half_t
        right_edge = centre_t + bump_half_t

        def profile_height(t: float) -> float:
            if t < left_edge - transition_t or t > right_edge + transition_t:
                return 0.0
            if t < left_edge + transition_t:
                return _smoothstep((t - (left_edge - transition_t)) / (2 * transition_t))
            if t > right_edge - transition_t:
                return _smoothstep(((right_edge + transition_t) - t) / (2 * transition_t))
            return 1.0

        # Phase 13 (Task 3): outside the bump, this is purely a thin
        # connector back to each strap's own top point, not more handle
        # material -- at FULL cross-section radius it re-created the same
        # solid-slab excess the narrower profile above was meant to remove
        # (its own radius reached a full row higher than the flat
        # connector's centre-line, still painting real photographed
        # negative space solid). Tapering the radius down to a single
        # centre voxel outside the bump keeps the component connected
        # (resolve_diagonal_ambiguities already repairs any diagonal-only
        # touch this leaves) without adding bulk the photo doesn't show.
        def radius_scale(t: float) -> float:
            return profile_height(t)
    else:
        def profile_height(t: float) -> float:
            if t < CORNER_FRACTION:
                return _smoothstep(t / CORNER_FRACTION)
            if t > 1.0 - CORNER_FRACTION:
                return _smoothstep((1.0 - t) / CORNER_FRACTION)
            return 1.0

        def radius_scale(t: float) -> float:
            return 1.0

    # more segments than the old pure-parabola version needed: the flat-
    # topped profile rises more steeply near the corners, so samples must
    # be closer together there to keep consecutive stamps touching.
    n_segments = 24
    voxels: set[Voxel] = set()
    rx = max(1, round(cross_width / 2))
    ry = max(1, round(cross_width / 2))
    rz = max(1, round(cross_depth / 2))

    # Phase 13 (Task 1-2): traced via the projection diagnostic -- an
    # unclamped height silently clipped at the voxel grid's own boundary
    # (resolution-1) with no visible effect, since the straps' own measured
    # top sits within a few voxels of it (confirmed on the real six-view
    # test: attachment y=44 of resolution=48). But clamping to resolution-1
    # alone was still wrong: it let the peak's OWN stamp radius (ry, the
    # cross-section's vertical extent around each sampled centre) push up
    # to `ry` voxels past the photo's actual highest occupied row, painting
    # a solid block a full row above anything in the photo (row 0 of the
    # front mask was 100% mesh, 0% photo). The real ceiling is the body's
    # own highest occupied voxel BEFORE the handle is added (`body_max_y`,
    # passed in from the carve -- 46 on the real fixture, not 47), minus
    # the stamp radius that will be added on top of the sampled centre.
    ceiling_y = body_max_y if body_max_y is not None else resolution - 1
    max_attachment_y = max(p1[1], p2[1])
    available_headroom = max(1.0, (ceiling_y - ry) - max_attachment_y)
    height_voxels = min(height_voxels, available_headroom)

    for i in range(n_segments + 1):
        t = i / n_segments
        x = p1[0] + (p2[0] - p1[0]) * t
        z = p1[2] + (p2[2] - p1[2]) * t
        base_y = p1[1] + (p2[1] - p1[1]) * t
        y = base_y + height_voxels * profile_height(t)
        cx, cy, cz = round(x), round(y), round(z)
        scale = radius_scale(t)
        srx, sry, srz = round(rx * scale), round(ry * scale), round(rz * scale)
        if srx <= 0 and sry <= 0 and srz <= 0:
            if 0 <= cx < resolution and 0 <= cy < resolution and 0 <= cz < resolution:
                voxels.add((cx, cy, cz))
            continue
        for dx in range(-srx, srx + 1):
            for dy in range(-sry, sry + 1):
                for dz in range(-srz, srz + 1):
                    if (dx / max(srx, 1)) ** 2 + (dy / max(sry, 1)) ** 2 + (dz / max(srz, 1)) ** 2 <= 1.0:
                        vx, vy, vz = cx + dx, cy + dy, cz + dz
                        if 0 <= vx < resolution and 0 <= vy < resolution and 0 <= vz < resolution:
                            voxels.add((vx, vy, vz))

    report = {
        "label": "handle",
        "type": "handle",
        "attachmentPoints": [list(p1), list(p2)],
        "estimatedDimensions": {
            "width": round(span_voxels, 3),
            "height": round(height_voxels, 3),
            "depth": round(thickness_voxels, 3),
        },
        "confidence": handle_estimate["confidence"],
        "sourceViews": handle_estimate["sourceViews"],
        "geometricRepresentation": "voxel-bridge",
        "bridged": True,
        "voxelCount": len(voxels),
        "reason": None,
        # Phase 13 (Task 11): the as-MEASURED estimate, alongside the
        # as-BUILT dimensions above -- reconstruction_fidelity.py's
        # handleShapeFidelity compares the two directly, since the height
        # clamp above can legitimately make them differ when there isn't
        # real headroom, and that gap should be visible, not hidden behind
        # a detection-confidence number that never looks at the built shape.
        "measuredEstimate": handle_estimate,
        "resolution": resolution,
    }
    return voxels, report


def _hill(t: float, centre: float, half_width: float, transition: float) -> float:
    """A flat-topped hill: 1.0 within `half_width` of `centre`, smoothly
    falling to 0.0 over `transition` beyond that, 0.0 further out. Centering
    it AT t=0 or t=1 (rather than only in the interior) naturally yields a
    one-sided falloff with no special-casing -- the "rise" side just never
    triggers since t never goes negative or past 1.0."""
    d = abs(t - centre)
    if d > half_width + transition:
        return 0.0
    if d > half_width - transition and transition > 0:
        return _smoothstep((half_width + transition - d) / (2 * transition))
    return 1.0


# Phase 14 (Task 8/9): traced via the projection diagnostic -- the strap
# tip lobes' own radius, scaled from the strap's own real cross-section, is
# too generous at 1.0x (front regresses on back specifically once the tip
# lobes get this wide, matching the same "one shape must satisfy two real
# but different silhouettes" ceiling from Phase 13). A controlled sweep
# found a broad, stable plateau (0.6-0.95) where BOTH front's AND back's
# top-region error clear the Phase 13 baseline simultaneously (front
# 23.81%->23.51%, back 14.88%->13.39%); 0.75 sits in the middle of that
# measured range, not at either edge.
TIP_CROSS_SECTION_SCALE = 0.75

# the handle's own material is measurably thinner than the straps it
# attaches to (Phase 12/13's own measured-optimal scale, re-verified with
# this phase's assembly architecture in place -- see build_strap_handle_
# assembly()'s own comment at its point of use).
HANDLE_CROSS_SECTION_SCALE = 0.5

# the attachment transition's own t-extent at each strap tip (Task 6) --
# see build_strap_handle_assembly()'s comment at its point of use for why
# this is small/point-like rather than proportional to the strap's own
# cross-section.
TIP_LOBE_HALF_T = 0.05


def build_strap_handle_assembly(
    handle_estimate: dict[str, Any] | None,
    left_strap: dict[str, Any] | None,
    right_strap: dict[str, Any] | None,
    strap_estimate: dict[str, Any] | None,
    resolution: int,
    body_max_y: int | None = None,
    attachment_topology: str = "continuous",
) -> tuple[set[Voxel], dict[str, Any] | None]:
    """Phase 14 (Tasks 1/4/5/6): ONE continuous strap -> attachment ->
    handle -> attachment -> strap assembly, replacing Phase 13's two-stage
    extend_strap_tips() + build_handle_geometry() pair with a single swept
    path whose height AND cross-section radius both vary continuously
    along it, instead of two independently-built pieces stitched together.

    ROOT CAUSE THIS ADDRESSES: reading the real product photos directly
    (not assumed) shows the top of this object has THREE local peaks, not
    one -- the left strap's own tip, the handle's own loop-tip, and the
    right strap's own tip -- each visible from almost the very top row of
    the scanned region, with genuine open background (negative space)
    DIPPING between each pair. Phase 13's two-stage approach (independently
    extend each strap upward, then separately sweep a thin handle arc
    across the whole span with a tapered connector) approximated this but
    kept the strap's own extension and the handle's own arc as two
    separately-reasoned pieces with an abrupt radius step between them --
    a real seam does not attach that way; material narrows continuously
    from the strap's own thickness into the handle's own thinner thickness
    as it rises. This function instead defines ONE height profile and ONE
    cross-section-radius profile, each a sum of three "hills" (left tip,
    centre handle, right tip), evaluated at the same sweep parameter t, so
    the geometry narrows and rises together the way a physical stitched
    attachment would.

    Task 3's correspondence finding (see PHASE14_CORRESPONDENCE in this
    module, and analyze_assembly_symmetry() below): the measured
    front/back evidence does not show a clear, consistent left/right
    asymmetry in the handle's own attachment point (the gap-centre drift
    across rows is small and non-directional), so this assembly is built
    SYMMETRIC left/right by default -- asymmetry is not invented without
    evidence, per that explicit instruction.

    Returns (extra_occupied_voxels, handle_report). Also mutates each
    strap dict's bboxMax in place (matching extend_strap_tips's existing
    contract, so strapShapeFidelity's existing scoring keeps working
    unchanged) to record the tip lobe's own peak height. Empty/None if
    there isn't a strap on each side to attach to, or the handle estimate
    didn't clear the independent-component confidence bar."""
    if (
        handle_estimate is None
        or handle_estimate.get("geometricRepresentation") != "independent-component"
        or left_strap is None
        or right_strap is None
    ):
        return set(), None

    p1 = _strap_top_point(left_strap)
    p2 = _strap_top_point(right_strap)
    span_voxels = ((p2[0] - p1[0]) ** 2 + (p2[2] - p1[2]) ** 2) ** 0.5
    if span_voxels <= 0:
        return set(), None

    def strap_cross_section(strap: dict[str, Any]) -> tuple[float, float]:
        bmin, bmax = strap["bboxMin"], strap["bboxMax"]
        return bmax[0] - bmin[0], bmax[2] - bmin[2]

    lw, ld = strap_cross_section(left_strap)
    rw, rd = strap_cross_section(right_strap)
    strap_rx = max(1, round(TIP_CROSS_SECTION_SCALE * 0.25 * (lw + rw) / 2.0))
    strap_rz = max(1, round(TIP_CROSS_SECTION_SCALE * 0.25 * (ld + rd) / 2.0))

    # the handle's own material is measurably THINNER than the straps
    # (Phase 12/13: an elliptical cross-section sized from the straps' own
    # width:depth ratio, scaled down -- a controlled sweep against the real
    # six-view test found 0.5 the measured optimum, re-verified this phase
    # with the new assembly architecture in place).
    handle_rx = max(1, round(HANDLE_CROSS_SECTION_SCALE * strap_rx))
    handle_rz = max(1, round(HANDLE_CROSS_SECTION_SCALE * strap_rz))
    handle_rx = min(handle_rx, max(1, round(span_voxels / 4)))
    handle_rz = min(handle_rz, max(1, round(span_voxels / 4)))

    # centre (handle) lobe -- Task 3/4/5: sized from the loop-tip's own
    # measured material width (detect_structural_protrusions.py's
    # materialWidthFraction/materialCentreFraction), not the full
    # strap-to-strap span -- falls back to a generic flat-topped default
    # when no view tracked a separate loop-tip thread.
    material_width_fraction = handle_estimate.get("materialWidthFraction")
    material_centre_fraction = handle_estimate.get("materialCentreFraction")
    if material_width_fraction and span_voxels > 0:
        centre_half_t = min(0.45, max(0.03, (material_width_fraction * resolution / 2.0) / span_voxels))
        centre_t = material_centre_fraction if material_centre_fraction is not None else 0.5
    else:
        centre_half_t = 0.22
        centre_t = 0.5
    centre_t = min(1.0 - centre_half_t, max(centre_half_t, centre_t))
    centre_transition_t = min(0.12, centre_half_t)

    # side (strap-tip) lobes -- Task 1/6: the strap's own LATERAL width at
    # its top is already provided by its existing carved geometry (this
    # lobe only adds HEIGHT directly above that, not new lateral spread),
    # so its own t-extent is deliberately narrow -- a small, point-like
    # rise right at the attachment (t=0/1), not a wide lobe. Real evidence
    # (front's own raw row-by-row silhouette) shows the strap's own tip
    # width stays essentially constant right up to where the gap opens,
    # with no gradual tapering in WIDTH -- what tapers is the GAP's own
    # closing, which the dip between this lobe and the centre lobe already
    # represents. Kept from reaching into the centre lobe when the span is
    # short.
    tip_half_t = min(TIP_LOBE_HALF_T, max(0.02, centre_t - centre_transition_t))
    tip_transition_t = min(TIP_LOBE_HALF_T + 0.01, tip_half_t + 0.01)

    # Phase 15 (Task 1): investigated using the handle-material thread's
    # own start row as an alternative height measurement, but that thread
    # starts within the first 1-2 rows of the scanned region for the SAME
    # reason the strap threads do (all real top-region features are
    # visible almost immediately) -- reusing the same row-based formula
    # for it collapses to approximately TOP_REGION_FRACTION regardless of
    # which thread it's applied to, so it carries no real information
    # beyond what heightAboveBodyFraction (the gap-closure depth, which
    # already approximates merge_row/bbox_h) already provides. Kept as
    # reported diagnostic data (materialHeightAboveBodyFraction) but NOT
    # used here -- heightAboveBodyFraction remains the correct target.
    handle_height_voxels = max(1.0, handle_estimate["heightAboveBodyFraction"] * resolution)
    sides_by_label = {s["label"]: s for s in (strap_estimate or {}).get("sides", [])}
    left_tip = sides_by_label.get("leftStrap", {}).get("tipHeightAboveBodyFraction")
    right_tip = sides_by_label.get("rightStrap", {}).get("tipHeightAboveBodyFraction")
    left_tip_height_voxels = max(1.0, (left_tip if left_tip is not None else handle_estimate["heightAboveBodyFraction"]) * resolution)
    right_tip_height_voxels = max(1.0, (right_tip if right_tip is not None else handle_estimate["heightAboveBodyFraction"]) * resolution)

    ceiling_y = body_max_y if body_max_y is not None else resolution - 1
    max_attachment_y = max(p1[1], p2[1])
    # each lobe's own available headroom, using ITS OWN cross-section
    # radius (the handle's thinner radius affords slightly more real
    # height before its own stamp exceeds the ceiling than the straps'
    # thicker radius would) -- the same body-top-aware clamp Phase 13
    # established, applied per lobe rather than once globally.
    # Phase 14: unlike Phase 13's single-lobe clamp, this must allow
    # headroom to legitimately reach 0 (not floor at 1.0) -- with three
    # lobes now carrying their OWN, possibly-wider, radius (the strap tip
    # lobes use the strap's own thicker cross-section), a floor here would
    # force a stamp whose radius alone exceeds the real ceiling, exactly
    # reproducing the row-0-excess bug Phase 13 fixed for the single
    # handle lobe. When there is truly no room, the lobe simply stays
    # flush with the strap's own existing top -- correct, not a defect.
    centre_headroom = max(0.0, (ceiling_y - handle_rx) - max_attachment_y)
    left_headroom = max(0.0, (ceiling_y - strap_rx) - p1[1])
    right_headroom = max(0.0, (ceiling_y - strap_rx) - p2[1])
    handle_height_voxels = min(handle_height_voxels, centre_headroom)
    left_tip_height_voxels = min(left_tip_height_voxels, left_headroom)
    right_tip_height_voxels = min(right_tip_height_voxels, right_headroom)

    def height_at(t: float) -> float:
        return (
            left_tip_height_voxels * _hill(t, 0.0, tip_half_t, tip_transition_t)
            + handle_height_voxels * _hill(t, centre_t, centre_half_t, centre_transition_t)
            + right_tip_height_voxels * _hill(t, 1.0, tip_half_t, tip_transition_t)
        )

    def lobe_weights(t: float) -> tuple[float, float, float]:
        return (
            _hill(t, 0.0, tip_half_t, tip_transition_t),
            _hill(t, centre_t, centre_half_t, centre_transition_t),
            _hill(t, 1.0, tip_half_t, tip_transition_t),
        )

    # Phase 18 (Task 4/6): the strap-to-handle ATTACHMENT TRANSITION's own
    # cross-section topology, isolated from height (height_at above is
    # untouched by this -- the vertical dimension is already fully
    # saturated by real headroom, verified via evidenceWeightedAssembly
    # Fidelity=1.0 on the real fixture, so no topology variant can change
    # it; only the RADIUS profile during the transition can differ).
    # "continuous" is Phase 14-17's own existing behavior (a smoothstep-
    # weighted blend, via lobe_weights/_hill) -- the control. The other
    # three are real, distinct topologies, not relabeled duplicates:
    _TRANSITION_STEP_BOUNDARY_T = 0.5  # the "stepped" topology's own single hard edge, midway through the tip-to-centre gap -- generic, not tuned

    def radius_at(t: float) -> tuple[float, float]:
        wl, wc, wr = lobe_weights(t)
        if attachment_topology == "continuous":
            # CONTROL: smoothstep-weighted continuous blend (unchanged).
            rx = strap_rx * wl + handle_rx * wc + strap_rx * wr
            rz = strap_rz * wl + handle_rz * wc + strap_rz * wr
            return rx, rz
        if attachment_topology == "direct_linear":
            # A: the SAME three lobe positions/extents, but a straight-line
            # (not eased) ramp of radius between them -- no ease-in/ease-
            # out at the transition boundaries.
            def linear_ramp(x: float, centre: float, half_width: float, transition: float) -> float:
                d = abs(x - centre)
                if d > half_width + transition:
                    return 0.0
                if d > half_width:
                    return 1.0 - (d - half_width) / transition if transition > 0 else 0.0
                return 1.0

            wl2 = linear_ramp(t, 0.0, tip_half_t, tip_transition_t)
            wc2 = linear_ramp(t, centre_t, centre_half_t, centre_transition_t)
            wr2 = linear_ramp(t, 1.0, tip_half_t, tip_transition_t)
            rx = strap_rx * wl2 + handle_rx * wc2 + strap_rx * wr2
            rz = strap_rz * wl2 + handle_rz * wc2 + strap_rz * wr2
            return rx, rz
        if attachment_topology == "stepped":
            # B: a single hard step partway through each tip-to-centre gap
            # -- full strap radius right up to the step, full handle
            # radius immediately after, no gradual taper at all.
            if wc > 0:
                return handle_rx, handle_rz
            # distance (in t) from the nearest tip lobe's own centre,
            # normalized by the gap to the centre lobe's own edge
            if t < centre_t:
                gap = max(1e-6, (centre_t - centre_half_t) - tip_half_t)
                progress = (t - tip_half_t) / gap if t > tip_half_t else 0.0
            else:
                gap = max(1e-6, (1.0 - tip_half_t) - (centre_t + centre_half_t))
                progress = ((1.0 - t) - tip_half_t) / gap if (1.0 - t) > tip_half_t else 0.0
            past_step = progress > _TRANSITION_STEP_BOUNDARY_T if 0.0 <= progress <= 1.0 else (wl > 0 or wr > 0)
            if wl > 0 or wr > 0:
                return (strap_rx, strap_rz) if not past_step else (handle_rx, handle_rz)
            return handle_rx, handle_rz
        if attachment_topology == "minimal_bridge":
            # D: full strap radius at the tip lobes, full handle radius at
            # the centre lobe, but the CONNECTOR between them (wherever all
            # three weights are low) collapses to a single-voxel wire
            # instead of any taper -- minimal material bridging the gap,
            # not a shaped transition at all.
            total_weight = wl + wc + wr
            if total_weight >= 0.5:
                rx = strap_rx * wl + handle_rx * wc + strap_rx * wr
                rz = strap_rz * wl + handle_rz * wc + strap_rz * wr
                return rx, rz
            return 0.0, 0.0
        raise ValueError(f"unknown attachment_topology: {attachment_topology!r}")

    # Phase 14: a genuine dip between lobes must stay genuinely EMPTY, not
    # get bridged by a thin always-drawn connector the way Phase 13's
    # single-lobe version did -- that connector was exactly the source of
    # the excess-across-the-whole-gap regression measured below. Where all
    # three lobes' weight is negligible, this sweep places nothing at all;
    # the centre (handle) lobe reconnects to the nearest strap via
    # resolve_diagonal_ambiguities/bridge_islands the same way any other
    # photographically-real but disconnected island already does in this
    # pipeline, not via a manually-traced wire.
    NEGLIGIBLE_WEIGHT = 0.02

    n_segments = 32  # finer than build_handle_geometry's 24: three narrower lobes need closer sampling to keep consecutive stamps touching
    voxels: set[Voxel] = set()
    for i in range(n_segments + 1):
        t = i / n_segments
        wl, wc, wr = lobe_weights(t)
        if wl + wc + wr < NEGLIGIBLE_WEIGHT:
            continue
        x = p1[0] + (p2[0] - p1[0]) * t
        z = p1[2] + (p2[2] - p1[2]) * t
        base_y = p1[1] + (p2[1] - p1[1]) * t
        y = base_y + height_at(t)
        rx_t, rz_t = radius_at(t)
        cx, cy, cz = round(x), round(y), round(z)
        srx, srz = round(rx_t), round(rz_t)
        sry = srx  # vertical stamp extent tracks the x-radius, matching build_handle_geometry's own convention
        if srx <= 0 and sry <= 0 and srz <= 0:
            if 0 <= cx < resolution and 0 <= cy < resolution and 0 <= cz < resolution:
                voxels.add((cx, cy, cz))
            continue
        for dx in range(-srx, srx + 1):
            for dy in range(-sry, sry + 1):
                for dz in range(-srz, srz + 1):
                    if (dx / max(srx, 1)) ** 2 + (dy / max(sry, 1)) ** 2 + (dz / max(srz, 1)) ** 2 <= 1.0:
                        vx, vy, vz = cx + dx, cy + dy, cz + dz
                        if 0 <= vx < resolution and 0 <= vy < resolution and 0 <= vz < resolution:
                            voxels.add((vx, vy, vz))

    # record each strap's own achieved tip extension, in the SAME schema
    # extend_strap_tips used, so strapShapeFidelity's existing scoring
    # needs no changes.
    for strap, tip_height, base_y in (
        (left_strap, left_tip_height_voxels, p1[1]),
        (right_strap, right_tip_height_voxels, p2[1]),
    ):
        new_top = round(base_y + tip_height)
        strap["measuredTip"] = {
            "tipHeightAboveBodyFraction": (
                sides_by_label.get(strap["label"], {}).get("tipHeightAboveBodyFraction")
                or handle_estimate["heightAboveBodyFraction"]
            ),
            "resolution": resolution,
            "preExtensionBboxMaxY": strap["bboxMax"][1],
            "availableHeadroom": left_headroom if strap is left_strap else right_headroom,
        }
        if new_top > strap["bboxMax"][1]:
            strap["bboxMax"][1] = new_top

    report = {
        "label": "handle",
        "type": "handle",
        "attachmentPoints": [list(p1), list(p2)],
        "estimatedDimensions": {
            "width": round(span_voxels, 3),
            "height": round(handle_height_voxels, 3),
            "depth": round((handle_rx + handle_rz), 3),
        },
        "confidence": handle_estimate["confidence"],
        "sourceViews": handle_estimate["sourceViews"],
        "geometricRepresentation": "voxel-bridge",
        "bridged": True,
        "voxelCount": len(voxels),
        "reason": None,
        "measuredEstimate": handle_estimate,
        "resolution": resolution,
        # Phase 14 (Task 11): the full assembly's own shape parameters, for
        # handleAssemblyFidelity to compare against measured evidence as
        # ONE system rather than handle-alone.
        "assembly": {
            "centreT": round(centre_t, 4),
            "centreHalfT": round(centre_half_t, 4),
            "tipHalfT": round(tip_half_t, 4),
            "leftTipHeightVoxels": round(left_tip_height_voxels, 3),
            "rightTipHeightVoxels": round(right_tip_height_voxels, 3),
            "handleHeightVoxels": round(handle_height_voxels, 3),
            "strapCrossSection": [strap_rx, strap_rz],
            "handleCrossSection": [handle_rx, handle_rz],
            # Phase 15 (Task 1): the REAL available headroom at each lobe,
            # from the same body-top-aware ceiling used to clamp the
            # built height above -- reconstruction_fidelity.py's shape/
            # assembly fidelity metrics compare the built height against
            # min(measured, this), not the raw measured estimate alone,
            # since a controlled resolution experiment (24/48/64, headroom
            # fraction ~4.2-4.7% at every resolution) found this ceiling is
            # a genuine reflection of the photographed evidence, not a
            # voxel-quantization artifact -- penalizing a build for not
            # reaching a target the real 3D evidence doesn't actually
            # support would be scoring against a physically-impossible
            # number, not a real shortfall.
            "centreHeadroom": round(centre_headroom, 3),
            "leftHeadroom": round(left_headroom, 3),
            "rightHeadroom": round(right_headroom, 3),
            # Phase 18 (Task 2): which cross-section topology built this
            # transition -- inspectable per the phase's own diagnostic
            # requirement.
            "attachmentTopology": attachment_topology,
        },
    }
    return voxels, report
