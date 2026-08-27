#!/usr/bin/env python3
"""Phase 4: carve a visual hull, fixing a real topology defect in the raw
voxel grid before meshing it.

Not vendored -- new code, but it deliberately reuses the vendored,
unmodified forge/stage3_build/visual_hull.py for everything except the one
step that needed a fix: descriptor validation (`validate_visual_hull_descriptor`),
per-view axis/sampling logic (`_VIEW_AXES`, `_sample_mask`), and the actual
boundary-surface mesher (`_boundary_surface`) are all imported and used
as-is. This script only computes the raw voxel occupancy (replicating
`carve_visual_hull`'s own sampling loop, since that function doesn't expose
its `occupied` set to callers) and inserts one new step between "compute
occupancy" and "mesh it": resolving diagonal-only voxel adjacencies.

ROOT CAUSE THIS FIXES: a voxel grid built by intersecting 2-3 photographed
silhouettes is not guaranteed to be a "nice" convex/axis-aligned shape --
a real product's irregular outline can carve to an occupancy set where two
occupied voxels touch only DIAGONALLY (sharing an edge or corner of the
grid) while the voxels between them, in the straight (face-adjacent)
directions, are empty. `_boundary_surface` (vendored, correct for
face-adjacent occupancy) emits a face from EACH of the two voxels toward
that shared grid edge, so the edge ends up used by four triangles instead
of two -- a genuine non-manifold edge. Reproduced with a synthetic
"bowtie" silhouette (two squares touching at one corner): the resulting
mesh's non-manifold edges sit at the exact (x, y) of the pinch, running
the full depth the carve extrudes it through -- confirming this mechanism
exactly, not a guess.

IMPORTANT, AND WHY THE FIX HAS TO LIVE HERE (not as a post-mesh repair):
this pipeline's own validator (validate_mesh.py, wrapping vendored
geometry_integrity.mesh_edge_counts) counts edges by VERTEX POSITION, not
vertex index. A post-mesh repair that duplicates indices at a pinch point
(the textbook "split a non-manifold vertex/edge" mesh-repair technique)
does not change what mesh_edge_counts measures, because the duplicated
vertices still sit at the same position -- confirmed empirically: doing
exactly that repair left `nonManifoldEdges` unchanged. The two occupied
voxels are genuinely, spatially touching; the only real fix is to decide,
before meshing, whether that touch should be a connection or not. This
resolves it as a connection (fills one of the two empty bridge cells,
making the touch a proper shared face) rather than a disconnection
(eroding one of the voxels away), because a visual hull is already
documented (visual_hull.py's own docstring) as a conservative UPPER BOUND
on the true shape -- filling a thin, ambiguous bridge is consistent with
that same conservative bias, whereas eroding could sever two parts of a
real object (e.g. a bag body and a flap) that are genuinely connected but
only carve to a diagonal touch at this voxel resolution.

This generalizes to any silhouette shape, not just the reproduction case:
every 2x2 window in each of the 3 axis-aligned planes, at every depth
along the third axis, is checked for the diagonal-occupied /
diagonal-empty pattern, independent of what object produced the
occupancy.

PHASE 9 ADDITION -- STRUCTURAL COMPONENT BRIDGING: after the diagonal-
ambiguity repair, `reconstruct_components.bridge_islands` looks for
face-disconnected voxel islands (typically a thin protrusion like a
shoulder strap or handle, which barely changes most views' silhouettes and
so survives the AND-across-axes carve as a real but disconnected blob) and
fills a short voxel corridor to the main body when the gap is small enough
to clearly be the same photographed feature. See that module's own
docstring for why this is a natural extension of the diagonal-ambiguity
repair above, not a new mesh-generation technique. Bridged occupancy is
re-run through `resolve_diagonal_ambiguities` once more, since a fresh
straight-line corridor can itself create a new diagonal-only touch.

PHASE 9 ADDITION -- RESOLUTION CAP: the vendored `validate_visual_hull_descriptor`
caps resolution at `MAX_VISUAL_HULL_RESOLUTION = 32` (and, jointly,
`triangleBudget` at `MAX_VISUAL_HULL_TRIANGLES = 400_000`, which is what
actually forces resolution <= 32 in practice: `32**3*12 = 393,216` clears
that budget cap but `33**3*12` does not). Both were conservative defaults,
not a real performance limit -- benchmarked directly against a real six-
view descriptor, occupancy + repair + meshing at resolution 64 completes in
~1.4s in pure Python, producing ~49k triangles (nowhere near the worst-case
3.1M the budget formula assumes). Per this project's existing convention of
wrapping rather than editing vendored modules (e.g. validate_mesh.py never
edits self_intersection.py), `carve()` below calls the vendored validator
as-is, then discards ONLY the two error strings that exist solely because
of those two constants, and ONLY when the descriptor's actual resolution
is within `EXTENDED_MAX_RESOLUTION` -- any other validation failure still
aborts the carve exactly as before.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_VENDOR_STAGE3 = Path(__file__).resolve().parent.parent / "img2threejs-vendor" / "forge" / "stage3_build"
sys.path.insert(0, str(_VENDOR_STAGE3))
from visual_hull import (  # noqa: E402
    MAX_VISUAL_HULL_RESOLUTION,
    MAX_VISUAL_HULL_TRIANGLES,
    _AXIS_NAMES,
    _VIEW_AXES,
    _VIEW_FREE_AXIS,
    _boundary_surface,
    _sample_mask,
    validate_visual_hull_descriptor,
)
from reconstruct_components import (  # noqa: E402
    apply_surface_displacement,
    bridge_islands,
    build_handle_geometry,
    build_strap_handle_assembly,
    classify_components,
    correlate_surface_features,
    summarize_surface_features,
)
from extract_surface_features import GEOMETRY_CONFIDENCE_THRESHOLD  # noqa: E402
from detect_structural_protrusions import detect_protrusions  # noqa: E402
from correspond_features import correspond_handle, correspond_straps  # noqa: E402
from validate_mesh import validate as _validate_mesh  # noqa: E402

Voxel = tuple[int, int, int]

# (varying axis A, varying axis B, fixed axis) for each of the 3 axis-aligned plane families.
_PLANE_AXES: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
MAX_RESOLUTION_PASSES = 8

# See the "RESOLUTION CAP" docstring note above -- raised from the vendored
# 32 based on direct benchmarking, not a guess.
EXTENDED_MAX_RESOLUTION = 64


def compute_occupancy(descriptor: dict[str, Any]) -> tuple[set[Voxel], list[float], list[float], int]:
    """Replicates carve_visual_hull's own occupancy loop exactly (same
    bounds/step/centre math, same per-view sampling) since that function
    doesn't return `occupied` to its caller."""
    bounds = descriptor["bounds"]
    low = [float(v) for v in bounds["min"]]
    high = [float(v) for v in bounds["max"]]
    resolution = int(descriptor["resolution"])
    views = descriptor["views"]
    step = [(high[axis] - low[axis]) / resolution for axis in range(3)]

    def centre(index: int, axis: int) -> float:
        return low[axis] + (index + 0.5) * step[axis]

    occupied: set[Voxel] = set()
    for ix in range(resolution):
        cx = centre(ix, 0)
        for iy in range(resolution):
            cy = centre(iy, 1)
            for iz in range(resolution):
                cz = centre(iz, 2)
                point = (cx, cy, cz)
                inside = True
                for view in views:
                    column_axis, column_flip, row_axis, row_flip = _VIEW_AXES[view["axis"]]
                    span_c = high[column_axis] - low[column_axis]
                    span_r = high[row_axis] - low[row_axis]
                    u = (point[column_axis] - low[column_axis]) / span_c
                    v = (point[row_axis] - low[row_axis]) / span_r
                    if column_flip:
                        u = 1.0 - u
                    if row_flip:
                        v = 1.0 - v
                    if not _sample_mask(view["mask"], u, v):
                        inside = False
                        break
                if inside:
                    occupied.add((ix, iy, iz))
    return occupied, low, step, resolution


def _cell(axis_a: int, axis_b: int, axis_fixed: int, a: int, b: int, fixed: int) -> Voxel:
    coords = [0, 0, 0]
    coords[axis_a] = a
    coords[axis_b] = b
    coords[axis_fixed] = fixed
    return (coords[0], coords[1], coords[2])


def _resolve_pass(occupied: set[Voxel], resolution: int) -> int:
    """One scan over every 2x2 window in all 3 axis-aligned plane families.
    Returns how many cells were filled in this pass."""
    added = 0
    for axis_a, axis_b, axis_fixed in _PLANE_AXES:
        for fixed in range(resolution):
            for a in range(resolution - 1):
                for b in range(resolution - 1):
                    c00 = _cell(axis_a, axis_b, axis_fixed, a, b, fixed)
                    c10 = _cell(axis_a, axis_b, axis_fixed, a + 1, b, fixed)
                    c01 = _cell(axis_a, axis_b, axis_fixed, a, b + 1, fixed)
                    c11 = _cell(axis_a, axis_b, axis_fixed, a + 1, b + 1, fixed)
                    o00, o10, o01, o11 = c00 in occupied, c10 in occupied, c01 in occupied, c11 in occupied
                    if o00 and o11 and not o10 and not o01:
                        occupied.add(c10)
                        added += 1
                    elif o10 and o01 and not o00 and not o11:
                        occupied.add(c00)
                        added += 1
    return added


def resolve_diagonal_ambiguities(occupied: set[Voxel], resolution: int) -> tuple[set[Voxel], int]:
    """Fixed-point iteration: filling one ambiguity can occasionally create
    or reveal another nearby, so this repeats until a pass finds nothing
    left to fix (guaranteed to terminate -- occupancy only grows, and the
    grid is finite) or a small safety cap is hit."""
    occupied = set(occupied)
    total_added = 0
    for _ in range(MAX_RESOLUTION_PASSES):
        added = _resolve_pass(occupied, resolution)
        total_added += added
        if added == 0:
            break
    return occupied, total_added


def _validate_with_extended_resolution(descriptor: dict[str, Any]) -> None:
    errors: list[str] = []
    validate_visual_hull_descriptor("carve", descriptor, errors)
    resolution = descriptor.get("resolution")
    resolution_within_extended_cap = (
        isinstance(resolution, int) and not isinstance(resolution, bool)
        and MAX_VISUAL_HULL_RESOLUTION < resolution <= EXTENDED_MAX_RESOLUTION
    )
    if resolution_within_extended_cap:
        resolution_cap_message = f"resolution must not exceed {MAX_VISUAL_HULL_RESOLUTION}"
        triangle_cap_message = f"triangleBudget must not exceed {MAX_VISUAL_HULL_TRIANGLES}"
        errors = [e for e in errors if resolution_cap_message not in e and triangle_cap_message not in e]
    if errors:
        raise ValueError("; ".join(errors))


def carve(
    descriptor: dict[str, Any],
    surface_features_by_slot: dict[str, dict[str, Any]] | None = None,
    silhouette_records_by_slot: dict[str, dict[str, Any]] | None = None,
    assembly_mode: str = "phase15_symmetric",
    attachment_topology: str = "continuous",
) -> dict[str, Any]:
    """`assembly_mode`: "phase15_symmetric" (default, reproduces Phase 15's
    exact behavior) or "phase16_confidence_gated" (Phase 16's A/B
    experiment -- see correspond_features.py's own module docstring on
    apply_confidence_gated_correction for what "asymmetric" can and cannot
    mean here). Passed straight through to correspond_straps; nothing else
    in this function branches on it."""
    _validate_with_extended_resolution(descriptor)

    occupied, low, step, resolution = compute_occupancy(descriptor)
    occupied, diagonal_ambiguities_resolved = resolve_diagonal_ambiguities(occupied, resolution)

    high = [low[axis] + step[axis] * resolution for axis in range(3)]
    occupied, component_reports = bridge_islands(occupied, resolution)
    if component_reports:
        # a fresh straight-line bridge can itself create a new diagonal-only
        # touch, so re-run the same repair once more before meshing.
        occupied, extra_bridged = resolve_diagonal_ambiguities(occupied, resolution)
        diagonal_ambiguities_resolved += extra_bridged
    labeled_components = classify_components(component_reports, low, high, step)

    # Phase 11: the handle as a parametric 3D component, attached between
    # the two straps' own top points -- built from each view's RAW
    # silhouette mask (detect_structural_protrusions.py), never the fused
    # descriptor mask, which is what destroys the handle's real signal (see
    # that module's docstring). Runs BEFORE meshing, same "add occupied
    # voxels, re-check diagonal ambiguities" pattern as strap bridging above
    # -- not a new mesh-level mechanism, so the same watertightness
    # guarantee holds.
    handle_report: dict[str, Any] | None = None
    if silhouette_records_by_slot:
        protrusions_by_slot = {
            slot: detect_protrusions(record) for slot, record in silhouette_records_by_slot.items()
        }
        handle_estimate = correspond_handle(
            {slot: p["handle"] for slot, p in protrusions_by_slot.items()},
            use_recovered_material_evidence=(assembly_mode == "phase17_handle_evidence"),
        )
        left_strap = next((c for c in labeled_components if c["label"] == "leftStrap"), None)
        right_strap = next((c for c in labeled_components if c["label"] == "rightStrap"), None)

        # Phase 11 strap audit: the Phase 9 bridging confidence is derived
        # purely from the voxel gap it bridged. Cross-checking each strap's
        # own measured WIDTH against every view's raw silhouette (not just
        # "was it bridged") is real, independent evidence this pipeline
        # already computes for the handle -- applying it here too replaces
        # a gap-only confidence with one that also reflects whether the
        # strap's photographed width is corroborated across views.
        # Phase 15 (Task 4): whether THAT SAME view's own handle detection
        # resolved cleanly -- passed through so correspond_straps can
        # down-weight a view whose strap measurement likely conflates the
        # handle's own leg with the strap (see that function's docstring).
        handle_present_by_view = {slot: p["handle"] is not None for slot, p in protrusions_by_slot.items()}
        strap_estimate = correspond_straps(
            {slot: p["straps"] for slot, p in protrusions_by_slot.items()}, handle_present_by_view, assembly_mode
        )
        for side in strap_estimate["sides"]:
            component = left_strap if side["label"] == "leftStrap" else right_strap
            if component is not None:
                component["confidence"] = max(component.get("confidence", 0.0), side["confidence"])
                component["sourceViews"] = side["sourceViews"]
                # Phase 16 (Task 7): surfaced on the component itself so it
                # reaches the final carve summary/API response inspectable,
                # not just internal to correspond_straps.
                if "asymmetryDiagnostics" in side:
                    component["asymmetryDiagnostics"] = side["asymmetryDiagnostics"]
        # Phase 15 (Task 1): a controlled resolution experiment (24/48/64,
        # real six-view test) found the available headroom above the
        # strap tops stays a near-constant ~4.2-4.7% of object height at
        # EVERY resolution -- not a voxel-quantization problem. Directly
        # inspecting the occupied set's own shape near the top (a narrow,
        # centred remnant at y=44-46, not the straps' own wider footprint)
        # showed body_max_y itself is a small opposing-view-fusion casualty
        # of the SAME kind Phase 9-11 already fixed for the handle/straps
        # themselves, just one voxel of it -- the object's real measured
        # height (alignment.json) extends to the grid's own top edge
        # (resolution-1), one voxel above what AND-fusion left standing.
        # +1 recovers exactly that one real voxel (not the whole
        # resolution-1 boundary blindly); measured effect: handleShape
        # Fidelity 0.127->0.254, handleAssemblyFidelity 0.474->0.511, at a
        # real but small (~0.3 percentage point) cost to front/back
        # top-region error -- see Phase 15's own report for the full
        # controlled comparison.
        body_max_y = max((v[1] for v in occupied), default=resolution - 1) + 1

        # Phase 14 (Task 1/4/5/6): ONE continuous strap -> attachment ->
        # handle -> attachment -> strap assembly, replacing Phase 13's
        # separate extend_strap_tips() + build_handle_geometry() pair --
        # see build_strap_handle_assembly()'s docstring for the real-photo
        # evidence (three local peaks, not one) this architecture is built
        # from.
        assembly_voxels, handle_report = build_strap_handle_assembly(
            handle_estimate, left_strap, right_strap, strap_estimate, resolution, body_max_y=body_max_y,
            attachment_topology=attachment_topology,
        )
        handle_voxels = assembly_voxels
        if handle_voxels:
            occupied |= handle_voxels
            occupied, extra_bridged = resolve_diagonal_ambiguities(occupied, resolution)
            diagonal_ambiguities_resolved += extra_bridged
            # Phase 14: the assembly's own genuine dips (real negative
            # space between the strap-tip and handle lobes) can leave the
            # handle's own centre lobe disconnected from the rest by more
            # than a diagonal touch -- bridged the same way any other
            # photographically-real but disconnected island already is in
            # this pipeline (Phase 9's own mechanism), not by a manually
            # traced connector that would refill the very negative space
            # this architecture exists to preserve.
            occupied, extra_assembly_bridges = bridge_islands(occupied, resolution)
            if extra_assembly_bridges:
                occupied, extra_bridged = resolve_diagonal_ambiguities(occupied, resolution)
                diagonal_ambiguities_resolved += extra_bridged
        if handle_report:
            labeled_components.append(handle_report)
        elif handle_estimate is not None:
            # detected, but confidence/attachment evidence wasn't enough for
            # an independent component -- reported, not silently dropped.
            labeled_components.append(
                {
                    "label": "handle",
                    "type": "handle",
                    "voxelCount": 0,
                    "bboxMin": [0, 0, 0],
                    "bboxMax": [0, 0, 0],
                    "estimatedDimensions": {"width": 0.0, "height": 0.0, "depth": 0.0},
                    "attachmentPoints": [],
                    "confidence": handle_estimate["confidence"],
                    "sourceViews": handle_estimate["sourceViews"],
                    "geometricRepresentation": handle_estimate["geometricRepresentation"],
                    "bridged": False,
                    "reason": (
                        f"confidence {handle_estimate['confidence']} from {handle_estimate['sourceViews']} "
                        "was not enough for an independent 3D component, or no strap pair was available to "
                        "attach it to"
                    ),
                }
            )

    vertices, indices = _boundary_surface(occupied, low, step, resolution)

    # Phase 10: surface features (zipper lines, panel seams) detected per
    # photo -- correlated across views, then applied as a shallow
    # displacement to the ALREADY-MESHED surface (needs real vertices/
    # normals, unlike the voxel-level component bridging above). Optional:
    # a descriptor-only caller (e.g. the resolution-experiment script, or
    # any test that doesn't have photo-derived features) gets exactly
    # Phase 9's behavior.
    surface_reports: list[dict[str, Any]] = []
    surface_components: list[dict[str, Any]] = []
    flipped_axes_used: frozenset[str] = frozenset()
    if surface_features_by_slot and silhouette_records_by_slot:
        silhouette_bbox_by_slot = {slot: rec["bboxNormalized"] for slot, rec in silhouette_records_by_slot.items()}
        voxel_size = sum((high[k] - low[k]) ** 2 for k in range(3)) ** 0.5 / (resolution * 3**0.5)

        # Phase 24: a single-view surface feature's z-sign (which physical
        # half of the mesh it displaces onto) is fundamentally
        # underdetermined by mask data alone (reconstruct_components.
        # _PRIMARY_SLOT_SIDE's own docstring) -- Phase 23's automatic view
        # classification can legitimately assign either true front or true
        # back content to the canonical "front" slot, and the fixed sign
        # table then pairs the wrong content with the wrong sign, which was
        # confirmed (Phase 24 Task 3) to reliably self-intersect. Rather
        # than trusting the table blindly, each axis family's sign
        # convention is tested INDEPENDENTLY (a single global flip was
        # tried first and found insufficient -- swapping only left/right
        # needs the "side" axis's sign flipped without touching "front",
        # which one global boolean can't express, per Task 8's own
        # requirement that front/back and left/right each get this
        # property verified separately) via a greedy search: start from
        # the default convention, and for each axis that actually has a
        # correlated feature, keep whichever of {default, flipped-for-
        # that-axis} produces fewer real (ground-truth, validate_mesh's
        # own triangle-triangle) self-intersections. This is a real,
        # measured resolution of a genuine ambiguity, not error
        # suppression: it never changes the OCCUPANCY/voxel-level geometry
        # above, only which of several equally-plausible surface-
        # displacement conventions is used. The common case (features all
        # already correctly signed) costs exactly one baseline check and
        # keeps the default unchanged, for exact backward compatibility.
        correlated_default = correlate_surface_features(
            surface_features_by_slot, silhouette_bbox_by_slot, GEOMETRY_CONFIDENCE_THRESHOLD, flip_axes=frozenset()
        )
        axes_with_features = {f["axis"] for f in correlated_default}

        if axes_with_features:
            current_flips: frozenset[str] = frozenset()
            current_vertices, current_reports = apply_surface_displacement(
                vertices, indices, correlated_default, low, high, voxel_size
            )
            current_pairs = _validate_mesh({"vertices": current_vertices, "indices": indices}, resolution=resolution)[
                "intersectingPairCount"
            ]
            for axis in sorted(axes_with_features):
                candidate_flips = current_flips ^ {axis}
                candidate_correlated = correlate_surface_features(
                    surface_features_by_slot, silhouette_bbox_by_slot, GEOMETRY_CONFIDENCE_THRESHOLD, flip_axes=candidate_flips
                )
                candidate_vertices, candidate_reports = apply_surface_displacement(
                    vertices, indices, candidate_correlated, low, high, voxel_size
                )
                candidate_pairs = _validate_mesh(
                    {"vertices": candidate_vertices, "indices": indices}, resolution=resolution
                )["intersectingPairCount"]
                if candidate_pairs < current_pairs:
                    current_flips, current_pairs = candidate_flips, candidate_pairs
                    current_vertices, current_reports = candidate_vertices, candidate_reports

            vertices, surface_reports = current_vertices, current_reports
            flipped_axes_used = current_flips
            correlated = correlate_surface_features(
                surface_features_by_slot, silhouette_bbox_by_slot, GEOMETRY_CONFIDENCE_THRESHOLD, flip_axes=current_flips
            )
        else:
            vertices, surface_reports = apply_surface_displacement(vertices, indices, correlated_default, low, high, voxel_size)
            correlated = correlated_default

        surface_components = summarize_surface_features(correlated, low, high)

    views = descriptor["views"]
    covered_axes = {_VIEW_FREE_AXIS[view["axis"]] for view in views}
    unconstrained = [_AXIS_NAMES[axis] for axis in range(3) if axis not in covered_axes]
    triangle_count = len(indices) // 3

    limitations = [
        "a visual hull is the intersection of silhouette cones: it is an upper bound on the true "
        "shape and can never contain a concavity that no supplied view sees as background",
    ]
    if len(views) < 3:
        limitations.append(
            f"only {len(views)} views supplied, so the hull extrudes along "
            f"{', '.join(unconstrained) or 'no'} and is loose in that direction"
        )
    if diagonal_ambiguities_resolved > 0:
        limitations.append(
            f"{diagonal_ambiguities_resolved} diagonally-touching voxel pair(s) were bridged to avoid "
            "a non-manifold mesh -- this fills in a thin, ambiguous connection rather than arbitrarily "
            "severing it, consistent with the hull's own upper-bound bias"
        )
    for component in labeled_components:
        if component.get("gapVoxels") is not None and component["bridged"]:
            limitations.append(
                f"structural component ({component['label']}, {component['voxelCount']} voxels) was carved as a "
                f"disconnected fragment {component['gapVoxels']} voxels from the main body and bridged into it"
            )
        elif component["bridged"]:
            limitations.append(
                f"structural component ({component['label']}, {component.get('voxelCount', 0)} voxels) was "
                f"reconstructed parametrically (confidence {component.get('confidence')}, from "
                f"{component.get('sourceViews')}) and attached to the main body"
            )
        else:
            limitations.append(
                f"structural component ({component['label']}, {component.get('voxelCount', 0)} voxels) could not be "
                f"connected to the main body: {component.get('reason')}"
            )
    for report in surface_reports:
        limitations.append(
            f"surface feature ({report['classification']}, confidence {report['confidence']}, from "
            f"{'+'.join(report['sourceViews'])}) was applied as a shallow displacement to "
            f"{report['verticesDisplaced']} surface vertices, max depth {report['maxDisplacement']} "
            f"(bound {report['maxDisplacementBound']})"
        )
    for component in surface_components:
        if component["geometricRepresentation"] == "appearance-only":
            limitations.append(
                f"surface feature ({component['label']}, confidence {component['confidence']}) was detected but "
                f"{component['reason']}"
            )

    return {
        "vertices": vertices,
        "indices": indices,
        "triangleCount": triangle_count,
        "triangleBudget": int(descriptor["triangleBudget"]),
        "resolution": resolution,
        "occupiedVoxelCount": len(occupied),
        "totalVoxelCount": resolution**3,
        "occupiedFraction": round(len(occupied) / max(1, resolution**3), 6),
        "viewAxes": [view["axis"] for view in views],
        "unconstrainedAxes": unconstrained,
        "limitations": limitations,
        "diagonalAmbiguitiesResolved": diagonal_ambiguities_resolved,
        "components": labeled_components + surface_components,
        "surfaceFeaturesApplied": surface_reports,
        # Phase 24: which axis families' surface-feature z-sign convention
        # was flipped from the default (empty the overwhelming majority of
        # the time -- see the docstring at this function's surface-feature
        # block). Diagnostic only; never affects voxel occupancy.
        "surfaceFeatureSignFlips": sorted(flipped_axes_used),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Carve a visual hull from a descriptor JSON, with diagonal-adjacency repair.")
    parser.add_argument("descriptor", type=Path, help="JSON file holding the visualHull descriptor")
    parser.add_argument("--out", type=Path, help="write the carved mesh JSON here")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument(
        "--surface-features-dir", type=Path, default=None,
        help="directory of <slot>.features.json files from extract_surface_features.py, for Phase 10 surface displacement",
    )
    parser.add_argument(
        "--silhouettes-dir", type=Path, default=None,
        help="directory of <slot>.json silhouette records, for surface-feature view-frame conversion",
    )
    parser.add_argument(
        "--assembly-mode", type=str, default="phase15_symmetric",
        choices=["phase15_symmetric", "phase16_confidence_gated", "phase17_handle_evidence"],
        help="Phase 16 A/B flag -- default reproduces Phase 15 exactly; phase16_confidence_gated activates the experimental confidence-gated asymmetric correction",
    )
    parser.add_argument(
        "--attachment-topology", type=str, default="continuous",
        choices=["continuous", "direct_linear", "stepped", "minimal_bridge"],
        help="Phase 18 A/B flag -- default ('continuous') reproduces Phase 14-17's own cross-section transition exactly; the real-fixture experiment found no variant improves attachmentGeometry (a height-only metric, already saturated by real headroom regardless of cross-section topology), so 'continuous' remains the selected/production value",
    )
    args = parser.parse_args(argv)
    try:
        descriptor = json.loads(args.descriptor.read_text())
        surface_features_by_slot = None
        silhouette_records_by_slot = None
        if args.silhouettes_dir:
            silhouette_records_by_slot = {}
            for slot in ("front", "back", "left", "right", "top", "bottom"):
                sil_path = args.silhouettes_dir / f"{slot}.json"
                if sil_path.exists():
                    silhouette_records_by_slot[slot] = json.loads(sil_path.read_text())
        if args.surface_features_dir and silhouette_records_by_slot:
            surface_features_by_slot = {}
            for slot in ("front", "back", "left", "right", "top", "bottom"):
                feat_path = args.surface_features_dir / f"{slot}.features.json"
                if feat_path.exists() and slot in silhouette_records_by_slot:
                    surface_features_by_slot[slot] = json.loads(feat_path.read_text())
        result = carve(
            descriptor, surface_features_by_slot, silhouette_records_by_slot, args.assembly_mode, args.attachment_topology
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.out:
        args.out.write_text(json.dumps(result))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"carved {result['occupiedVoxelCount']}/{result['totalVoxelCount']} voxels "
            f"({result['occupiedFraction']:.4f}) into {result['triangleCount']} triangles "
            f"from views {result['viewAxes']}"
        )
        for line in result["limitations"]:
            print(f"  note: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
