#!/usr/bin/env python3
"""Phase 11: the formalized multi-view correspondence pipeline.

Not vendored -- new code.

Every structural-feature candidate this pipeline considers for GEOMETRY
(not just a diagnostic report) goes through the same explicit stages,
rather than any one view unilaterally deciding what gets built:

  1. detect      -- a per-view candidate (detect_structural_protrusions.py
                     for the handle/straps, extract_surface_features.py for
                     the zipper/seams)
  2. confidence   -- each candidate's own detector-assigned confidence
  3. cross-view search -- do OTHER views independently support the same
                     feature? (matched by POSITION agreement -- centre,
                     relative height -- never by requiring identical
                     silhouette SHAPE, since two real cameras at different
                     angles legitimately produce different-shaped evidence
                     of the same 3D feature; this is exactly what destroyed
                     the handle in build_hull_descriptor.py's opposing-view
                     AND-fusion, see detect_structural_protrusions.py's
                     docstring)
  4. estimate 3D  -- combine corroborating views' measurements into one
                     dimensional estimate, in world units, via the SAME
                     alignment scale/offset machinery already computed by
                     align_views.py -- no new camera model
  5. classify representation -- how much evidence is there, and of what
                     kind? enough for an independent 3D component, only a
                     shallow surface displacement, or not enough to safely
                     become geometry at all (appearance-only / unresolved)
  6. generate geometry -- only once stages 1-5 have all run

A single supporting view is never silently rejected NOR silently promoted
to full confidence -- it is reported at a reduced, explicitly lower
confidence (see MIN_VIEWS_CONFIDENCE / MULTI_VIEW_CONFIDENCE below), so a
human reading the result can see exactly how much evidence backs it.
"""

from __future__ import annotations

from typing import Any

# A feature seen in only one view still gets used (this pipeline does not
# require stereo agreement to report SOMETHING) but at a capped confidence,
# since one photograph's silhouette shape depends on incidental viewing
# angle in a way a second, independent view would otherwise rule out.
SINGLE_VIEW_CONFIDENCE_CAP = 0.5
# Two independent views agreeing (within tolerance, on position/scale, not
# shape) raises the ceiling substantially -- this is the strongest evidence
# the deterministic pipeline can produce without a real stereo/camera model.
MULTI_VIEW_CONFIDENCE_CAP = 0.85
AGREEMENT_TOLERANCE = 0.35  # relative difference in width/height still counted as "the same feature"

GEOMETRY_MIN_CONFIDENCE = 0.4  # below this: reported, but not converted to any geometry
INDEPENDENT_COMPONENT_MIN_CONFIDENCE = 0.55  # below this but above GEOMETRY_MIN_CONFIDENCE: surface-only


# Phase 13 (Task 1-2, traced via the projection diagnostic, not assumed):
# "heightAboveBodyFraction" from the TOP view is NOT the same physical
# quantity as from FRONT/BACK. Front/back scan downward from the object's
# own top edge along its real vertical (Y) axis, so their gap-closure row
# genuinely measures height above the body. Top scans downward from ITS
# OWN top edge, which corresponds to the object's DEPTH (front-to-back)
# axis, not height -- averaging the two blended a vertical measurement
# with a depth measurement under the same field name. Measured effect: a
# controlled height sweep (0%-100% of the blended value) showed BOTH
# front's and back's own top-region projection error were minimized
# around 75% of the front+top blend -- almost exactly front's OWN
# unblended measurement, confirming top's contribution was diluting a
# valid signal with an unrelated one, not adding a second true vote. Only
# front/back (the axis-consistent views) now feed the height estimate;
# top/other views still feed width/centre/confidence, where the axes DO
# correspond across views.
_HEIGHT_AXIS_CONSISTENT_SLOTS = {"front", "back"}


def correspond_handle(
    handle_by_view: dict[str, dict[str, float] | None],
) -> dict[str, Any] | None:
    """Stages 2-5 for the handle specifically: combines whichever views'
    detect_structural_protrusions.py found a candidate into one estimate,
    with confidence reflecting how many views actually corroborate it."""
    supporting = {slot: h for slot, h in handle_by_view.items() if h is not None}
    if not supporting:
        return None  # stage 1 found nothing anywhere -- no hallucination

    widths = [h["widthFraction"] for h in supporting.values()]
    centres = [h["centreFraction"] for h in supporting.values()]
    height_sources = {slot: h for slot, h in supporting.items() if slot in _HEIGHT_AXIS_CONSISTENT_SLOTS}
    heights = [h["heightAboveBodyFraction"] for h in (height_sources or supporting).values()]
    # Phase 13 (Task 3): the loop-tip's own measured material width/centre,
    # distinct from widthFraction (the GAP between the straps) -- not every
    # supporting view finds a separate near-centre thread for it (e.g.
    # back's handle is often None entirely), so this is None, not 0, when
    # nothing measured it, rather than silently defaulting to "no material".
    material_widths = [h["materialWidthFraction"] for h in supporting.values() if h.get("materialWidthFraction") is not None]
    material_centres = [h["materialCentreFraction"] for h in supporting.values() if h.get("materialCentreFraction") is not None]

    width_fraction = sum(widths) / len(widths)
    height_fraction = sum(heights) / len(heights)
    centre_fraction = sum(centres) / len(centres)
    material_width_fraction = sum(material_widths) / len(material_widths) if material_widths else None
    material_centre_fraction = sum(material_centres) / len(material_centres) if material_centres else None

    if len(supporting) == 1:
        confidence = SINGLE_VIEW_CONFIDENCE_CAP
        agreement = None
    else:
        width_spread = (max(widths) - min(widths)) / max(widths, default=1) if max(widths) else 0.0
        height_spread = (max(heights) - min(heights)) / max(heights, default=1) if len(heights) > 1 and max(heights) else 0.0
        agreement = max(width_spread, height_spread)
        confidence = MULTI_VIEW_CONFIDENCE_CAP if agreement <= AGREEMENT_TOLERANCE else SINGLE_VIEW_CONFIDENCE_CAP

    if confidence < INDEPENDENT_COMPONENT_MIN_CONFIDENCE:
        representation = "unresolved" if confidence < GEOMETRY_MIN_CONFIDENCE else "surface-displacement"
    else:
        representation = "independent-component"

    return {
        "widthFraction": round(width_fraction, 4),
        "heightAboveBodyFraction": round(height_fraction, 4),
        "centreFraction": round(centre_fraction, 4),
        "materialWidthFraction": round(material_width_fraction, 4) if material_width_fraction is not None else None,
        "materialCentreFraction": round(material_centre_fraction, 4) if material_centre_fraction is not None else None,
        "confidence": round(confidence, 4),
        "sourceViews": sorted(supporting.keys()),
        "agreement": round(agreement, 4) if agreement is not None else None,
        "geometricRepresentation": representation,
    }


def correspond_straps(
    strap_by_view: dict[str, list[dict[str, float]]],
) -> dict[str, Any]:
    """Cross-checks front's two strap candidates against back's (and any
    other view's) own independent detections, by position (centre) and
    width agreement -- reports per-side confidence, never assumes
    "detected in one view" already means "correct"."""
    front = strap_by_view.get("front") or []
    back = strap_by_view.get("back") or []
    sides: list[dict[str, Any]] = []
    for side_label, front_candidate in zip(("leftStrap", "rightStrap"), sorted(front, key=lambda s: s["centreFraction"])):
        match = None
        for back_candidate in back:
            # back's own silhouette mirrors left<->right relative to centre
            mirrored_centre = 1.0 - back_candidate["centreFraction"]
            if abs(mirrored_centre - front_candidate["centreFraction"]) <= AGREEMENT_TOLERANCE:
                match = back_candidate
                break
        if match is not None:
            width_spread = abs(front_candidate["widthFraction"] - match["widthFraction"]) / max(
                front_candidate["widthFraction"], match["widthFraction"], 1e-6
            )
            confidence = MULTI_VIEW_CONFIDENCE_CAP if width_spread <= AGREEMENT_TOLERANCE else SINGLE_VIEW_CONFIDENCE_CAP
            source_views = ["front", "back"]
            tip_heights = [
                v["tipHeightAboveBodyFraction"]
                for v in (front_candidate, match)
                if v.get("tipHeightAboveBodyFraction") is not None
            ]
        else:
            confidence = SINGLE_VIEW_CONFIDENCE_CAP
            source_views = ["front"]
            tip_heights = (
                [front_candidate["tipHeightAboveBodyFraction"]]
                if front_candidate.get("tipHeightAboveBodyFraction") is not None
                else []
            )
        sides.append(
            {
                "label": side_label,
                "widthFraction": front_candidate["widthFraction"],
                "tipHeightAboveBodyFraction": round(sum(tip_heights) / len(tip_heights), 4) if tip_heights else None,
                "confidence": round(confidence, 4),
                "sourceViews": source_views,
            }
        )
    return {"sides": sides}


# ---------------------------------------------------------------------------
# Phase 12 (Task 7): one reusable correspondence function, generalized from
# correspond_handle's own logic, for any new feature type (hardware
# candidates, future side-panel features, ...) so they carry the same
# explicit provenance without a parallel bespoke implementation. Matches by
# POSITION agreement only (centre/size), never by requiring identical
# silhouette shape across views -- the same lesson the handle's own
# front-vs-back shape mismatch already taught this pipeline.
# ---------------------------------------------------------------------------

def correspond_generic_feature(
    candidates_by_view: dict[str, dict[str, float] | None],
    position_key: str = "centreFraction",
    size_keys: tuple[str, ...] = ("widthFraction", "heightFraction"),
    agreement_tolerance: float = AGREEMENT_TOLERANCE,
) -> dict[str, Any] | None:
    """Generic version of correspond_handle: combines whichever views
    reported a candidate (each a dict with at least `position_key` and the
    given `size_keys`) into one estimate. Returns None if no view has any
    evidence -- never fabricates a candidate. `type`/label are left to the
    caller to attach; this only handles the confidence/position/size math
    shared by every feature type."""
    supporting = {slot: c for slot, c in candidates_by_view.items() if c is not None}
    if not supporting:
        return None

    positions = [c[position_key] for c in supporting.values()]
    sizes = {key: [c[key] for c in supporting.values() if key in c] for key in size_keys}

    estimate: dict[str, Any] = {position_key: round(sum(positions) / len(positions), 4)}
    for key, values in sizes.items():
        if values:
            estimate[key] = round(sum(values) / len(values), 4)

    if len(supporting) == 1:
        confidence = SINGLE_VIEW_CONFIDENCE_CAP
        agreement = None
    else:
        position_spread = max(positions) - min(positions)
        size_spreads = [
            (max(values) - min(values)) / max(values, default=1) if max(values, default=0) else 0.0
            for values in sizes.values()
            if values
        ]
        agreement = max([position_spread] + size_spreads) if size_spreads else position_spread
        confidence = MULTI_VIEW_CONFIDENCE_CAP if agreement <= agreement_tolerance else SINGLE_VIEW_CONFIDENCE_CAP

    if confidence < INDEPENDENT_COMPONENT_MIN_CONFIDENCE:
        representation = "unresolved" if confidence < GEOMETRY_MIN_CONFIDENCE else "appearance-only"
    else:
        representation = "independent-component"

    estimate.update(
        {
            "confidence": round(confidence, 4),
            "sourceViews": sorted(supporting.keys()),
            "agreement": round(agreement, 4) if agreement is not None else None,
            "geometricRepresentation": representation,
        }
    )
    return estimate
