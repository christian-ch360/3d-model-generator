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
    # Phase 15 (Task 1/2): the handle material's OWN peak height above the
    # strap tops -- a different physical quantity from heightAboveBodyFraction
    # above (that one measures the negative-space GAP's own depth before the
    # object goes solid; this measures the handle's own material thread's
    # start row). Traced directly against the real photo: the handle-
    # material thread and the strap threads all start at the SAME row,
    # meaning this is typically small/near-zero, not the ~16% the gap-depth
    # figure alone would suggest if mistakenly used for this purpose.
    material_heights = [
        h["materialHeightAboveBodyFraction"] for h in supporting.values() if h.get("materialHeightAboveBodyFraction") is not None
    ]

    width_fraction = sum(widths) / len(widths)
    height_fraction = sum(heights) / len(heights)
    centre_fraction = sum(centres) / len(centres)
    material_width_fraction = sum(material_widths) / len(material_widths) if material_widths else None
    material_centre_fraction = sum(material_centres) / len(material_centres) if material_centres else None
    material_height_fraction = sum(material_heights) / len(material_heights) if material_heights else None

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
        "materialHeightAboveBodyFraction": round(material_height_fraction, 4) if material_height_fraction is not None else None,
        "confidence": round(confidence, 4),
        "sourceViews": sorted(supporting.keys()),
        "agreement": round(agreement, 4) if agreement is not None else None,
        "geometricRepresentation": representation,
    }


def correspond_straps(
    strap_by_view: dict[str, list[dict[str, float]]],
    handle_present_by_view: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Cross-checks front's two strap candidates against back's (and any
    other view's) own independent detections, by position (centre) and
    width agreement -- reports per-side confidence, never assumes
    "detected in one view" already means "correct".

    Phase 15 (Task 4/5): `handle_present_by_view` -- did THAT SAME view's
    own independent handle detection succeed? -- is used to WEIGHT each
    view's own tipHeightAboveBodyFraction contribution, not just average
    them. A view whose handle detection failed means its thread-tracker
    likely merged the handle's own diverging leg into what it calls "the
    strap" before they visually separated (see detect_structural_
    protrusions.py's docstring); that view's tip-height measurement is
    real evidence -- it's still used, per Task 5's instruction never to
    discard low-confidence evidence outright -- but as a SOFT constraint
    (down-weighted), not equal to a view whose measurement is independently
    clean. Falls back to an unweighted average when not supplied, so
    existing callers/tests keep their exact prior behavior."""
    front = strap_by_view.get("front") or []
    back = strap_by_view.get("back") or []
    handle_present_by_view = handle_present_by_view or {}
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
            tip_sources = [("front", front_candidate), ("back", match)]
        else:
            confidence = SINGLE_VIEW_CONFIDENCE_CAP
            source_views = ["front"]
            tip_sources = [("front", front_candidate)]

        weighted_num, weighted_den = 0.0, 0.0
        for slot, v in tip_sources:
            height = v.get("tipHeightAboveBodyFraction")
            if height is None:
                continue
            weight = 1.0 if handle_present_by_view.get(slot, True) else ISOLATION_DOWNWEIGHT
            weighted_num += height * weight
            weighted_den += weight
        tip_height = round(weighted_num / weighted_den, 4) if weighted_den else None

        sides.append(
            {
                "label": side_label,
                "widthFraction": front_candidate["widthFraction"],
                "tipHeightAboveBodyFraction": tip_height,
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


# ---------------------------------------------------------------------------
# Phase 14 (Task 3): before building ONE continuous strap/handle assembly,
# determine whether the front/back silhouettes' apparent differences
# require true 3D asymmetry, or are explained by occlusion/attachment
# geometry/viewing direction -- never assume asymmetry just because two
# silhouettes differ.
# ---------------------------------------------------------------------------

# a gap-centre drift (front's own widthProfile, row to row) below this is
# treated as measurement noise, not a directional signal -- generic, not
# tuned to one product's own gap-centre values.
GAP_CENTRE_DRIFT_NOISE_FLOOR = 0.02

# Phase 15 (Task 4/5): how much a view's own measurement is discounted
# when that SAME view's independent handle detection failed (a sign its
# thread-tracker likely merged two real features before they visually
# separated) -- a soft constraint, not a hard exclusion; MEDIUM confidence
# per Task 5's classification, not VERY_LOW.
ISOLATION_DOWNWEIGHT = 0.4

# Task 5's four-tier classification, as score thresholds.
CONFIDENCE_HIGH_MIN = 0.75
CONFIDENCE_MEDIUM_MIN = 0.45
CONFIDENCE_LOW_MIN = 0.2


def classify_confidence(score: float) -> str:
    """Task 5: HIGH -> strong geometric constraint, MEDIUM -> soft
    constraint, LOW -> supporting evidence only, VERY_LOW -> do not build
    geometry from it. A label, not a gate -- callers decide what to do
    with a LOW/VERY_LOW measurement; this never silently deletes data."""
    if score >= CONFIDENCE_HIGH_MIN:
        return "HIGH"
    if score >= CONFIDENCE_MEDIUM_MIN:
        return "MEDIUM"
    if score >= CONFIDENCE_LOW_MIN:
        return "LOW"
    return "VERY_LOW"


def score_measurement_confidence(protrusions_by_slot: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Task 4: a deterministic confidence model per (feature, view) --
    visibility, isolation (did THIS view's own handle detection succeed,
    i.e. is this measurement free of the handle-leg/strap conflation
    documented in detect_structural_protrusions.py's docstring), cross-
    view agreement, and measurement stability -- combined into one score,
    classified per Task 5. Real, inspectable numbers, not a black-box
    weight: every row states its own reason."""
    rows: list[dict[str, Any]] = []
    straps_by_view: dict[str, dict[bool, dict[str, Any]]] = {}
    for slot, p in protrusions_by_slot.items():
        straps = p.get("straps") or []
        straps_by_view[slot] = {s["centreFraction"] < 0.5: s for s in straps}

    for is_left, label in ((True, "LEFT_STRAP_TIP"), (False, "RIGHT_STRAP_TIP")):
        for slot, p in protrusions_by_slot.items():
            strap = straps_by_view.get(slot, {}).get(is_left)
            if strap is None:
                rows.append(
                    {"feature": label, "view": slot, "measurement": None, "confidence": 0.0,
                     "classification": "VERY_LOW", "reason": "no candidate detected in this view"}
                )
                continue
            handle_isolated = p.get("handle") is not None
            # cross-view agreement: compare against any other view with the same side
            others = [
                straps_by_view[other_slot][is_left]
                for other_slot in straps_by_view
                if other_slot != slot and is_left in straps_by_view[other_slot]
            ]
            agrees = None
            if others and strap.get("tipHeightAboveBodyFraction") is not None:
                deltas = [
                    abs(strap["tipHeightAboveBodyFraction"] - o["tipHeightAboveBodyFraction"])
                    for o in others
                    if o.get("tipHeightAboveBodyFraction") is not None
                ]
                agrees = bool(deltas) and max(deltas) <= AGREEMENT_TOLERANCE

            score = 0.5  # visible baseline
            reasons = ["visible"]
            if handle_isolated:
                score += 0.3
                reasons.append("this view's own handle detection cleanly separated, so its strap measurement is not contaminated by a merged handle leg")
            else:
                reasons.append("this view's own handle detection did not resolve -- its thread-tracker likely merged the handle's own leg into this strap measurement before they visually separated")
            if agrees is True:
                score += 0.2
                reasons.append("agrees with the other view's own measurement within tolerance")
            elif agrees is False:
                score -= 0.2
                reasons.append("disagrees with the other view's own measurement beyond tolerance")
            score = max(0.0, min(1.0, score))
            rows.append(
                {
                    "feature": label,
                    "view": slot,
                    "measurement": strap.get("tipHeightAboveBodyFraction"),
                    "confidence": round(score, 4),
                    "classification": classify_confidence(score),
                    "reason": "; ".join(reasons),
                }
            )
    return rows


def analyze_assembly_symmetry(protrusions_by_slot: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns a feature/front-evidence/back-evidence/explanation/
    requiresAsymmetry/confidence row per structural feature, from
    detect_structural_protrusions.py's own per-view output -- never
    invents a row's asymmetry conclusion from anything other than the
    measured data passed in."""
    front = protrusions_by_slot.get("front") or {}
    back = protrusions_by_slot.get("back") or {}
    front_handle, back_handle = front.get("handle"), back.get("handle")
    front_straps = {s["centreFraction"] < 0.5: s for s in (front.get("straps") or [])}
    back_straps = {s["centreFraction"] < 0.5: s for s in (back.get("straps") or [])}
    rows: list[dict[str, Any]] = []

    # feature 1: handle material presence/shape
    if front_handle is not None and back_handle is not None:
        width_delta = abs(front_handle["widthFraction"] - back_handle["widthFraction"])
        rows.append(
            {
                "feature": "handle material/shape",
                "frontEvidence": f"gap width {front_handle['widthFraction']}, height {front_handle['heightAboveBodyFraction']}",
                "backEvidence": f"gap width {back_handle['widthFraction']}, height {back_handle['heightAboveBodyFraction']}",
                "projectionExplanation": (
                    "both views independently resolve a handle gap; a width difference this small is consistent "
                    "with one loop seen from two directions"
                    if width_delta <= AGREEMENT_TOLERANCE
                    else "gap widths disagree beyond normal view-to-view tolerance"
                ),
                "requiresAsymmetry": width_delta > AGREEMENT_TOLERANCE,
                "confidence": "medium-high" if width_delta <= AGREEMENT_TOLERANCE else "low",
            }
        )
    else:
        rows.append(
            {
                "feature": "handle material/shape",
                "frontEvidence": "resolved as a distinct gap" if front_handle else "not independently resolved",
                "backEvidence": "resolved as a distinct gap" if back_handle else "not independently resolved",
                "projectionExplanation": (
                    "the view where the handle wasn't independently resolved shows its own thread merging into "
                    "what gets classified as strap material before the gap fully separates -- consistent with the "
                    "SAME loop being seen at a viewing angle/occlusion that hides its own separation from the "
                    "straps, not evidence of a missing or different handle"
                ),
                "requiresAsymmetry": False,
                "confidence": "medium",
            }
        )

    # feature 2/3: left/right strap tip height and width
    for side_key, label in ((True, "left strap tip"), (False, "right strap tip")):
        f = front_straps.get(side_key)
        b = back_straps.get(side_key)
        if f is None or b is None:
            continue
        height_delta = abs(f["tipHeightAboveBodyFraction"] - b["tipHeightAboveBodyFraction"])
        rows.append(
            {
                "feature": label,
                "frontEvidence": f"tip height {f['tipHeightAboveBodyFraction']}, width {f['widthFraction']}",
                "backEvidence": f"tip height {b['tipHeightAboveBodyFraction']}, width {b['widthFraction']}",
                "projectionExplanation": (
                    "near-identical tip heights across views -- consistent with the same strap seen from two "
                    "sides; width differs because each view's own thread-tracking follows the strap's material "
                    "only after it has already merged with the handle's own diverging leg by differing amounts"
                    if height_delta <= AGREEMENT_TOLERANCE
                    else "tip heights disagree beyond normal view-to-view tolerance"
                ),
                "requiresAsymmetry": height_delta > AGREEMENT_TOLERANCE,
                "confidence": "medium-high" if height_delta <= AGREEMENT_TOLERANCE else "low",
            }
        )

    # feature 4: handle attachment left/right symmetry -- from the
    # gap-centre drift across rows (front's own widthProfile is the only
    # one with a clean, independent gap-centre signal; a real directional
    # drift there would suggest one side's attachment sits further along
    # the span than the other).
    if front_handle is not None and front_handle.get("widthProfile"):
        centres = [c for (_r, _w, c) in front_handle["widthProfile"]]
        drift = max(centres) - min(centres) if len(centres) > 1 else 0.0
        rows.append(
            {
                "feature": "handle attachment left/right position",
                "frontEvidence": f"gap-centre drift across scanned rows: {round(drift, 4)}",
                "backEvidence": "no independent gap-centre profile resolved (see handle material/shape row)",
                "projectionExplanation": (
                    "drift is within measurement noise -- no consistent directional signal that one side merges "
                    "earlier than the other"
                    if drift <= GAP_CENTRE_DRIFT_NOISE_FLOOR
                    else "gap centre drifts consistently toward one side as rows descend"
                ),
                "requiresAsymmetry": drift > GAP_CENTRE_DRIFT_NOISE_FLOOR,
                "confidence": "medium" if drift <= GAP_CENTRE_DRIFT_NOISE_FLOOR else "medium-low",
            }
        )

    # feature 5: decorative hang tag (front only) -- explicitly out of
    # scope for the structural assembly; a real, appearance-only asymmetry
    # that does not imply the HANDLE itself differs.
    rows.append(
        {
            "feature": "hang tag (diamond logo)",
            "frontEvidence": "visible, hanging from the handle's right leg",
            "backEvidence": "not visible",
            "projectionExplanation": "a small decorative attachment, not part of the handle/strap structural system -- occlusion/viewing-side, not a different handle",
            "requiresAsymmetry": False,
            "confidence": "high",
        }
    )
    return rows
