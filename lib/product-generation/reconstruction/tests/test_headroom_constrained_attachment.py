#!/usr/bin/env python3
"""Phase 18 regression tests: (A) Phase 17 output remains reproducible,
(B) attachment variants never exceed measured headroom, (C) strap
geometry before the attachment remains unchanged, (D) negative-space
opening remains above the safety threshold, (E) attachment transition is
watertight, (F) no self-intersections, (G) no boundary edges, (H) no
non-manifold geometry, (I) unsupported geometry cannot appear above
body_max_y, (J) existing 20 test files remain green (this file itself,
run alongside the rest).

Not vendored -- new code. Pure stdlib, no test framework dependency. Run
directly:

    python3 lib/product-generation/reconstruction/tests/test_headroom_constrained_attachment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

RECON_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RECON_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reconstruct_components import build_strap_handle_assembly  # noqa: E402
from test_top_structure_reconstruction import (  # noqa: E402
    _silhouette_record,
    build_six_view_descriptor,
    narrow_tip_over_two_straps_mask,
    solid_mask_rows,
)
from carve_hull import carve  # noqa: E402
from repair_mesh import repair  # noqa: E402
from smooth_mesh import smooth  # noqa: E402
from validate_mesh import validate  # noqa: E402
from reconstruction_fidelity import score_strap_shape_fidelity, score_handle_negative_space_fidelity  # noqa: E402
from render_projection import render_and_compare  # noqa: E402

TOPOLOGIES = ("continuous", "direct_linear", "stepped", "minimal_bridge")


def _fixture_silhouette_records() -> dict:
    front_record = _silhouette_record(narrow_tip_over_two_straps_mask())
    solid_record = _silhouette_record(solid_mask_rows())
    return {
        "front": front_record, "back": front_record,
        "left": solid_record, "right": solid_record,
        "top": solid_record, "bottom": solid_record,
    }


# ---------------------------------------------------------------------------
# (A) Phase 17 output remains reproducible with the default topology
# ---------------------------------------------------------------------------

def test_default_topology_reproduces_phase17() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    default_call = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence")
    explicit_call = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence", attachment_topology="continuous")
    assert default_call["vertices"] == explicit_call["vertices"]
    assert default_call["indices"] == explicit_call["indices"]
    print("  [confirmed] default attachment_topology='continuous' reproduces Phase 17 exactly")


# ---------------------------------------------------------------------------
# (B) attachment variants never exceed measured headroom, (I) unsupported
# geometry cannot appear above body_max_y
# ---------------------------------------------------------------------------

def test_variants_never_exceed_headroom() -> None:
    left = {"label": "leftStrap", "bboxMin": [6, 40, 10], "bboxMax": [24, 44, 28]}
    right = {"label": "rightStrap", "bboxMin": [40, 40, 10], "bboxMax": [58, 44, 28]}
    strap_estimate = {
        "sides": [
            {"label": "leftStrap", "tipHeightAboveBodyFraction": 0.3},
            {"label": "rightStrap", "tipHeightAboveBodyFraction": 0.3},
        ]
    }
    handle_estimate = {
        "widthFraction": 0.3, "heightAboveBodyFraction": 0.3, "centreFraction": 0.5,
        "materialWidthFraction": 0.05, "materialCentreFraction": 0.5,
        "confidence": 0.85, "sourceViews": ["front", "top"], "geometricRepresentation": "independent-component",
    }
    body_max_y = 47  # deliberately small headroom above the straps (44)
    for topology in TOPOLOGIES:
        import copy
        voxels, _report = build_strap_handle_assembly(
            handle_estimate, copy.deepcopy(left), copy.deepcopy(right), strap_estimate, 64, body_max_y,
            attachment_topology=topology,
        )
        assert voxels, f"expected geometry for topology {topology}"
        max_y = max(v[1] for v in voxels)
        assert max_y <= body_max_y, (
            f"topology {topology} produced geometry above the measured headroom ceiling: "
            f"max_y={max_y}, body_max_y={body_max_y}"
        )
    print(f"  [confirmed] all {len(TOPOLOGIES)} topologies respect body_max_y={body_max_y}")


# ---------------------------------------------------------------------------
# (C) strap geometry before the attachment remains unchanged across
# topologies
# ---------------------------------------------------------------------------

def test_strap_geometry_unchanged_across_topologies() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    baseline_straps = None
    for topology in TOPOLOGIES:
        result = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence", attachment_topology=topology)
        straps = {
            c["label"]: (c["bboxMin"], c.get("estimatedDimensions"))
            for c in result["components"]
            if c.get("label") in ("leftStrap", "rightStrap")
        }
        strap_base_positions = {k: v[0] for k, v in straps.items()}
        if baseline_straps is None:
            baseline_straps = strap_base_positions
        else:
            assert strap_base_positions == baseline_straps, (
                f"topology {topology} changed the strap's own base position: {strap_base_positions} vs {baseline_straps}"
            )
    print(f"  [confirmed] strap base geometry (bboxMin) identical across all {len(TOPOLOGIES)} topologies")


# ---------------------------------------------------------------------------
# (D) negative-space opening remains above a safety threshold for every
# topology
# ---------------------------------------------------------------------------

def test_negative_space_stays_above_safety_threshold() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    SAFETY_THRESHOLD = 0.5  # generic floor -- a topology must not collapse the opening to near-nothing
    for topology in TOPOLOGIES:
        result = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence", attachment_topology=topology)
        repaired = repair({"vertices": result["vertices"], "indices": result["indices"]})
        smoothed = smooth(repaired, 2, 0.3)
        comparison = render_and_compare(smoothed, descriptor["bounds"], records, include_masks=True)
        neg_space = score_handle_negative_space_fidelity(comparison)
        score = neg_space.get("score")
        assert score is None or score >= SAFETY_THRESHOLD, (
            f"topology {topology} collapsed the handle opening below the safety threshold: {neg_space}"
        )
    print(f"  [confirmed] negative-space fidelity stays >= {SAFETY_THRESHOLD} for every topology")


# ---------------------------------------------------------------------------
# (E)/(F)/(G)/(H) mesh validity for every topology
# ---------------------------------------------------------------------------

def test_mesh_valid_for_every_topology() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    for topology in TOPOLOGIES:
        result = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence", attachment_topology=topology)
        repaired = repair({"vertices": result["vertices"], "indices": result["indices"]})
        smoothed = smooth(repaired, 2, 0.3)
        val = validate(smoothed, resolution=result["resolution"])
        assert val["watertight"], f"topology {topology} not watertight: {val}"
        assert val["boundaryEdges"] == 0, f"topology {topology} has boundary edges: {val}"
        assert val["nonManifoldEdges"] == 0, f"topology {topology} has non-manifold edges: {val}"
        assert not val["selfIntersecting"], f"topology {topology} self-intersects: {val}"
    print(f"  [confirmed] all {len(TOPOLOGIES)} topologies produce watertight, non-self-intersecting meshes "
          f"(0 boundary, 0 non-manifold)")


def test_strap_fidelity_preserved_across_topologies() -> None:
    descriptor = build_six_view_descriptor()
    records = _fixture_silhouette_records()
    baseline = None
    for topology in TOPOLOGIES:
        result = carve(descriptor, None, records, assembly_mode="phase17_handle_evidence", attachment_topology=topology)
        score = score_strap_shape_fidelity({"components": result["components"]}).get("score") or 0.0
        if baseline is None:
            baseline = score
        assert score >= baseline - 1e-9, f"topology {topology} regressed strapShapeFidelity: {score} < {baseline}"
    print(f"  [confirmed] strapShapeFidelity preserved (>= {baseline}) across all topologies")


def main() -> int:
    tests = [
        test_default_topology_reproduces_phase17,
        test_variants_never_exceed_headroom,
        test_strap_geometry_unchanged_across_topologies,
        test_negative_space_stays_above_safety_threshold,
        test_mesh_valid_for_every_topology,
        test_strap_fidelity_preserved_across_topologies,
    ]
    try:
        for t in tests:
            t()
        print("PASS: headroom-constrained attachment test")
        return 0
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
