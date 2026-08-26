# Vendored subset of img2threejs

Source: https://github.com/img2threejs/img2threejs
Pinned commit: `d37b6de4920621b0091a351042b9bb89e9708b33` (branch `main`)
License: Apache License 2.0 (see `LICENSE` in this directory — full, unmodified upstream text)

## Why a subset

img2threejs also includes CS2 weapon-skin extraction, a hair pipeline, and full
character rigging/skinning (`forge/stage5_rig`). None of that applies to a
rigid/soft-goods product object (a bag), so it was not vendored. The files
below are the exact, traced set needed to go from one reference image to a
validated `ObjectSculptSpec` and from that spec to a compiling
`createXModel(options): THREE.Group` TypeScript factory — traced by hand
through every `import`, not guessed.

## What was vendored

```
forge/next.py
forge/state.py
forge/_shared/{status_banner,workflow_state,jpeg,image_hash,spec_search,
               spec_search_profiles.json,pipeline_routing,chirality,
               feature_acceptance_policy,material_physics,sdf_primitives,
               vertex_paint,subdivision,artifact_cache}.py
forge/stage1_intake/{probe_image,check_reference_admission,
                     build_detail_inventory,extract_pbr_evidence,
                     extract_part_color_recipe}.py
forge/stage2_spec/{new_pre_spec_assessment,new_sculpt_spec,
                   validate_sculpt_spec,hair_profile}.py
forge/stage3_build/{generate_threejs_factory,orchestrate_passes,
                    visual_hull}.py
forge/stage4_review/{make_comparison_sheet,diagnose_render,append_review,
                     check_part_coverage,geometry_integrity,
                     self_intersection,cs2_review}.py
```

`hair_profile.py` and `cs2_review.py` are pulled in only because
`validate_sculpt_spec.py` and `append_review.py` import them directly for
unrelated fields (hair/CS2 specs) — they're required for the module to
import cleanly, even though nothing in our usage exercises their logic.

Also vendored (data, not code — required at runtime, not import time):
`docs/specs/vocabulary/{core_3d.jsonl,core_3d_reconstruction.jsonl,README.md}`.
`new_pre_spec_assessment.py` runs a local BM25 search over these vocabulary
files for the `core_3d` collection (the non-CS2, non-character default) —
discovered by running the script, which failed until these were added.

## Modifications

**None.** Every file above is byte-identical to the pinned commit. Per
Apache-2.0 §4(b), if any of these files are ever edited going forward, add a
prominent notice of the change at the top of that file.

## Runtime notes

Each script configures its own `sys.path` relative to its own file location
(e.g. `Path(__file__).resolve().parent.parent / "_shared"`), so the
`forge/_shared`, `forge/stage1_intake`, etc. sibling layout above must be
preserved exactly — do not flatten or rename these directories.

100% of these files are deterministic, stdlib-only Python (no network calls,
no LLM/vision API calls of their own — verified by reading every stage1/stage4
script that could plausibly hide one). Vision judgment and spec authorship
are performed by whatever coding agent drives the skill; these scripts only
validate, gate, and (for stage3) deterministically compile a finished spec
into TypeScript.
