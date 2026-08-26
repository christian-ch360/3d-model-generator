// LEGACY AI PIPELINE — DISABLED
//
// This module expands an LLM-authored fragment (see specAuthoring.ts, also
// legacy) into a full ObjectSculptSpec. It is NOT imported by
// app/api/products/generate/route.ts or any other live code path. Kept as
// legacy reference -- the boilerplate-expansion PATTERN here may still be
// useful for the new deterministic multi-view component-assembly step, but
// its input type (AuthoredFragment) is inherently LLM-shaped and must not be
// wired back into production as-is.

import type { AuthoredFragment, LeanComponent, LeanMaterial } from "./specAuthoring";

/** Expands one LLM-authored component into the full ObjectSculptSpec
 * component shape, using the starter spec's own root component as the
 * boilerplate template -- the same fields a human hand-authoring this spec
 * would fill in identically every time (geometryDescriptor, actionProfile,
 * collider, destruction, etc). The LLM was never asked to reason about any
 * of this, so it's never asked to produce it. */
function expandComponent(lean: LeanComponent, template: Record<string, unknown>): Record<string, unknown> {
  const expanded = structuredClone(template);
  expanded.id = lean.id;
  expanded.name = lean.name;
  expanded.level = lean.level;
  expanded.role = lean.role;
  expanded.importance = lean.level === "macro" ? 0.8 : lean.level === "meso" ? 0.5 : 0.3;
  expanded.confidence = lean.confidence;
  expanded.primitive = "box";
  expanded.topologyClass = "assembled-solid";
  expanded.topologyRationale = lean.topologyRationale;
  expanded.parent = lean.parent;
  expanded.attachment = lean.attachment
    ? {
        parentId: lean.parent,
        parentSocket: lean.attachment.parentSocket,
        contactType: lean.attachment.contactType,
        localStart: lean.attachment.localStart,
        localEnd: lean.attachment.localEnd,
        embedDepth: lean.attachment.embedDepth,
        gapTolerance: 0,
      }
    : null;
  expanded.dimensions = { ...lean.dimensions, units: "relative" };
  // Deliberately no `scale` key here. generate_threejs_factory.py's own
  // scale_vector() checks `if "scale" in transform` FIRST, before falling
  // through to `dimensions` -- so an explicit [1,1,1] here (as this used to
  // read) doesn't mean "default scale", it means "override dimensions with
  // an identity scale", which is exactly why every generated part came out
  // as an identical unscaled unit cube regardless of its authored
  // width/height/depth. Omitting the key lets the generator apply the real
  // per-component dimensions the way it's actually designed to.
  expanded.transform = { position: lean.position, rotation: [0, 0, 0] };
  const actionProfile = expanded.actionProfile as Record<string, unknown>;
  actionProfile.animationRole = lean.id === "root" ? "root" : lean.role;
  actionProfile.sockets = [];
  expanded.material = lean.material;
  expanded.materialLayers = [lean.material];
  expanded.localFeatures = lean.localFeatures;
  expanded.deformations = [];
  expanded.joints = [];
  expanded.seams = [];
  expanded.details = [];
  expanded.evidenceRefs = ["full-object"];
  expanded.fidelityTier = "blockout";
  expanded.colorMaterialRecipe = lean.colorMaterialRecipe;
  return expanded;
}

/** Expands one LLM-authored material into the full PBR material shape,
 * using the starter spec's own "base" material as the boilerplate template
 * for fields the LLM was never asked to reason about (surfaceFrequencyBands,
 * textureProjection, shaderNotes, etc). */
function expandMaterial(lean: LeanMaterial, template: Record<string, unknown>): Record<string, unknown> {
  const expanded = structuredClone(template);
  expanded.id = lean.id;
  expanded.name = lean.name;
  expanded.baseColor = lean.baseColorHex;
  expanded.color = lean.baseColorHex;
  expanded.albedo = {
    dominant: lean.baseColorHex,
    secondary: lean.secondaryColorsHex,
    samplingNotes: "Sampled from the uploaded reference image.",
  };
  expanded.colorVariation = {
    palette: [lean.baseColorHex, ...lean.secondaryColorsHex],
    pattern: lean.secondaryColorsHex.length > 0 ? "mottled" : "solid",
    amplitude: 0.12,
    heightCorrelation: 0.2,
  };
  const roughness = expanded.roughness as Record<string, unknown>;
  roughness.base = lean.roughnessBase;
  const metalness = expanded.metalness as Record<string, unknown>;
  metalness.base = lean.metalnessBase;
  const wear = expanded.wear as Record<string, unknown>;
  wear.edgeWear = lean.edgeWear;
  // No real texture/surface evidence has been authored at blockout tier (no
  // bump pattern, no scanned map, no per-pixel reference crop) -- declaring
  // that honestly, using the generator's own documented mechanism, skips
  // procedural texture synthesis for this material. Without this, the
  // generator's `createSculptMaterial` synthesizes a texture set by default
  // and then forces the base color to white (0xffffff) on the assumption
  // that whatever it synthesized carries the real color -- silently
  // discarding the authored albedo, which is exactly why every part came
  // out white/gray regardless of its spec'd color.
  //
  // validate_textureless() requires both halves of this: an `evidence`
  // entry (not just `declared: true`), AND that none of
  // TEXTURE_AUTHORING_FIELDS is present at all -- the starter/root
  // material template this object was cloned from carries several of them
  // (normal/bump/displacement/etc default to non-"none" patterns), so they
  // have to be deleted, not merely overwritten with a "none" pattern value.
  expanded.textureless = {
    declared: true,
    evidence: ["Single reference photo at product-listing distance; no macro/grain detail resolvable at this range or at blockout fidelity."],
  };
  delete expanded.normal;
  delete expanded.bump;
  delete expanded.displacement;
  delete expanded.surfaceFrequencyBands;
  delete expanded.textureProjection;
  delete expanded.textureResolution;
  delete expanded.referencePbr;
  return expanded;
}

/**
 * Merges the LLM-authored judgment fields into the real starter spec
 * produced by the vendored `new_sculpt_spec.py`. Everything NOT touched
 * here (schemaVersion, terminologyProfile, sourceImage, qualityContract,
 * viewEvidence, etc.) is left exactly as the deterministic script wrote it.
 */
export function mergeSpecFragment(starterSpec: Record<string, unknown>, fragment: AuthoredFragment): Record<string, unknown> {
  const spec = structuredClone(starterSpec);

  const rootTemplate = (starterSpec.componentTree as Record<string, unknown>[])[0];
  const baseMaterialTemplate = (starterSpec.materials as Record<string, unknown>[])[0];

  const assessment = (spec.preSpecAssessment ?? {}) as Record<string, unknown>;
  assessment.objectClass = fragment.objectClass;
  const detailInventory = (assessment.detailInventory ?? {}) as Record<string, unknown>;
  detailInventory.details = fragment.detailInventoryDetails;
  assessment.detailInventory = detailInventory;
  spec.preSpecAssessment = assessment;

  spec.componentTree = fragment.components.map((c) => expandComponent(c, rootTemplate));
  spec.materials = fragment.materials.map((m) => expandMaterial(m, baseMaterialTemplate));
  spec.featureReviewTargets = fragment.featureReviewTargets.map((t) => ({ ...t, evidenceRefs: ["full-object"] }));
  spec.lookDevTargets = { qualityPriority: "balanced" };
  spec.lightingFromPhoto = fragment.lightingFromPhoto;

  const qualityTargets = (spec.qualityTargets ?? {}) as Record<string, unknown>;
  qualityTargets.reviewViewpoints = fragment.reviewViewpoints;
  spec.qualityTargets = qualityTargets;

  return spec;
}
