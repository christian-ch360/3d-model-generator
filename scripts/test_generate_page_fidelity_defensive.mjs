#!/usr/bin/env node
// Regression test for the defensive rendering fix in
// app/generate/page.tsx's reconstruction-fidelity panel (formatPercent/
// formatScoreField + optional-chained access throughout). This file is a
// standalone reproduction of that exact logic (not the .tsx module itself,
// since page.tsx is a React client component with no test harness in this
// project -- see package.json, no jest/vitest dependency exists here,
// matching the Python reconstruction tests' own "pure stdlib, run directly"
// convention rather than introducing a new test framework for one file).
//
// Exercises five response shapes: (1) a full modern response, (2) a
// legacy/partial response missing every Phase 13+ field entirely, (3) a
// response with reconstructionFidelity present but handleContourBreakdown
// missing, (4) reconstructionFidelity entirely null, (5) handleContour
// Breakdown present but its own components missing. Confirms none throw --
// this is the runtime crash class fixed at app/generate/page.tsx:568
// ("Cannot convert undefined or null to object" from an unguarded
// Object.entries(...handleContourBreakdown.components)).
//
// Run directly:
//   node scripts/test_generate_page_fidelity_defensive.mjs

function formatPercent(value) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "n/a";
}

function formatScoreField(field) {
  if (!field) return "n/a";
  return typeof field.score === "number" ? `${(field.score * 100).toFixed(1)}%` : field.reason ?? "n/a";
}

function renderFidelityPanel(rf) {
  const lines = [];
  lines.push(`Reconstruction fidelity: ${typeof rf?.compositeScore === "number" ? rf.compositeScore : "n/a"}/100`);
  lines.push(`Silhouette match: ${formatPercent(rf?.silhouetteFidelity?.meanIoU)}`);
  lines.push(`Proportions: ${formatPercent(rf?.proportionFidelity?.score)}`);
  lines.push(
    `Component recovery: ${formatPercent(rf?.componentRecovery?.score)} (` +
      `${rf?.componentRecovery?.bridged?.length ?? 0}/${rf?.componentRecovery?.expected?.length ?? 0} found` +
      `${(rf?.componentRecovery?.missingEntirely?.length ?? 0) > 0 ? `, missing: ${rf?.componentRecovery?.missingEntirely?.join(", ")}` : ""})`
  );
  lines.push(
    `Surface-feature recovery: ${formatPercent(rf?.surfaceFeatureRecovery?.score)} (` +
      `${rf?.surfaceFeatureRecovery?.appliedAsGeometry?.length ?? 0}/${rf?.surfaceFeatureRecovery?.expected?.length ?? 0} applied` +
      `${(rf?.surfaceFeatureRecovery?.missingEntirely?.length ?? 0) > 0 ? `, missing: ${rf?.surfaceFeatureRecovery?.missingEntirely?.join(", ")}` : ""})`
  );
  lines.push(`Multi-view consistency: ${formatPercent(rf?.multiViewConsistency?.score)}`);
  lines.push(
    `Handle: ${rf?.handleRecovery == null ? "n/a" : rf.handleRecovery.reconstructed ? "reconstructed" : "not reconstructed"} ` +
      `(${formatPercent(rf?.handleRecovery?.score)}${
        rf?.handleRecovery?.sourceViews && rf.handleRecovery.sourceViews.length > 0 ? `, from ${rf.handleRecovery.sourceViews.join("+")}` : ""
      })`
  );
  lines.push(`Straps: ${formatPercent(rf?.strapRecovery?.score)}`);
  lines.push(`Front structure: ${formatPercent(rf?.frontStructureRecovery?.score)}`);
  lines.push(`Handle shape fidelity: ${formatScoreField(rf?.handleShapeFidelity)}`);
  lines.push(`Handle negative-space fidelity: ${formatScoreField(rf?.handleNegativeSpaceFidelity)}`);
  lines.push(`Strap shape fidelity: ${formatScoreField(rf?.strapShapeFidelity)}`);
  lines.push(`Top structure fidelity: ${formatScoreField(rf?.topStructureFidelity)}`);
  lines.push(`Handle assembly fidelity: ${formatScoreField(rf?.handleAssemblyFidelity)}`);
  lines.push(`Evidence-weighted assembly fidelity: ${formatScoreField(rf?.evidenceWeightedAssemblyFidelity)}`);
  lines.push(`Top-resolution gain: ${formatScoreField(rf?.topResolutionGain)}`);
  lines.push(
    `Handle error breakdown (dominant: ${rf?.handleContourBreakdown?.dominantErrorSource ?? "n/a"}): ` +
      `${
        Object.entries(rf?.handleContourBreakdown?.components ?? {})
          .filter(([, v]) => v != null)
          .map(([k, v]) => `${k}=${(v * 100).toFixed(0)}%`)
          .join(", ") || "n/a"
      }`
  );
  return lines;
}

const scenarios = {
  "1. full modern response": {
    compositeScore: 78,
    silhouetteFidelity: { meanIoU: 0.9267 },
    proportionFidelity: { score: 0.81 },
    componentRecovery: { score: 0.85, bridged: ["handle", "straps"], expected: ["handle", "straps"], missingEntirely: [] },
    surfaceFeatureRecovery: { score: 0.6, appliedAsGeometry: ["zipper"], expected: ["zipper", "logo"], missingEntirely: ["logo"] },
    multiViewConsistency: { score: 0.9 },
    handleRecovery: { reconstructed: true, score: 0.9, sourceViews: ["front", "top"] },
    strapRecovery: { score: 1.0 },
    frontStructureRecovery: { score: 0.7 },
    handleShapeFidelity: { score: 0.2539 },
    handleNegativeSpaceFidelity: { score: 0.8957 },
    strapShapeFidelity: { score: 1.0 },
    topStructureFidelity: { score: 0.7946 },
    handleAssemblyFidelity: { score: 0.5108 },
    evidenceWeightedAssemblyFidelity: { score: 1.0 },
    topResolutionGain: { score: 0.02 },
    handleContourBreakdown: {
      dominantErrorSource: "attachmentGeometry",
      components: { outerContourWidth: 0.1, thicknessHeight: 0.05, negativeSpaceWidth: 0.02, negativeSpaceHeight: 0.01, attachmentGeometry: 0.938 },
    },
  },
  "2. legacy/partial response (pre-Phase-13 shape)": {
    compositeScore: 62,
    silhouetteFidelity: { meanIoU: 0.81 },
    proportionFidelity: { score: 0.7 },
    componentRecovery: { score: 0.5, bridged: [], expected: ["handle"], missingEntirely: ["handle"] },
    surfaceFeatureRecovery: { score: 0, appliedAsGeometry: [], expected: [], missingEntirely: [] },
    multiViewConsistency: { score: 0.6 },
    handleRecovery: { reconstructed: false, score: 0 },
    strapRecovery: { score: 0.4 },
    frontStructureRecovery: { score: 0.3 },
    // handleShapeFidelity, handleNegativeSpaceFidelity, strapShapeFidelity,
    // topStructureFidelity, handleAssemblyFidelity,
    // evidenceWeightedAssemblyFidelity, topResolutionGain,
    // handleContourBreakdown: all absent entirely (older schema).
  },
  "3. reconstructionFidelity present, handleContourBreakdown missing": {
    compositeScore: 70,
    silhouetteFidelity: { meanIoU: 0.9 },
    proportionFidelity: { score: 0.8 },
    componentRecovery: { score: 0.8, bridged: ["handle"], expected: ["handle"], missingEntirely: [] },
    surfaceFeatureRecovery: { score: 0.5, appliedAsGeometry: [], expected: ["zipper"], missingEntirely: ["zipper"] },
    multiViewConsistency: { score: 0.85 },
    handleRecovery: { reconstructed: true, score: 0.8 },
    strapRecovery: { score: 0.9 },
    frontStructureRecovery: { score: 0.6 },
    handleShapeFidelity: { score: null, reason: "insufficient evidence" },
    handleNegativeSpaceFidelity: { score: 0.85 },
    strapShapeFidelity: { score: 1.0 },
    topStructureFidelity: { score: null, reason: "not computed" },
    handleAssemblyFidelity: { score: 0.4 },
    evidenceWeightedAssemblyFidelity: { score: 1.0 },
    topResolutionGain: { score: null, reason: "no resolution sweep supplied" },
    // handleContourBreakdown deliberately absent.
  },
  "4. reconstructionFidelity entirely null": null,
  "5. handleContourBreakdown present but components missing": {
    compositeScore: 55,
    handleContourBreakdown: { dominantErrorSource: null },
  },
};

let allOk = true;
for (const [name, rf] of Object.entries(scenarios)) {
  try {
    const out = renderFidelityPanel(rf);
    console.log(`OK   ${name}`);
    for (const line of out) console.log(`       ${line}`);
  } catch (err) {
    allOk = false;
    console.log(`FAIL ${name}: ${err.stack}`);
  }
}
console.log(allOk ? "\nPASS: no scenario threw" : "\nFAIL: at least one scenario threw");
process.exit(allOk ? 0 : 1);
