#!/usr/bin/env node
// Phase 26 regression test: the zero-configuration /generate upload path,
// exercised against the REAL, RUNNING dev server (not a unit test) --
// per this project's own established convention (no JS test framework in
// this repo; see scripts/test_generate_page_fidelity_defensive.mjs for
// the same "pure Node, run directly" pattern).
//
// Covers the customer-visible outcomes Phase 26 investigated and fixed:
// a valid six-photo upload (in any order) must succeed, an invalid file
// must produce a distinct "couldn't be processed" message rather than
// being conflated with "add more photos", and a genuinely too-small
// photo set must still correctly ask for more. Also re-confirms Phase 25's
// own geometry-invariance numbers hold through this exact same endpoint.
//
// Requires the dev server running at http://localhost:3000 (see
// .claude/launch.json's "product-customizer-dev" configuration).
//
// Run directly:
//   node scripts/test_zero_config_upload_e2e.mjs

import { readFile } from "node:fs/promises";
import path from "node:path";

const BASE_URL = process.env.GENERATE_TEST_BASE_URL ?? "http://localhost:3000";
const FIXTURE_DIR = path.join(
  process.cwd(),
  "generated-products/gen-6f5acfe92e02e11a/input"
);

const EXPECTED = {
  width: 0.7943,
  depth: 0.4615,
  ratio: 1.7212,
  source: "top_bottom",
  triangleCount: 27408,
  watertight: true,
  selfIntersecting: false,
};

async function loadSlot(slot) {
  const bytes = await readFile(path.join(FIXTURE_DIR, `${slot}.png`));
  return new Blob([bytes], { type: "image/png" });
}

async function postPhotos(order, extraBlobs = []) {
  const form = new FormData();
  for (const slot of order) {
    form.append("photos", await loadSlot(slot), `${slot}.png`);
  }
  for (const blob of extraBlobs) {
    form.append("photos", blob.data, blob.name);
  }
  const res = await fetch(`${BASE_URL}/api/products/generate`, { method: "POST", body: form });
  const json = await res.json().catch(() => null);
  return { status: res.status, json };
}

function assertGeometryMatchesExpected(name, json) {
  const dc = json?.alignment?.depthCalibration ?? {};
  const dims = json?.alignment?.dimensions ?? {};
  const hull = json?.hull ?? {};
  const mv = json?.meshValidation ?? {};
  const checks = [
    ["stage", json?.stage, "mesh-smoothed"],
    ["width", dims.width, EXPECTED.width],
    ["depth", dims.depth, EXPECTED.depth],
    ["ratio", dc.physicalWidthDepthRatio, EXPECTED.ratio],
    ["source", dc.depthCalibrationSource, EXPECTED.source],
    ["triangleCount", hull.triangleCount, EXPECTED.triangleCount],
    ["watertight", mv.watertight, EXPECTED.watertight],
    ["selfIntersecting", mv.selfIntersecting, EXPECTED.selfIntersecting],
  ];
  for (const [field, actual, expected] of checks) {
    if (actual !== expected) {
      throw new Error(`${name}: ${field} mismatch -- expected ${expected}, got ${actual}`);
    }
  }
  const vc = json?.viewClassification ?? {};
  if (vc.standingCount !== 4 || vc.flatCount !== 2) {
    throw new Error(`${name}: expected 4 standing + 2 flat, got standing=${vc.standingCount} flat=${vc.flatCount}`);
  }
}

const ORDERS = {
  "1. canonical": ["front", "back", "left", "right", "top", "bottom"],
  "2. scrambled": ["left", "top", "front", "bottom", "right", "back"],
  "3a. random permutation A": ["right", "front", "bottom", "left", "back", "top"],
  "3b. random permutation B": ["top", "left", "back", "bottom", "front", "right"],
  "5. reverse order": ["bottom", "top", "right", "left", "back", "front"],
  "6. top/bottom swapped": ["front", "back", "left", "right", "bottom", "top"],
  "7. front/back swapped": ["back", "front", "left", "right", "top", "bottom"],
  "8. left/right swapped": ["front", "back", "right", "left", "top", "bottom"],
  "9. both pairs swapped (Order C)": ["back", "front", "right", "left", "top", "bottom"],
};

async function testValidOrders() {
  for (const [name, order] of Object.entries(ORDERS)) {
    const { status, json } = await postPhotos(order);
    if (status !== 200) throw new Error(`${name}: expected HTTP 200, got ${status}`);
    assertGeometryMatchesExpected(name, json);
    console.log(`  [confirmed] ${name}: HTTP 200, mesh-smoothed, geometry matches Phase 25's own expected values`);
  }
}

async function testInsufficientPhotos() {
  const { status, json } = await postPhotos(["front", "back"]);
  if (status !== 200) throw new Error(`expected HTTP 200, got ${status}`);
  if (json.stage !== "awaiting-views") throw new Error(`expected stage=awaiting-views, got ${json.stage}`);
  if (!/more photos/i.test(json.message)) {
    throw new Error(`expected an "add more photos" style message, got: ${json.message}`);
  }
  if ((json.viewClassification?.failedPhotoIndexes ?? []).length !== 0) {
    throw new Error("expected no failed photo indexes for a genuinely-too-small, all-valid upload");
  }
  console.log(`  [confirmed] 2 valid photos -> insufficient-imagery message (not conflated with invalid-file case): "${json.message}"`);
}

async function testInvalidFile() {
  const invalidBlob = { data: new Blob([Buffer.from("not a real image")], { type: "image/png" }), name: "invalid.png" };
  const order = ["front", "back", "left", "top", "bottom"]; // only 3 standing (missing right) + the invalid file below
  const { status, json } = await postPhotos(order, [invalidBlob]);
  if (status !== 200) throw new Error(`expected HTTP 200, got ${status}`);
  if (json.stage !== "awaiting-views") throw new Error(`expected stage=awaiting-views, got ${json.stage}`);
  if (!/couldn't be processed/i.test(json.message)) {
    throw new Error(`expected a "couldn't be processed" message distinct from "add more photos", got: ${json.message}`);
  }
  const failed = json.viewClassification?.failedPhotoIndexes ?? [];
  if (failed.length !== 1) throw new Error(`expected exactly 1 failed photo index, got ${JSON.stringify(failed)}`);
  console.log(`  [confirmed] 1 invalid file among otherwise-valid photos -> distinct "couldn't be processed" message ` +
    `(failedPhotoIndexes=${JSON.stringify(failed)}): "${json.message}"`);
}

async function main() {
  const tests = [
    ["Valid six-photo uploads (canonical, scrambled, 2 random permutations, reverse, all 4 pair-swap combinations)", testValidOrders],
    ["Two-photo upload correctly reports insufficient imagery", testInsufficientPhotos],
    ["Invalid file correctly reports 'could not be processed', not 'add more photos'", testInvalidFile],
  ];
  let failures = 0;
  for (const [label, fn] of tests) {
    console.log(`\n=== ${label} ===`);
    try {
      await fn();
    } catch (err) {
      failures += 1;
      console.error(`FAIL: ${err.message}`);
    }
  }
  console.log(failures === 0 ? "\nPASS: zero-config upload e2e test" : `\nFAIL: ${failures} test group(s) failed`);
  process.exit(failures === 0 ? 0 : 1);
}

main();
