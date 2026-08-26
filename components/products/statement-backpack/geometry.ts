// Shared silhouette constants for the Statement Backpack, matched against
// the reference photography: a tall panel body — mostly straight-sided,
// with rounded corners rather than a fully rounded/cylindrical cross
// section — split by a front seam into an upper flap texture zone and a
// lower body zone, with a single top handle and two adjustable straps.
export const PACK_WIDTH_TOP = 0.92;
export const PACK_WIDTH_BOTTOM = 0.87;
export const PACK_HEIGHT = 1.28;
/** Reconciled against the actual product photography (3/4 views clearly
 * show a real, visible side gusset — not a flat slab) rather than the
 * numeric spec sheet alone, which conflicted with itself (19x13x2 vs.
 * 17x4x13). At this file's scale (PACK_HEIGHT 1.28 = 19"), this targets
 * ~3" of physical depth: slim and fashion-oriented, but with genuine
 * constructed volume — not a hard-shell case, not a flat panel. */
export const PACK_DEPTH = 0.15;
export const PACK_CORNER_RADIUS = 0.1;
/** Height fraction (from the bottom) where the flap/body texture seam sits. */
export const PACK_SEAM_RATIO = 0.57;
/** Front/back rounding — kept shallow relative to depth so the panel reads
 * as constructed soft leather goods (flat face, softly folded edge), not a
 * uniformly rounded hard-shell case. */
export const PACK_BEVEL_THICKNESS = 0.026;
export const PACK_BEVEL_SIZE = 0.022;
export const PACK_FLAT_Z = PACK_DEPTH / 2 + PACK_BEVEL_THICKNESS;

/** The body's width at a given height — a simple linear taper, matching the
 * reference's nearly-straight sides, evaluated identically by the flap and
 * lower-body pieces so they meet the seam with no gap or overlap. */
export function packWidthAt(y: number): number {
  const t = Math.min(Math.max(y / PACK_HEIGHT, 0), 1);
  return PACK_WIDTH_BOTTOM + (PACK_WIDTH_TOP - PACK_WIDTH_BOTTOM) * t;
}
