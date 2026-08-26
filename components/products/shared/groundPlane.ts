/**
 * The shared floor every product rests its own geometry on. Kept as one
 * engine-level constant — not per-product — so the ground/shadow plane
 * never jumps around when the customer switches which bag they're viewing.
 */
export const PRODUCT_GROUND_Y = -0.62;
