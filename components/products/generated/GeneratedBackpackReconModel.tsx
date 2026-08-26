"use client";

import { useEffect, useState } from "react";
import * as THREE from "three";
import { PRODUCT_GROUND_Y } from "../shared/groundPlane";

/**
 * Adapter for the one model produced so far by the image -> 3D generation
 * pipeline (generated-products/backpack-recon-test/model.ts). Conforms to
 * the same ProceduralProductProps contract every hand-built product uses,
 * per the engine's existing "add one component + one registry entry"
 * pattern -- but ignores `config` entirely, since the generated factory has
 * no customization areas to resolve yet.
 */
export function GeneratedBackpackReconModel() {
  const [group, setGroup] = useState<THREE.Group | null>(null);

  useEffect(() => {
    let cancelled = false;
    import("@/generated-products/backpack-recon-test/model").then((mod) => {
      if (cancelled) return;
      const factory = mod.createStatementBackpackReconstructionModel;
      setGroup(factory({ castShadow: true, receiveShadow: true }));
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // The blockout assembly's own lowest point sits ~0.5 units below its
  // local origin (root is an unscaled 1x1x1 cube centered at [0,0,0]) --
  // shift it up so that point rests on the shared ground plane, matching
  // how every hand-built product is grounded.
  if (!group) return null;
  return <primitive object={group} position={[0, PRODUCT_GROUND_Y + 0.5, 0]} />;
}
