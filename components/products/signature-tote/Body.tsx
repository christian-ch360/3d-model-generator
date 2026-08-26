"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { MaterialOption } from "@/types/configurator";
import { createLeatherMaterial } from "@/lib/materials";
import { applyEdgeTint, applyPillowBulge, roundedRectPerimeter, tonalThreadColor } from "@/lib/geometryUtils";
import { Stitching } from "../shared/Stitching";
import { BAG_CORNER_RADIUS, BAG_DEPTH, BAG_HEIGHT, BAG_WIDTH_BOTTOM, BAG_WIDTH_TOP } from "./geometry";

interface BagBodyProps {
  colorHex: string;
  surface: MaterialOption["surface"];
}

const BEVEL_THICKNESS = 0.055;
const BEVEL_SIZE = 0.05;
const SIDE_BULGE = 0.032;
const FLAT_Z = BAG_DEPTH / 2 + BEVEL_THICKNESS;

function buildBodyShape(): THREE.Shape {
  const shape = new THREE.Shape();
  const halfTop = BAG_WIDTH_TOP / 2;
  const halfBottom = BAG_WIDTH_BOTTOM / 2;
  const rTop = BAG_CORNER_RADIUS;
  const rBottom = BAG_CORNER_RADIUS * 0.55;

  shape.moveTo(-halfBottom + rBottom, 0);
  shape.lineTo(halfBottom - rBottom, 0);
  shape.quadraticCurveTo(halfBottom, 0, halfBottom, rBottom);
  shape.quadraticCurveTo(halfBottom + SIDE_BULGE, BAG_HEIGHT * 0.52, halfTop, BAG_HEIGHT - rTop);
  shape.quadraticCurveTo(halfTop, BAG_HEIGHT, halfTop - rTop, BAG_HEIGHT);
  shape.lineTo(-halfTop + rTop, BAG_HEIGHT);
  shape.quadraticCurveTo(-halfTop, BAG_HEIGHT, -halfTop, BAG_HEIGHT - rTop);
  shape.quadraticCurveTo(-halfBottom - SIDE_BULGE, BAG_HEIGHT * 0.52, -halfBottom, rBottom);
  shape.quadraticCurveTo(-halfBottom, 0, -halfBottom + rBottom, 0);

  return shape;
}

/**
 * The main tote body: a gently bulging, softly beveled leather panel (not a
 * flat mathematical box) with a tonal stitched border and darkened edge
 * paint tracing the panel seam.
 */
export function BagBody({ colorHex, surface }: BagBodyProps) {
  const geometry = useMemo(() => {
    const shape = buildBodyShape();
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: BAG_DEPTH,
      bevelEnabled: true,
      bevelThickness: BEVEL_THICKNESS,
      bevelSize: BEVEL_SIZE,
      bevelSegments: 8,
      curveSegments: 32,
    });
    geo.translate(0, 0, -BAG_DEPTH / 2);
    geo.computeVertexNormals();

    applyPillowBulge(geo, 0.02, BAG_WIDTH_TOP / 2, BAG_HEIGHT / 2, BAG_HEIGHT / 2);
    applyEdgeTint(geo, FLAT_Z, -FLAT_Z, BEVEL_THICKNESS * 1.2, 0.86);

    return geo;
  }, []);

  const material = useMemo(() => {
    const m = createLeatherMaterial(surface, colorHex);
    m.vertexColors = true;
    return m;
  }, [surface, colorHex]);

  const stitchColor = useMemo(() => tonalThreadColor(colorHex), [colorHex]);

  const frontPerimeter = useMemo(() => {
    const halfW = (BAG_WIDTH_TOP / 2) * 0.86;
    const halfH = (BAG_HEIGHT / 2) * 0.82;
    const centerY = BAG_HEIGHT / 2;
    return roundedRectPerimeter(halfW, halfH, 0.16, FLAT_Z + 0.007).map(
      (p) => new THREE.Vector3(p.x, p.y + centerY, p.z)
    );
  }, []);

  const backPerimeter = useMemo(
    () => frontPerimeter.map((p) => new THREE.Vector3(p.x, p.y, -p.z)),
    [frontPerimeter]
  );

  return (
    <group>
      <mesh geometry={geometry} material={material} castShadow receiveShadow />
      <Stitching points={frontPerimeter} closed colorHex={stitchColor} />
      <Stitching points={backPerimeter} closed colorHex={stitchColor} />
    </group>
  );
}
