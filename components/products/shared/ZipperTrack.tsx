"use client";

import { useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { HardwareOption } from "@/types/configurator";
import { createHardwareMaterial, createZipperTapeMaterial } from "@/lib/materials";

interface ZipperTrackProps {
  curve: THREE.CatmullRomCurve3;
  hardware: HardwareOption;
  tapeColorHex: string;
  tapeRadius?: number;
  toothRadius?: number;
  toothSpacing?: number;
}

const zAxis = new THREE.Vector3(0, 0, 1);

/**
 * Teeth rendered as small rings threaded around the tape tube — rotationally
 * symmetric around the tangent, so unlike a flat tooth shape they read
 * correctly as a coiled metal track from any camera angle, on any curve.
 */
function useToothMatrices(curve: THREE.CatmullRomCurve3, spacing: number) {
  return useMemo(() => {
    const length = curve.getLength();
    const count = Math.max(6, Math.round(length / spacing));
    const tmpPos = new THREE.Vector3();
    const tmpTangent = new THREE.Vector3();
    const tmpQuat = new THREE.Quaternion();
    const matrices: THREE.Matrix4[] = [];
    for (let i = 0; i < count; i++) {
      const t = (i + 0.5) / count;
      curve.getPointAt(t, tmpPos);
      curve.getTangentAt(t, tmpTangent);
      tmpQuat.setFromUnitVectors(zAxis, tmpTangent.clone().normalize());
      matrices.push(new THREE.Matrix4().compose(tmpPos.clone(), tmpQuat.clone(), new THREE.Vector3(1, 1, 1)));
    }
    return matrices;
  }, [curve, spacing]);
}

/**
 * A real zipper track — fabric tape tube plus instanced metal tooth rings —
 * shared by every product that needs a zipper, on whatever curve that
 * product's opening or pocket follows. Each product adds its own
 * slider/pull mesh (hang direction is inherently orientation-specific, so
 * it isn't worth abstracting away here).
 */
export function ZipperTrack({
  curve,
  hardware,
  tapeColorHex,
  tapeRadius = 0.009,
  toothRadius = 0.019,
  toothSpacing = 0.024,
}: ZipperTrackProps) {
  const metalMaterial = useMemo(() => createHardwareMaterial(hardware), [hardware]);
  const tapeMaterial = useMemo(() => createZipperTapeMaterial(tapeColorHex), [tapeColorHex]);

  const tapeGeometry = useMemo(() => new THREE.TubeGeometry(curve, 64, tapeRadius, 8, false), [curve, tapeRadius]);
  const toothGeometry = useMemo(() => new THREE.TorusGeometry(toothRadius, toothRadius * 0.34, 6, 10), [toothRadius]);
  const toothMatrices = useToothMatrices(curve, toothSpacing);
  const toothRef = useRef<THREE.InstancedMesh>(null);

  useLayoutEffect(() => {
    const mesh = toothRef.current;
    if (!mesh) return;
    toothMatrices.forEach((m, i) => mesh.setMatrixAt(i, m));
    mesh.instanceMatrix.needsUpdate = true;
  }, [toothMatrices]);

  return (
    <group>
      <mesh geometry={tapeGeometry} material={tapeMaterial} castShadow />
      <instancedMesh ref={toothRef} args={[toothGeometry, metalMaterial, toothMatrices.length]} castShadow />
    </group>
  );
}
