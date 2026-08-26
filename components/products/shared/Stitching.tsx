"use client";

import { useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

interface StitchingProps {
  points: THREE.Vector3[];
  spacing?: number;
  stitchLength?: number;
  radius?: number;
  colorHex?: string;
  closed?: boolean;
}

const upAxis = new THREE.Vector3(0, 1, 0);

/**
 * Small repeated stitch marks traced along an arbitrary path, rendered as a
 * single instanced draw call — seams stay cheap no matter how many bag parts
 * (body perimeter, handles, straps) use them.
 */
export function Stitching({
  points,
  spacing = 0.03,
  stitchLength = 0.016,
  radius = 0.0032,
  colorHex = "#efe6d4",
  closed = false,
}: StitchingProps) {
  const meshRef = useRef<THREE.InstancedMesh>(null);

  const { geometry, material, matrices } = useMemo(() => {
    const curve = new THREE.CatmullRomCurve3(points, closed);
    const length = curve.getLength();
    const count = Math.max(4, Math.min(240, Math.round(length / spacing)));
    const geo = new THREE.CapsuleGeometry(radius, stitchLength, 2, 4);
    const mat = new THREE.MeshStandardMaterial({
      color: colorHex,
      roughness: 0.85,
      metalness: 0,
    });

    const tmpPos = new THREE.Vector3();
    const tmpTangent = new THREE.Vector3();
    const tmpQuat = new THREE.Quaternion();
    const tmpScale = new THREE.Vector3(1, 1, 1);

    const mats: THREE.Matrix4[] = [];
    for (let i = 0; i < count; i++) {
      const t = (i + 0.5) / count;
      curve.getPointAt(t, tmpPos);
      curve.getTangentAt(t, tmpTangent);
      tmpQuat.setFromUnitVectors(upAxis, tmpTangent.clone().normalize());
      mats.push(new THREE.Matrix4().compose(tmpPos.clone(), tmpQuat.clone(), tmpScale));
    }
    return { geometry: geo, material: mat, matrices: mats };
  }, [points, spacing, stitchLength, radius, colorHex, closed]);

  useLayoutEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    matrices.forEach((m, i) => mesh.setMatrixAt(i, m));
    mesh.instanceMatrix.needsUpdate = true;
  }, [matrices]);

  return <instancedMesh ref={meshRef} args={[geometry, material, matrices.length]} castShadow />;
}
