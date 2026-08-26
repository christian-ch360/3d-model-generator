"use client";

import { Suspense, useEffect, useMemo, useRef } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { ContactShadows, Environment, OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import * as THREE from "three";

interface GeneratedModelViewerProps {
  /** Factory exported by a generated `createXModel(options)` module. */
  createModel: (options?: Record<string, unknown>) => THREE.Group;
}

/**
 * Every generated model can come out at a different scale/position -- the
 * blockout pass authors real position/dimension values per upload, there's
 * no single fixed camera that suits all of them the way a hand-tuned
 * per-product viewerCamera does in the real configurator. This fits the
 * camera to whatever bounding sphere the loaded group actually has, once,
 * right after it mounts.
 */
function FitCameraToGroup({ group, controlsRef }: { group: THREE.Group; controlsRef: React.RefObject<OrbitControlsImpl | null> }) {
  const { camera } = useThree();

  // Three.js camera/controls objects are inherently mutable and adjusting
  // them imperatively (position, near/far, target) is the standard R3F
  // pattern for framing a scene -- not a React-state mutation bug.
  /* eslint-disable react-hooks/immutability */
  useEffect(() => {
    const box = new THREE.Box3().setFromObject(group);
    if (box.isEmpty()) return;
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const center = sphere.center;
    const radius = Math.max(sphere.radius, 0.01);

    const distance = (radius / Math.sin((Math.PI / 180) * ((camera as THREE.PerspectiveCamera).fov / 2))) * 1.35;
    camera.position.set(center.x + distance * 0.6, center.y + distance * 0.45, center.z + distance * 0.75);
    camera.near = Math.max(distance / 100, 0.01);
    camera.far = distance * 10;
    camera.updateProjectionMatrix();
    camera.lookAt(center);

    if (controlsRef.current) {
      controlsRef.current.target.copy(center);
      controlsRef.current.minDistance = radius * 0.5;
      controlsRef.current.maxDistance = radius * 8;
      controlsRef.current.update();
    }
    // Intentionally run only once per newly mounted group.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [group]);
  /* eslint-enable react-hooks/immutability */

  return null;
}

/**
 * A small standalone R3F scene for previewing a freshly-generated model --
 * deliberately separate from the real product configurator's ProductViewer
 * (which is wired to ProductConfig/ProductConfiguration and the
 * customization system). This just mounts whatever THREE.Group a generated
 * factory returns, with basic studio lighting and orbit controls, so a
 * generated model can be rotated/inspected before it's ever wired into the
 * real engine.
 */
export function GeneratedModelViewer({ createModel }: GeneratedModelViewerProps) {
  const group = useMemo(() => createModel({ castShadow: true, receiveShadow: true }), [createModel]);
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  return (
    <div className="relative h-[420px] w-full overflow-hidden rounded-lg border border-[var(--border)] bg-[var(--viewer-bg)]">
      <Canvas shadows dpr={[1, 2]} camera={{ position: [1.6, 1.1, 2.4], fov: 32 }}>
        <color attach="background" args={["#F2EFE9"]} />
        <ambientLight intensity={0.4} />
        <directionalLight position={[3, 5, 2]} intensity={0.6} castShadow />
        <Suspense fallback={null}>
          <Environment preset="studio" />
          <primitive object={group} />
          <FitCameraToGroup group={group} controlsRef={controlsRef} />
        </Suspense>
        <ContactShadows opacity={0.4} scale={20} blur={2.4} far={20} resolution={512} />
        <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />
      </Canvas>
    </div>
  );
}
