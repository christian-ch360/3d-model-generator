"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { ContactShadows, Environment, Lightformer, OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { ProductModel } from "@/components/products/ProductModel";
import type { ProductConfig, ProductConfiguration } from "@/types/configurator";
import { ViewerControls } from "./ViewerControls";
import { PRODUCT_GROUND_Y } from "@/components/products/shared/groundPlane";

interface ProductViewerProps {
  product: ProductConfig;
  config: ProductConfiguration;
  registerSnapshot: (fn: () => string | null) => void;
}

function SnapshotRegistrar({ registerSnapshot }: { registerSnapshot: ProductViewerProps["registerSnapshot"] }) {
  const { gl, scene, camera } = useThree();
  useEffect(() => {
    registerSnapshot(() => {
      try {
        gl.render(scene, camera);
        return gl.domElement.toDataURL("image/png");
      } catch {
        return null;
      }
    });
  }, [gl, scene, camera, registerSnapshot]);
  return null;
}

function StudioLighting() {
  return (
    <Environment resolution={384} frames={1}>
      <group rotation={[0, Math.PI / 3, 0]}>
        {/* Large soft key — a big overhead softbox */}
        <Lightformer
          form="rect"
          intensity={2.4}
          color="#ffffff"
          position={[0, 6.5, 1.5]}
          rotation={[Math.PI / 2.15, 0, 0]}
          scale={[10, 10, 1]}
        />
        {/* Fill — gentle warm bounce from camera-left */}
        <Lightformer
          form="rect"
          intensity={0.9}
          color="#f4ece0"
          position={[-5.5, 1.3, 3]}
          scale={[3, 6, 1]}
        />
        {/* Secondary fill / edge highlight from camera-right */}
        <Lightformer
          form="rect"
          intensity={1.2}
          color="#ffffff"
          position={[5.5, 1.6, -1.5]}
          scale={[3, 6.5, 1]}
        />
        {/* Rim — separates the bag from the backdrop */}
        <Lightformer
          form="rect"
          intensity={1.1}
          color="#ffffff"
          position={[0, 1.4, -5.5]}
          scale={[7, 4.5, 1]}
        />
        {/* Low, quiet base bounce so shadowed leather never goes fully black */}
        <Lightformer
          form="circle"
          intensity={0.35}
          color="#ffffff"
          position={[0, -2.5, 2]}
          scale={[6, 6, 1]}
        />
      </group>
    </Environment>
  );
}

export function ProductViewer({ product, config, registerSnapshot }: ProductViewerProps) {
  const [hasInteracted, setHasInteracted] = useState(false);
  const [isReady, setIsReady] = useState(false);
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const camera = product.viewerCamera;

  useEffect(() => {
    const t = setTimeout(() => setIsReady(true), 650);
    return () => clearTimeout(t);
  }, []);

  const handleReset = () => {
    controlsRef.current?.reset();
  };

  return (
    <div className="relative h-full w-full overflow-hidden bg-[var(--viewer-bg)]">
      <Canvas
        // Remounts (and re-frames the camera) only when the product itself
        // changes — color/material/hardware edits never touch this.
        key={product.id}
        shadows
        dpr={[1, 2]}
        gl={{ antialias: true, preserveDrawingBuffer: true }}
        camera={{ position: camera.position, fov: camera.fov }}
        onPointerDown={() => setHasInteracted(true)}
        onWheel={() => setHasInteracted(true)}
      >
        <color attach="background" args={["#F2EFE9"]} />
        <ambientLight intensity={0.28} />
        <directionalLight
          position={[3, 5, 2]}
          intensity={0.55}
          castShadow
          shadow-mapSize={[2048, 2048]}
          shadow-bias={-0.0004}
        />

        <Suspense fallback={null}>
          <StudioLighting />
          <ProductModel product={product} config={config} />
          <SnapshotRegistrar registerSnapshot={registerSnapshot} />
        </Suspense>

        <ContactShadows
          position={[0, PRODUCT_GROUND_Y - 0.001, 0]}
          opacity={0.5}
          scale={8}
          blur={2.6}
          far={2.2}
          resolution={512}
          color="#1a1712"
        />

        <OrbitControls
          ref={controlsRef}
          makeDefault
          enableDamping
          dampingFactor={0.08}
          minDistance={camera.minDistance}
          maxDistance={camera.maxDistance}
          minPolarAngle={Math.PI * 0.22}
          maxPolarAngle={Math.PI * 0.58}
          autoRotate={!hasInteracted}
          autoRotateSpeed={0.7}
          onStart={() => setHasInteracted(true)}
          target={camera.target}
        />
      </Canvas>

      <div
        className={`absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[var(--viewer-bg)] transition-opacity duration-500 ease-out ${
          isReady ? "pointer-events-none opacity-0" : "opacity-100"
        }`}
      >
        <div className="h-8 w-8 animate-spin rounded-full border border-[var(--border)] border-t-[var(--foreground)]" />
        <p className="text-[11px] font-medium uppercase tracking-[0.22em] text-[var(--secondary)]">
          Preparing your {product.category.toLowerCase()}&hellip;
        </p>
      </div>

      {isReady && <ViewerControls hasInteracted={hasInteracted} onReset={handleReset} />}
    </div>
  );
}
