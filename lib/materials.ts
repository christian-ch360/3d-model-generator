import * as THREE from "three";
import type { HardwareOption, MaterialOption } from "@/types/configurator";

/**
 * Procedural PBR material abstraction.
 *
 * Nothing here is a flat color swap — every material carries the roughness /
 * metalness / sheen / bump characteristics a real leather or metal PBR set
 * would define. When real texture maps (albedo/normal/roughness) are ready,
 * swap the generated canvas textures below for `TextureLoader` output and
 * every consumer keeps working unchanged.
 */

let cachedPebbleBump: THREE.CanvasTexture | null = null;
let cachedCrocBump: THREE.CanvasTexture | null = null;
let cachedSuedeNoise: THREE.CanvasTexture | null = null;
let cachedAlbedoGrain: THREE.CanvasTexture | null = null;

function makeCanvas(size: number): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  return { canvas, ctx };
}

function seededRandom(seed: number) {
  let s = seed;
  return () => {
    s = (s * 9301 + 49297) % 233280;
    return s / 233280;
  };
}

/** Mottled blob pattern approximating pebbled-leather grain, used as a bump map. */
function getPebbleBumpTexture(): THREE.CanvasTexture {
  if (cachedPebbleBump) return cachedPebbleBump;
  const size = 256;
  const { canvas, ctx } = makeCanvas(size);

  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, size, size);

  const rand = seededRandom(42);
  for (let i = 0; i < 900; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 1.4 + rand() * 2.6;
    const shade = 150 + rand() * 90;
    const grad = ctx.createRadialGradient(x, y, 0, x, y, r);
    grad.addColorStop(0, `rgba(${shade},${shade},${shade},0.9)`);
    grad.addColorStop(1, "rgba(128,128,128,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(6, 6);
  cachedPebbleBump = texture;
  return texture;
}

/** Deterministic, position-keyed hash — unlike the sequential seeded RNG
 * used elsewhere, this lets the same (row, col) scale produce identical
 * jitter no matter which wrapped copy of the tile draws it, which is what
 * keeps the seamless-tiling pass below actually seamless. */
function crocHash(row: number, col: number, salt: number): number {
  let h = (row * 374761393 + col * 668265263 + salt * 2246822519) | 0;
  h = (h ^ (h >>> 13)) * 1274126177;
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296;
}

/**
 * Large, irregular, faceted scales with hard shadow edges — the actual
 * TOTE&CARRY crocodile emboss reads as bold and organic, not a soft, evenly
 * spaced dot grid. Each scale is an irregular polygon (not an ellipse) with
 * jittered size/rotation/position and a directional highlight, stroked with
 * a dark groove line for definition. Used as a bump map.
 */
function getCrocBumpTexture(): THREE.CanvasTexture {
  if (cachedCrocBump) return cachedCrocBump;
  const size = 320;
  const { canvas, ctx } = makeCanvas(size);

  ctx.fillStyle = "#242424";
  ctx.fillRect(0, 0, size, size);

  const cell = 44;
  const span = Math.ceil(size / cell) + 2;

  for (const dx of [-size, 0, size]) {
    for (const dy of [-size, 0, size]) {
      for (let row = -1; row < span; row++) {
        const rowOffsetX = row % 2 !== 0 ? cell / 2 : 0;
        for (let col = -1; col < span; col++) {
          const jitterX = (crocHash(row, col, 1) - 0.5) * cell * 0.32;
          const jitterY = (crocHash(row, col, 2) - 0.5) * cell * 0.32;
          const cx = col * cell + rowOffsetX + cell / 2 + jitterX + dx;
          const cy = row * cell + cell / 2 + jitterY + dy;
          if (cx < -cell || cx > size + cell || cy < -cell || cy > size + cell) continue;

          const scale = 0.76 + crocHash(row, col, 3) * 0.36;
          const radius = (cell / 2) * scale;
          // Real crocodile emboss has a consistent grain direction — scales
          // are elongated along one axis with only slight per-scale jitter,
          // not independently randomly rotated blobs.
          const rotation = (crocHash(row, col, 4) - 0.5) * (Math.PI / 7);
          const sides = 6 + Math.floor(crocHash(row, col, 5) * 2);

          ctx.beginPath();
          for (let i = 0; i < sides; i++) {
            const angle = rotation + (i / sides) * Math.PI * 2;
            const rr = radius * (0.8 + crocHash(row, col, 10 + i) * 0.3);
            const x = cx + Math.cos(angle) * rr * 0.9;
            const y = cy + Math.sin(angle) * rr * 1.12;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.closePath();

          const shade = 190 + crocHash(row, col, 6) * 55;
          const grad = ctx.createRadialGradient(
            cx - radius * 0.32,
            cy - radius * 0.38,
            radius * 0.08,
            cx,
            cy,
            radius * 1.1
          );
          grad.addColorStop(0, `rgba(${shade},${shade},${shade},1)`);
          grad.addColorStop(0.5, `rgba(${shade * 0.78},${shade * 0.78},${shade * 0.78},1)`);
          grad.addColorStop(1, "rgba(48,48,48,1)");
          ctx.fillStyle = grad;
          ctx.fill();
          ctx.strokeStyle = "rgba(28,28,28,0.85)";
          ctx.lineWidth = 1.3;
          ctx.stroke();
        }
      }
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(3.2, 3.2);
  cachedCrocBump = texture;
  return texture;
}

let cachedSnakeBump: THREE.CanvasTexture | null = null;

/** A tight grid of small, elongated scales — much finer and lower-contrast
 * than the crocodile grain, approximating embossed python/snake leather.
 * Used as a bump map. */
function getSnakeBumpTexture(): THREE.CanvasTexture {
  if (cachedSnakeBump) return cachedSnakeBump;
  const size = 256;
  const { canvas, ctx } = makeCanvas(size);

  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, size, size);

  const rand = seededRandom(133);
  const cell = 11;
  for (let row = -1; row * cell < size + cell; row++) {
    const offsetX = (row % 2 !== 0 ? cell / 2 : 0) - cell / 2;
    for (let col = -1; col * cell < size + cell; col++) {
      const cx = col * cell + offsetX + cell / 2;
      const cy = row * cell + cell / 2;
      // Python/snake scales are wider than tall and overlap in a shingled
      // diagonal row — elongate horizontally and outline each scale so the
      // pattern stays readable at normal viewing distance without relying
      // on raw bump intensity.
      const w = cell * (1.15 + rand() * 0.08);
      const h = cell * (0.5 + rand() * 0.05);
      const shade = 195 + rand() * 35;
      const grad = ctx.createRadialGradient(cx, cy - h * 0.18, 0.5, cx, cy, Math.max(w, h) / 1.5);
      grad.addColorStop(0, `rgba(${shade},${shade},${shade},1)`);
      grad.addColorStop(1, "rgba(96,96,96,1)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(cx, cy, w / 2, h / 2, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgba(60,60,60,0.55)";
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(9, 9);
  cachedSnakeBump = texture;
  return texture;
}

/** Fine grain noise approximating brushed suede nap, used as a roughness map. */
function getSuedeNoiseTexture(): THREE.CanvasTexture {
  if (cachedSuedeNoise) return cachedSuedeNoise;
  const size = 128;
  const { canvas, ctx } = makeCanvas(size);

  const imageData = ctx.createImageData(size, size);
  const rand = seededRandom(7);
  for (let i = 0; i < imageData.data.length; i += 4) {
    const v = 170 + rand() * 85;
    imageData.data[i] = v;
    imageData.data[i + 1] = v;
    imageData.data[i + 2] = v;
    imageData.data[i + 3] = 255;
  }
  ctx.putImageData(imageData, 0, 0);

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(10, 10);
  cachedSuedeNoise = texture;
  return texture;
}

/**
 * Near-white, extremely low-contrast per-pixel grain used as an albedo
 * multiply map on every leather — breaks up the "perfectly uniform CG
 * color" look with imperceptible-up-close, visible-at-a-glance variation.
 */
function getAlbedoGrainTexture(): THREE.CanvasTexture {
  if (cachedAlbedoGrain) return cachedAlbedoGrain;
  const size = 128;
  const { canvas, ctx } = makeCanvas(size);

  const imageData = ctx.createImageData(size, size);
  const rand = seededRandom(19);
  for (let i = 0; i < imageData.data.length; i += 4) {
    const v = 240 + rand() * 15;
    imageData.data[i] = v;
    imageData.data[i + 1] = v;
    imageData.data[i + 2] = v;
    imageData.data[i + 3] = 255;
  }
  ctx.putImageData(imageData, 0, 0);

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(14, 14);
  texture.colorSpace = THREE.SRGBColorSpace;
  cachedAlbedoGrain = texture;
  return texture;
}

export function createLeatherMaterial(
  surface: MaterialOption["surface"],
  colorHex: string
): THREE.MeshPhysicalMaterial {
  const material = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(colorHex),
    map: getAlbedoGrainTexture(),
    roughness: surface.roughness,
    metalness: surface.metalness,
    clearcoat: surface.clearcoat,
    clearcoatRoughness: 0.4,
    sheen: surface.sheen,
    sheenRoughness: surface.sheenRoughness,
    sheenColor: new THREE.Color(colorHex).lerp(new THREE.Color("#ffffff"), 0.3),
    envMapIntensity: 1,
  });

  const pattern = surface.pattern ?? (surface.normalScale > 0.75 ? "croc" : surface.normalScale > 0.3 ? "pebble" : "smooth");

  if (pattern === "croc") {
    material.bumpMap = getCrocBumpTexture();
    material.bumpScale = surface.normalScale * 0.09;
  } else if (pattern === "snake") {
    material.bumpMap = getSnakeBumpTexture();
    material.bumpScale = Math.max(surface.normalScale, 0.55) * 0.05;
  } else if (pattern === "pebble") {
    material.bumpMap = getPebbleBumpTexture();
    material.bumpScale = surface.normalScale * 0.022;
  }

  if (surface.sheen > 0.5) {
    material.roughnessMap = getSuedeNoiseTexture();
  }

  return material;
}

/**
 * A fixed, always-smooth leather look for construction trim — handle
 * reinforcement tabs, strap backing — that stays plain regardless of which
 * body/flap material the customer selects, matching the reference product's
 * uniform trim.
 */
export function createTrimMaterial(colorHex: string): THREE.MeshPhysicalMaterial {
  return createLeatherMaterial(
    {
      roughness: 0.38,
      metalness: 0,
      normalScale: 0,
      clearcoat: 0.25,
      sheen: 0.08,
      sheenRoughness: 0.6,
      pattern: "smooth",
    },
    colorHex
  );
}

/** Polished-metal material, driven entirely by the finish's config values so
 * gold, silver, and gunmetal each read as a distinct real metal rather than
 * a tinted gray. A thin clearcoat layer gives the polished finishes (gold,
 * silver) a crisper highlight than the brushed gunmetal. */
export function createHardwareMaterial(hardware: HardwareOption): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(hardware.hex),
    metalness: hardware.metalness,
    roughness: hardware.roughness,
    clearcoat: hardware.clearcoat,
    clearcoatRoughness: hardware.clearcoatRoughness,
    envMapIntensity: 3.1,
  });
}

/** Woven fabric zipper tape — sits behind the metal teeth, matte and non-metallic. */
export function createZipperTapeMaterial(colorHex: string): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: new THREE.Color(colorHex),
    roughness: 0.85,
    metalness: 0,
  });
}
