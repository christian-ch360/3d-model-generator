// Core domain types for the product customization engine.
//
// The engine itself knows nothing about "totes" or "backpacks" — it only
// knows about products that expose a list of customizable areas, each with
// a set of options. A product's own geometry component is free to depend on
// its own area ids (it necessarily has to, to build the right parts), but
// nothing else in the engine — the panel, the summary, the design id, the
// share/export/print code — ever hardcodes a product's shape.

export interface ColorOption {
  id: string;
  name: string;
  /** Hex value used to drive the PBR material color. */
  hex: string;
}

export interface MaterialOption {
  id: string;
  name: string;
  description: string;
  /** PBR abstraction — replace with real texture maps later without
   * touching any consuming component. */
  surface: {
    roughness: number;
    metalness: number;
    normalScale: number;
    clearcoat: number;
    sheen: number;
    sheenRoughness: number;
    /** Explicit grain pattern. Optional — when absent, the material factory
     * infers a pattern from `normalScale` for backward compatibility. */
    pattern?: "smooth" | "pebble" | "croc" | "snake";
  };
}

export interface HardwareOption {
  id: string;
  name: string;
  hex: string;
  metalness: number;
  roughness: number;
  clearcoat: number;
  clearcoatRoughness: number;
}

/** A named construction/style choice with no color or PBR data of its own —
 * e.g. a strap silhouette, a pocket style, a flap shape. */
export interface StyleOption {
  id: string;
  name: string;
  description: string;
}

export interface MonogramFontOption {
  id: string;
  name: string;
  /** Path to a .ttf/.otf font file (public/) consumable by troika-three-text. */
  fontFile: string;
  /** CSS font-family used for matching HTML previews of the same font. */
  cssFontFamily: string;
}

export interface MonogramColorOption {
  id: string;
  name: string;
  hex: string;
}

export type CustomizationAreaType = "color" | "material" | "hardware" | "style";

interface CustomizationAreaBase {
  /** Stable key a product's geometry component reads to know what was
   * picked — e.g. "body", "strapColor", "frontPocket". */
  id: string;
  label: string;
  defaultOptionId: string;
}

export type CustomizationArea =
  | (CustomizationAreaBase & { type: "color"; options: ColorOption[] })
  | (CustomizationAreaBase & { type: "material"; options: MaterialOption[] })
  | (CustomizationAreaBase & { type: "hardware"; options: HardwareOption[] })
  | (CustomizationAreaBase & { type: "style"; options: StyleOption[] });

export interface MonogramProductConfig {
  fonts: MonogramFontOption[];
  colors: MonogramColorOption[];
  defaultFontId: string;
  defaultColorId: string;
}

/** The live, user-editable state for one product: an option id chosen per
 * customization area, plus monogram state when the product supports it. */
export interface ProductConfiguration {
  productId: string;
  /** areaId -> selected optionId */
  selections: Record<string, string>;
  monogram?: {
    enabled: boolean;
    text: string;
    font: string;
    color: string;
  };
}

export interface ViewerCameraConfig {
  position: [number, number, number];
  fov: number;
  minDistance: number;
  maxDistance: number;
  target: [number, number, number];
}

export interface ProductDimensions {
  width: string;
  height: string;
  depth: string;
}

export interface ProductConfig {
  id: string;
  name: string;
  tagline: string;
  category: string;
  sku: string;
  /** Display-only — there is no cart or checkout behind this number. */
  basePrice: number;
  dimensions: ProductDimensions;
  /** Which 3D implementation to mount. Lets a real GLTF model replace the
   * procedural placeholder later via a single field change. */
  modelType: "procedural" | "gltf";
  modelPath?: string;
  viewerCamera: ViewerCameraConfig;
  /** Rendered, in order, by the customization panel — this is what makes
   * the panel product-agnostic. */
  customization: CustomizationArea[];
  /** Absent means this product doesn't offer a monogram. */
  monogram?: MonogramProductConfig;
  defaultConfiguration: ProductConfiguration;
}
