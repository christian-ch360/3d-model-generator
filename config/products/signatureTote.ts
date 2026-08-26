import type { ProductConfig } from "@/types/configurator";
import { createDefaultConfiguration } from "@/lib/configuration";

// The Signature Tote — the customization engine's original reference
// product. Everything the UI renders is derived from this object; no
// customization logic is hard-coded into components.
const signatureToteBase: Omit<ProductConfig, "defaultConfiguration"> = {
  id: "signature-tote",
  name: "Signature Tote",
  tagline: "A structured silhouette, made yours.",
  category: "Tote",
  sku: "TC-TOTE-001",
  basePrice: 495,
  dimensions: { width: '18"', height: '11"', depth: '5.5"' },
  modelType: "procedural",

  viewerCamera: {
    position: [2.5, 1.5, 3.6],
    fov: 30,
    minDistance: 2.4,
    maxDistance: 5.6,
    target: [0, -0.02, 0],
  },

  customization: [
    {
      id: "material",
      label: "Material",
      type: "material",
      defaultOptionId: "pebbled-leather",
      options: [
        {
          id: "smooth-leather",
          name: "Smooth Leather",
          description: "Full-grain calfskin with a soft, polished finish.",
          surface: { roughness: 0.32, metalness: 0.0, normalScale: 0.05, clearcoat: 0.35, sheen: 0.1, sheenRoughness: 0.6 },
        },
        {
          id: "pebbled-leather",
          name: "Pebbled Leather",
          description: "Textured grain leather with structured durability.",
          surface: { roughness: 0.55, metalness: 0.0, normalScale: 0.55, clearcoat: 0.1, sheen: 0.05, sheenRoughness: 0.8 },
        },
        {
          id: "suede",
          name: "Suede",
          description: "Brushed nubuck with a soft, matte hand-feel.",
          surface: { roughness: 0.95, metalness: 0.0, normalScale: 0.2, clearcoat: 0.0, sheen: 1, sheenRoughness: 0.85 },
        },
      ],
    },
    {
      id: "color",
      label: "Color",
      type: "color",
      defaultOptionId: "black",
      options: [
        { id: "black", name: "Black", hex: "#161310" },
        { id: "cream", name: "Cream", hex: "#EAE2D0" },
        { id: "cognac", name: "Cognac", hex: "#A8632F" },
        { id: "burgundy", name: "Burgundy", hex: "#5B1B2B" },
      ],
    },
    {
      id: "hardware",
      label: "Hardware",
      type: "hardware",
      defaultOptionId: "gold",
      options: [
        { id: "gold", name: "Gold", hex: "#C9A24B", metalness: 0.95, roughness: 0.28, clearcoat: 0.35, clearcoatRoughness: 0.15 },
        { id: "silver", name: "Silver", hex: "#C9CDD1", metalness: 0.95, roughness: 0.16, clearcoat: 0.5, clearcoatRoughness: 0.08 },
        { id: "gunmetal", name: "Gunmetal", hex: "#3B3D40", metalness: 0.85, roughness: 0.42, clearcoat: 0.08, clearcoatRoughness: 0.4 },
      ],
    },
    {
      id: "strapStyle",
      label: "Strap Style",
      type: "style",
      defaultOptionId: "classic",
      options: [
        { id: "classic", name: "Classic", description: "Slim, timeless silhouette." },
        { id: "wide", name: "Wide", description: "Bold, structured presence." },
      ],
    },
    {
      id: "strapColor",
      label: "Strap Color",
      type: "color",
      defaultOptionId: "black",
      options: [
        { id: "black", name: "Black", hex: "#16130F" },
        { id: "brown", name: "Brown", hex: "#6B4630" },
        { id: "cream", name: "Cream", hex: "#EAE2D0" },
      ],
    },
  ],

  monogram: {
    fonts: [
      { id: "classic", name: "Signature Serif", fontFile: "/fonts/playfair-display.ttf", cssFontFamily: "var(--font-monogram-classic)" },
      { id: "modern", name: "Modern Sans", fontFile: "/fonts/jost.ttf", cssFontFamily: "var(--font-monogram-modern)" },
      { id: "script", name: "Hand Script", fontFile: "/fonts/pinyon-script.ttf", cssFontFamily: "var(--font-monogram-script)" },
    ],
    colors: [
      { id: "gold", name: "Gold", hex: "#C9A24B" },
      { id: "silver", name: "Silver", hex: "#C9CDD1" },
    ],
    defaultFontId: "classic",
    defaultColorId: "gold",
  },
};

export const signatureTote: ProductConfig = {
  ...signatureToteBase,
  defaultConfiguration: createDefaultConfiguration(signatureToteBase as ProductConfig),
};
