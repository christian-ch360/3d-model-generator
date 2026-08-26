import type { ProductConfig } from "@/types/configurator";
import { createDefaultConfiguration } from "@/lib/configuration";

// The Statement Backpack — built from the TOTE&CARRY reference photography:
// a tall, mostly-straight-sided panel body (rounded corners, not a rounded
// cylinder), split by a stitched seam into an upper flap and a lower body
// panel that carry genuinely independent materials, a single top handle,
// a vertical front-pocket zipper, and two adjustable shoulder straps.

const bodyMaterialOptions = [
  {
    id: "smooth-leather",
    name: "Smooth Leather",
    description: "Full-grain calfskin with a soft, polished finish.",
    surface: { roughness: 0.32, metalness: 0.0, normalScale: 0.05, clearcoat: 0.35, sheen: 0.1, sheenRoughness: 0.6, pattern: "smooth" as const },
  },
  {
    id: "pebbled-leather",
    name: "Pebbled Leather",
    description: "Textured grain leather with structured durability.",
    surface: { roughness: 0.55, metalness: 0.0, normalScale: 0.55, clearcoat: 0.1, sheen: 0.05, sheenRoughness: 0.8, pattern: "pebble" as const },
  },
  {
    id: "crocodile",
    name: "Crocodile",
    description: "Bold, hand-finished crocodile embossing.",
    surface: { roughness: 0.42, metalness: 0.0, normalScale: 0.95, clearcoat: 0.28, sheen: 0.08, sheenRoughness: 0.65, pattern: "croc" as const },
  },
  {
    id: "suede",
    name: "Suede",
    description: "Brushed nubuck with a soft, matte hand-feel.",
    surface: { roughness: 0.95, metalness: 0.0, normalScale: 0.2, clearcoat: 0.0, sheen: 1, sheenRoughness: 0.85, pattern: "smooth" as const },
  },
];

const flapMaterialOptions = [
  {
    id: "fine-reptile",
    name: "Fine Reptile",
    description: "Tight, hand-finished python-style embossing.",
    surface: { roughness: 0.4, metalness: 0.0, normalScale: 0.65, clearcoat: 0.24, sheen: 0.08, sheenRoughness: 0.62, pattern: "snake" as const },
  },
  {
    id: "smooth-leather",
    name: "Smooth Leather",
    description: "Full-grain calfskin with a soft, polished finish.",
    surface: { roughness: 0.32, metalness: 0.0, normalScale: 0.05, clearcoat: 0.35, sheen: 0.1, sheenRoughness: 0.6, pattern: "smooth" as const },
  },
  {
    id: "suede",
    name: "Suede",
    description: "Brushed nubuck with a soft, matte hand-feel.",
    surface: { roughness: 0.95, metalness: 0.0, normalScale: 0.2, clearcoat: 0.0, sheen: 1, sheenRoughness: 0.85, pattern: "smooth" as const },
  },
];

const colorOptions = [
  { id: "black", name: "Black", hex: "#151412" },
  { id: "white", name: "White", hex: "#EAE5DC" },
  { id: "pink", name: "Pink", hex: "#D08A98" },
  { id: "green", name: "Green", hex: "#3B5940" },
  { id: "blue", name: "Blue", hex: "#2B3D5C" },
  { id: "red", name: "Red", hex: "#7C232E" },
];

const statementBackpackBase: Omit<ProductConfig, "defaultConfiguration"> = {
  id: "statement-backpack",
  name: "Statement Backpack",
  tagline: "Structured, exotic-embossed, built for every day.",
  category: "Backpack",
  sku: "TC-BPK-001",
  basePrice: 365,
  dimensions: { width: '13"', height: '19"', depth: '2"' },
  modelType: "procedural",

  viewerCamera: {
    position: [2.45, 1.7, 3.65],
    fov: 30,
    minDistance: 2.8,
    maxDistance: 6.2,
    target: [0, 0.02, 0],
  },

  customization: [
    {
      id: "bodyMaterial",
      label: "Body Material",
      type: "material",
      defaultOptionId: "crocodile",
      options: bodyMaterialOptions,
    },
    {
      id: "flapMaterial",
      label: "Flap Material",
      type: "material",
      defaultOptionId: "fine-reptile",
      options: flapMaterialOptions,
    },
    {
      id: "color",
      label: "Color",
      type: "color",
      defaultOptionId: "black",
      options: colorOptions,
    },
    {
      id: "strapColor",
      label: "Strap Color",
      type: "color",
      defaultOptionId: "black",
      options: colorOptions,
    },
    {
      id: "hardware",
      label: "Hardware",
      type: "hardware",
      defaultOptionId: "gold",
      options: [
        { id: "gold", name: "Gold", hex: "#C7AE76", metalness: 0.95, roughness: 0.24, clearcoat: 0.35, clearcoatRoughness: 0.15 },
        { id: "silver", name: "Silver", hex: "#C9CDD1", metalness: 0.95, roughness: 0.16, clearcoat: 0.5, clearcoatRoughness: 0.08 },
        { id: "gunmetal", name: "Gunmetal", hex: "#3B3D40", metalness: 0.85, roughness: 0.42, clearcoat: 0.08, clearcoatRoughness: 0.4 },
      ],
    },
  ],
};

export const statementBackpack: ProductConfig = {
  ...statementBackpackBase,
  defaultConfiguration: createDefaultConfiguration(statementBackpackBase as ProductConfig),
};
