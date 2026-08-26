import type {
  ColorOption,
  CustomizationArea,
  HardwareOption,
  MaterialOption,
  MonogramColorOption,
  MonogramFontOption,
  ProductConfig,
  ProductConfiguration,
  StyleOption,
} from "@/types/configurator";

export function createDefaultConfiguration(product: ProductConfig): ProductConfiguration {
  const selections: Record<string, string> = {};
  for (const area of product.customization) {
    selections[area.id] = area.defaultOptionId;
  }

  return {
    productId: product.id,
    selections,
    monogram: product.monogram
      ? {
          enabled: false,
          text: "",
          font: product.monogram.defaultFontId,
          color: product.monogram.defaultColorId,
        }
      : undefined,
  };
}

function getArea(product: ProductConfig, areaId: string): CustomizationArea {
  const area = product.customization.find((a) => a.id === areaId);
  if (!area) {
    throw new Error(`"${product.id}" has no customization area named "${areaId}"`);
  }
  return area;
}

export function getSelectedOptionId(config: ProductConfiguration, areaId: string): string {
  return config.selections[areaId];
}

export function updateSelection(
  config: ProductConfiguration,
  areaId: string,
  optionId: string
): ProductConfiguration {
  return { ...config, selections: { ...config.selections, [areaId]: optionId } };
}

export function resolveColor(product: ProductConfig, config: ProductConfiguration, areaId: string): ColorOption {
  const area = getArea(product, areaId);
  if (area.type !== "color") throw new Error(`"${areaId}" is not a color area`);
  const optionId = config.selections[areaId] ?? area.defaultOptionId;
  return area.options.find((o) => o.id === optionId) ?? area.options[0];
}

export function resolveMaterial(
  product: ProductConfig,
  config: ProductConfiguration,
  areaId: string
): MaterialOption {
  const area = getArea(product, areaId);
  if (area.type !== "material") throw new Error(`"${areaId}" is not a material area`);
  const optionId = config.selections[areaId] ?? area.defaultOptionId;
  return area.options.find((o) => o.id === optionId) ?? area.options[0];
}

export function resolveHardware(
  product: ProductConfig,
  config: ProductConfiguration,
  areaId: string
): HardwareOption {
  const area = getArea(product, areaId);
  if (area.type !== "hardware") throw new Error(`"${areaId}" is not a hardware area`);
  const optionId = config.selections[areaId] ?? area.defaultOptionId;
  return area.options.find((o) => o.id === optionId) ?? area.options[0];
}

export function resolveStyle(product: ProductConfig, config: ProductConfiguration, areaId: string): StyleOption {
  const area = getArea(product, areaId);
  if (area.type !== "style") throw new Error(`"${areaId}" is not a style area`);
  const optionId = config.selections[areaId] ?? area.defaultOptionId;
  return area.options.find((o) => o.id === optionId) ?? area.options[0];
}

export function resolveMonogramFont(product: ProductConfig, fontId: string): MonogramFontOption {
  const fonts = product.monogram?.fonts ?? [];
  return fonts.find((f) => f.id === fontId) ?? fonts[0];
}

export function resolveMonogramColor(product: ProductConfig, colorId: string): MonogramColorOption {
  const colors = product.monogram?.colors ?? [];
  return colors.find((c) => c.id === colorId) ?? colors[0];
}

export interface DesignSummaryLine {
  label: string;
  value: string;
}

/** Builds the human-readable lines shown in the design summary + print
 * sheet, entirely from the product's own area list — no hardcoded fields. */
export function getDesignSummaryLines(product: ProductConfig, config: ProductConfiguration): DesignSummaryLine[] {
  const lines: DesignSummaryLine[] = product.customization.map((area) => {
    const optionId = config.selections[area.id] ?? area.defaultOptionId;
    const option = area.options.find((o) => o.id === optionId) ?? area.options[0];
    return { label: area.label, value: option.name };
  });

  if (config.monogram?.enabled && config.monogram.text.trim().length > 0) {
    lines.push({ label: "Monogram", value: config.monogram.text.toUpperCase() });
  }

  return lines;
}

export function sanitizeMonogramText(raw: string): string {
  return raw
    .toUpperCase()
    .replace(/[^A-Z]/g, "")
    .slice(0, 3);
}
