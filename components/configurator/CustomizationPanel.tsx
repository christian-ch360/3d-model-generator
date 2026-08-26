"use client";

import { useState } from "react";
import type { ProductConfig, ProductConfiguration } from "@/types/configurator";
import { AccordionSection } from "./AccordionSection";
import { MaterialSelector } from "./MaterialSelector";
import { ColorSelector } from "./ColorSelector";
import { OptionSelector } from "./OptionSelector";
import { MonogramEditor } from "./MonogramEditor";

interface CustomizationPanelProps {
  products: ProductConfig[];
  product: ProductConfig;
  config: ProductConfiguration;
  onSelectProduct: (productId: string) => void;
  onSelectOption: (areaId: string, optionId: string) => void;
  onUpdateMonogram: (monogram: Partial<NonNullable<ProductConfiguration["monogram"]>>) => void;
}

export function CustomizationPanel({
  products,
  product,
  config,
  onSelectProduct,
  onSelectOption,
  onUpdateMonogram,
}: CustomizationPanelProps) {
  const [openSection, setOpenSection] = useState<string>(product.customization[0]?.id ?? "product");

  const toggle = (id: string) => setOpenSection((current) => (current === id ? "" : id));

  const sectionNumber = (offset: number) => String(offset + 1).padStart(2, "0");

  return (
    <div className="flex flex-col">
      <AccordionSection
        index={sectionNumber(0)}
        title="Bag"
        summary={product.name}
        isOpen={openSection === "product"}
        onToggle={() => toggle("product")}
      >
        <div className="flex flex-col gap-2.5">
          {products.map((p) => {
            const selected = p.id === product.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectProduct(p.id)}
                aria-pressed={selected}
                className={`flex items-center gap-4 border px-4 py-3.5 text-left transition-all duration-300 ${
                  selected
                    ? "border-[var(--foreground)] bg-[var(--foreground)]/[0.03]"
                    : "border-[var(--border)] hover:border-[var(--foreground)]/40"
                }`}
              >
                <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full border border-black/10 bg-[var(--background)] text-[13px] font-medium tracking-wide text-[var(--foreground)]">
                  {p.name.charAt(0)}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block text-[13px] font-medium tracking-wide text-[var(--foreground)]">
                    {p.name}
                  </span>
                  <span className="mt-0.5 block text-[11px] leading-snug text-[var(--secondary)]">
                    {p.category} &middot; ${p.basePrice.toLocaleString()}
                  </span>
                </span>
                {selected && (
                  <span className="text-[10px] uppercase tracking-[0.12em] text-[var(--secondary)]">Selected</span>
                )}
              </button>
            );
          })}
        </div>
      </AccordionSection>

      {product.customization.map((area, i) => {
        const selectedOptionId = config.selections[area.id] ?? area.defaultOptionId;
        const selectedOption = area.options.find((o) => o.id === selectedOptionId) ?? area.options[0];

        return (
          <AccordionSection
            key={area.id}
            index={sectionNumber(i + 1)}
            title={area.label}
            summary={selectedOption?.name}
            isOpen={openSection === area.id}
            onToggle={() => toggle(area.id)}
          >
            {area.type === "material" && (
              <MaterialSelector
                materials={area.options}
                selectedId={selectedOptionId}
                onSelect={(optionId) => onSelectOption(area.id, optionId)}
              />
            )}
            {area.type === "color" && (
              <ColorSelector
                colors={area.options}
                selectedId={selectedOptionId}
                onSelect={(optionId) => onSelectOption(area.id, optionId)}
              />
            )}
            {area.type === "hardware" && (
              <OptionSelector
                options={area.options}
                selectedId={selectedOptionId}
                onSelect={(optionId) => onSelectOption(area.id, optionId)}
                renderSwatch={(option) => (
                  <span
                    className="h-9 w-9 shrink-0 rounded-full border border-black/10 shadow-sm"
                    style={{ backgroundColor: option.hex }}
                  />
                )}
              />
            )}
            {area.type === "style" && (
              <OptionSelector
                options={area.options}
                selectedId={selectedOptionId}
                onSelect={(optionId) => onSelectOption(area.id, optionId)}
              />
            )}
          </AccordionSection>
        );
      })}

      {product.monogram && config.monogram && (
        <AccordionSection
          index={sectionNumber(product.customization.length + 1)}
          title="Personalize"
          summary={config.monogram.enabled ? config.monogram.text || "Monogram" : "None"}
          isOpen={openSection === "personalize"}
          onToggle={() => toggle("personalize")}
        >
          <MonogramEditor product={product} monogram={config.monogram} onChange={onUpdateMonogram} />
        </AccordionSection>
      )}
    </div>
  );
}
