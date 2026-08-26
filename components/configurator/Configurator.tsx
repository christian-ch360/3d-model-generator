"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { DEFAULT_PRODUCT_ID, PRODUCT_LIST, PRODUCTS, getProductConfig } from "@/config/products";
import { createDefaultConfiguration, getDesignSummaryLines } from "@/lib/configuration";
import { generateDesignId } from "@/lib/designId";
import { buildShareableDesign } from "@/lib/exportDesign";
import type { ProductConfiguration } from "@/types/configurator";
import { SiteHeader } from "@/components/site/SiteHeader";
import { ProductViewer } from "./ProductViewer";
import { CustomizationPanel } from "./CustomizationPanel";
import { DesignSummary } from "./DesignSummary";
import { PrintSummarySheet } from "./PrintSummarySheet";

export function Configurator() {
  const [productId, setProductId] = useState(DEFAULT_PRODUCT_ID);
  const product = useMemo(() => getProductConfig(productId), [productId]);
  const [config, setConfig] = useState<ProductConfiguration>(() => createDefaultConfiguration(product));
  const [snapshot, setSnapshot] = useState<string | null>(null);
  const snapshotFnRef = useRef<(() => string | null) | null>(null);

  const registerSnapshot = useCallback((fn: () => string | null) => {
    snapshotFnRef.current = fn;
  }, []);

  const handleSelectProduct = useCallback((nextProductId: string) => {
    setProductId(nextProductId);
    setConfig(createDefaultConfiguration(getProductConfig(nextProductId)));
  }, []);

  // Lets "Customize this design" on /generate land here with the generated
  // product preselected (?product=<id>) without changing this component's
  // default, SSR-safe initial state -- read only after mount so there's no
  // hydration mismatch.
  useEffect(() => {
    const requested = new URLSearchParams(window.location.search).get("product");
    if (requested && requested !== DEFAULT_PRODUCT_ID && PRODUCTS[requested]) {
      Promise.resolve().then(() => handleSelectProduct(requested));
    }
  }, [handleSelectProduct]);

  const updateOption = useCallback((areaId: string, optionId: string) => {
    setConfig((c) => ({ ...c, selections: { ...c.selections, [areaId]: optionId } }));
  }, []);

  const updateMonogram = useCallback((partial: Partial<NonNullable<ProductConfiguration["monogram"]>>) => {
    setConfig((c) => (c.monogram ? { ...c, monogram: { ...c.monogram, ...partial } } : c));
  }, []);

  const reset = useCallback(() => {
    setConfig(createDefaultConfiguration(product));
  }, [product]);

  const designId = useMemo(() => generateDesignId(config), [config]);
  const lines = useMemo(() => getDesignSummaryLines(product, config), [product, config]);
  const shareable = useMemo(() => buildShareableDesign(product, config), [product, config]);
  const shareJson = useMemo(() => JSON.stringify(shareable, null, 2), [shareable]);

  const printDate = useMemo(
    () => new Date().toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric" }),
    []
  );

  const handleDownload = useCallback(() => {
    const snap = snapshotFnRef.current?.() ?? null;
    setSnapshot(snap);
    requestAnimationFrame(() => {
      requestAnimationFrame(() => window.print());
    });
  }, []);

  return (
    <>
      <div className="flex min-h-dvh flex-col bg-[var(--background)] text-[var(--foreground)] print:hidden lg:h-dvh lg:overflow-hidden">
        <SiteHeader
          right={
            <span className="text-[13px] font-medium tracking-wide text-[var(--foreground)]">
              {product.name}
            </span>
          }
        />

        <div className="flex flex-1 flex-col lg:min-h-0 lg:flex-row">
          <div className="sticky top-14 z-10 h-[54vh] shrink-0 lg:static lg:h-full lg:min-h-0 lg:flex-1">
            <ProductViewer product={product} config={config} registerSnapshot={registerSnapshot} />

            <div className="pointer-events-none absolute inset-x-0 bottom-0 hidden p-6 lg:flex lg:justify-start">
              <div className="pointer-events-auto w-[380px]">
                <DesignSummary
                  productName={product.name}
                  basePrice={product.basePrice}
                  designId={designId}
                  lines={lines}
                  shareUrl={shareable.simulatedShareUrl}
                  shareJson={shareJson}
                  onReset={reset}
                  onDownload={handleDownload}
                />
              </div>
            </div>
          </div>

          <div className="border-b border-[var(--border)] px-5 py-3.5 lg:hidden">
            <DesignSummary
              productName={product.name}
              basePrice={product.basePrice}
              designId={designId}
              lines={lines}
              shareUrl={shareable.simulatedShareUrl}
              shareJson={shareJson}
              onReset={reset}
              onDownload={handleDownload}
              compact
            />
          </div>

          <div className="border-[var(--border)] lg:h-full lg:w-[420px] lg:shrink-0 lg:overflow-y-auto lg:border-l">
            <div className="px-5 py-2 lg:px-8 lg:py-6">
              <CustomizationPanel
                products={PRODUCT_LIST}
                product={product}
                config={config}
                onSelectProduct={handleSelectProduct}
                onSelectOption={updateOption}
                onUpdateMonogram={updateMonogram}
              />
            </div>
          </div>
        </div>
      </div>

      <PrintSummarySheet
        productName={product.name}
        tagline={product.tagline}
        designId={designId}
        lines={lines}
        snapshot={snapshot}
        date={printDate}
      />
    </>
  );
}
