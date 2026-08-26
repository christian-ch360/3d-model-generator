# TOTE&CARRY — 3D Product Customizer

A premium, real-time 3D bag configurator built as a reusable **customization
engine** that any TOTE&CARRY product can plug into. The engine currently
ships one product — the Signature Tote — as its reference implementation;
adding another bag means authoring its config and geometry, not touching the
engine.

## Running locally

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

## Stack

Next.js (App Router) · TypeScript · React Three Fiber · Three.js · Drei · Tailwind CSS

## Architecture

**The engine is product-agnostic.** A product declares a list of
`CustomizationArea`s (material, color, hardware, style — each with its own
options); the panel, viewer, design summary, and print sheet all render from
that list instead of hardcoding a product's shape.

- `types/configurator.ts` — the shared domain types: `ProductConfig`,
  `CustomizationArea` (the discriminated union that drives the panel),
  `ProductConfiguration` (the live area-id → option-id selection state).
- `config/products/` — the product catalog. Each file (`signatureTote.ts`, ...)
  is one product's full definition — materials, colors, hardware, camera
  framing, dimensions, price; `index.ts` is the registry a new product joins.
- `lib/` — pure logic: resolving a configuration into render data
  (`configuration.ts`), deterministic design IDs (`designId.ts`), shareable
  JSON (`exportDesign.ts`), the procedural PBR material factory
  (`materials.ts`), and geometry helpers shared by every product
  (`geometryUtils.ts` — pillow-bulge panels, edge tinting, and a
  twist-stable ribbon sweep for straps/handles).
- `components/products/` — per-product 3D geometry.
  - `ProductModel.tsx` is the single seam the rest of the app depends on: it
    resolves a product id to either its procedural implementation or a real
    GLTF asset (`GLTFProductModel.tsx`) via `product.modelType`. Neither the
    viewer nor the panel know or care which is mounted.
  - `signature-tote/` holds that product's specific parts (`Body`, `Handles`,
    `Strap`, `Hardware`, `Zipper`) and its assembly (`SignatureToteModel.tsx`)
    — the only file that knows this product's own area ids.
  - `shared/` holds what's truly generic across any bag: `Stitching`
    (instanced stitch marks along any curve), `Monogram`, and the shared
    ground-plane constant every product rests on.
- `components/configurator/` — the UI shell: the viewer, the guided
  customization accordion (rendered from `product.customization`), the
  product switcher, the design summary (with a display-only price and
  "Add to Cart" — there is no real cart behind it), and the print sheet.

### Adding a new product

1. Author a `ProductConfig` in `config/products/<id>.ts` — its
   `customization` areas, camera framing, dimensions, price.
2. Register it in `config/products/index.ts`.
3. Build its geometry in `components/products/<id>/`, reusing
   `lib/geometryUtils.ts`, `lib/materials.ts`, and
   `components/products/shared/*` — and register the assembly component in
   `components/products/ProductModel.tsx`.

Nothing else changes.

## What this is not

There's no checkout, payments, real cart, accounts, CMS, or backend. Price
and "Add to Cart" are display-only, in the same simulated spirit as
Share/Download. The goal is a single, excellent product-configuration
experience — everything else is out of scope.
