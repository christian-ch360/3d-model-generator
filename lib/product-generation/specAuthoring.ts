// LEGACY AI PIPELINE — DISABLED
//
// Production reconstruction no longer uses an LLM: this file is kept only
// as historical/legacy reference (and in case any of its patterns are worth
// reusing) and is NOT imported by app/api/products/generate/route.ts or any
// other live code path. Do not re-wire this back in without an explicit
// decision to reverse that -- see the architecture-pivot discussion for why
// AI/LLM involvement was removed from the production spec-authoring step.
//
// The one place an LLM is called in this pipeline. It is responsible ONLY
// for the judgment-heavy reconstruction step -- analyzing the reference
// image and authoring the ObjectSculptSpec's judgment-dependent fields
// (component hierarchy, materials, feature review targets, detail
// inventory). It never touches code generation: generate_threejs_factory.py
// (unmodified, vendored, deterministic) still does 100% of the actual
// TypeScript emission from whatever spec comes out of this step.
//
// The LLM is asked for a LEAN fragment -- only the fields that genuinely
// depend on looking at the image (id/role/level/position/material/color/
// attachment) -- not the full verbose ObjectSculptSpec component/material
// shape (actionProfile, collider, destruction, geometryDescriptor, etc are
// almost always the same boilerplate for a blockout-stage part). Deterministic
// code (mergeSpecFragment.ts) expands each lean entry into the full schema
// the validator expects, mirroring the boilerplate-filling helper used when
// this spec shape was first hand-authored. This keeps the response small,
// fast, and cheap, and leaves less room for the model to corrupt boilerplate
// it was never asked to reason about.
//
// Grounded in the vendored skill's own documented methodology
// (grimoire/intake/image_analysis.md's eight-layer analysis order,
// grimoire/build/geometry_patterns.md's attachment/seam/naming rules) --
// summarized below, not invented.

const ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages";
const MODEL = "claude-sonnet-5";

const SYSTEM_PROMPT = `You are performing the "spec authoring" step of a physical-object-to-3D reconstruction pipeline (img2threejs). You will be shown one reference photo of a product. Your only job is to describe what you actually observe as a structured JSON fragment -- you do not write any TypeScript or geometry code, and you do not need to fill in engine boilerplate (animation rigging, colliders, destruction data); a separate deterministic step fills all of that in from what you report.

Follow this observation discipline (from the pipeline's own image-analysis protocol) before you write anything:
1. Identify the object category and note your confidence.
2. Describe the overall silhouette as primitive shapes -- no emotive words.
3. Decompose the object into macro (silhouette-defining masses), meso (functional sub-assemblies), and micro (surface-relief) levels. Never treat it as one monolithic blob.
4. For every part beyond the main body, state how it physically connects to its parent and at what approximate position.
5. Describe materials per distinct visible surface: color, roughness impression, metalness (0 for non-metal), any visible grain/texture pattern.
6. Note identity-defining details actually visible: stitching, zippers, seams, hardware, logos, wear -- do not invent ones you cannot see.
7. If a detail is occluded, ambiguous, or you are guessing, say so explicitly rather than presenting it as observed fact. Do not fabricate anything not reasonably inferable from the image.

Only include a component for something you can actually see or very confidently infer. If the image doesn't show straps, don't invent straps. If you cannot tell whether there's a front pocket, say so and omit it rather than guessing.

Return ONLY a single JSON object (no markdown fences, no prose before or after) with exactly these keys:

{
  "objectClass": {
    "primaryType": string, "primaryDomain": "object",
    "formLanguage": string[], "structureKind": string[], "motionPotential": string[], "materialFamilies": string[],
    "notes": string
  },
  "components": [
    {
      "id": string,                  // unique, lowercase-camel; the main body MUST use id "root"
      "name": string,
      "level": "macro" | "meso" | "micro",
      "role": string,                // e.g. "body", "flap", "handle", "strap", "pocket", "hardware"
      "confidence": number,          // 0-1, your actual confidence this part exists as described
      "topologyRationale": string,   // cite visible evidence
      "parent": string | null,       // "root" for everything except root itself; root's parent is null
      "position": [number, number, number],  // relative position vs. root, root itself is [0,0,0]
      "dimensions": { "width": number, "height": number, "depth": number, "confidence": number },
      "attachment": null | {
        "parentSocket": string, "contactType": string,
        "localStart": [number,number,number], "localEnd": [number,number,number],
        "embedDepth": number
      },                              // required (non-null) for every non-root part
      "material": string,             // id of an entry in materials[]
      "localFeatures": string[],      // short ids for visible micro details owned by this part (>= 2 total across all components combined)
      "colorMaterialRecipe": {
        "dominantAlbedo": "rgba(r, g, b, 1.0)",  // sampled from what you actually see
        "secondaryAlbedo": "rgba(r, g, b, 1.0)",
        "materialClass": "metal"|"plastic"|"wood"|"fabric"|"skin"|"glass"|"ceramic"|"rubber"|"stone"|"unknown",
        "materialClassConfidence": number
      }
    }
  ],
  "materials": [
    {
      "id": string,                  // reuse "base" for the primary material
      "name": string,
      "baseColorHex": string,        // "#rrggbb", sampled from the image
      "secondaryColorsHex": string[],// 1-2 accent/secondary colors, hex
      "materialClass": "metal"|"plastic"|"wood"|"fabric"|"skin"|"glass"|"ceramic"|"rubber"|"stone"|"unknown",
      "roughnessBase": number,       // 0-1
      "metalnessBase": number,       // 0-1, 0 for non-metal
      "edgeWear": number             // 0-1, >0 for at least one material
    }
  ],
  "detailInventoryDetails": [ { "id": string, "kind": string, "mapsTo": { "ref": string } } ],
  "featureReviewTargets": [ { "id": string, "name": string, "tier": "critical"|"important"|"detail", "passIds": string[], "componentRefs": string[], "minimumScore": number, "mustPass": boolean } ],
  "lightingFromPhoto": string[],   // >=3 entries; collectively must mention exposure/tone-mapping AND contact-shadow/ambient-occlusion
  "reviewViewpoints": string[]     // >=3, e.g. ["front", "three-quarter", "back"]
}

Rules that will fail validation if ignored:
- Include at least 2 macro-level components and at least 3 meso-level components if the object's real structure supports it -- but never invent a part to hit a count; if the object genuinely only shows fewer distinguishable parts, say so in objectClass.notes and include fewer.
- root's position must be [0,0,0] and parent must be null.
- Non-root parts need a real, non-null attachment object with plausible localStart/localEnd near that part's own position.
- Every detailInventoryDetails[].mapsTo.ref must be an id that actually exists: a component id, a component id + "/" + one of its localFeatures strings, or a materials id. Prefer kinds: seam, stitch, groove, bevel, gloss, linework, contour, ridge. Avoid "fastener" unless you also add a micro-level component for it.
- materials[] needs at least 2 entries if more than one distinct surface material is visible (e.g. body material + metal hardware).

You will sometimes be shown a previous attempt's fragment plus the deterministic validator's actual output for it. When that happens, fix exactly the reported problems -- do not restart from scratch, and do not introduce new fabricated content.`;

interface AuthorAttemptInput {
  imageBase64: string;
  imageMediaType: string;
  targetName: string;
  qualityContract: unknown;
  previousAttempt?: { fragment: unknown; validatorOutput: string };
}

export interface LeanComponent {
  id: string;
  name: string;
  level: "macro" | "meso" | "micro";
  role: string;
  confidence: number;
  topologyRationale: string;
  parent: string | null;
  position: [number, number, number];
  dimensions: { width: number; height: number; depth: number; confidence: number };
  attachment: null | {
    parentSocket: string;
    contactType: string;
    localStart: [number, number, number];
    localEnd: [number, number, number];
    embedDepth: number;
  };
  material: string;
  localFeatures: string[];
  colorMaterialRecipe: {
    dominantAlbedo: string;
    secondaryAlbedo: string;
    materialClass: string;
    materialClassConfidence: number;
  };
}

export interface LeanMaterial {
  id: string;
  name: string;
  baseColorHex: string;
  secondaryColorsHex: string[];
  materialClass: string;
  roughnessBase: number;
  metalnessBase: number;
  edgeWear: number;
}

export interface AuthoredFragment {
  objectClass: Record<string, unknown>;
  components: LeanComponent[];
  materials: LeanMaterial[];
  detailInventoryDetails: Record<string, unknown>[];
  featureReviewTargets: Record<string, unknown>[];
  lightingFromPhoto: string[];
  reviewViewpoints: string[];
}

function stripCodeFences(text: string): string {
  const trimmed = text.trim();
  const fenced = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/);
  return fenced ? fenced[1] : trimmed;
}

export async function requestSpecFragment(input: AuthorAttemptInput): Promise<AuthoredFragment> {
  const apiKey = process.env.ANTHROPIC_API_KEY;
  if (!apiKey) {
    throw new Error("ANTHROPIC_API_KEY is not configured on the server.");
  }

  const userTextParts = [
    `Target object name: "${input.targetName}".`,
    `This image's quality contract minimums: ${JSON.stringify(input.qualityContract)}`,
  ];
  if (input.previousAttempt) {
    userTextParts.push(
      `Your previous attempt:\n${JSON.stringify(input.previousAttempt.fragment)}`,
      `The deterministic validator reported:\n${input.previousAttempt.validatorOutput}`,
      `Fix exactly those problems and return the corrected full JSON object.`
    );
  }

  const res = await fetch(ANTHROPIC_API_URL, {
    method: "POST",
    signal: AbortSignal.timeout(120_000),
    headers: {
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model: MODEL,
      max_tokens: 8192,
      thinking: { type: "disabled" },
      system: SYSTEM_PROMPT,
      messages: [
        {
          role: "user",
          content: [
            { type: "image", source: { type: "base64", media_type: input.imageMediaType, data: input.imageBase64 } },
            { type: "text", text: userTextParts.join("\n\n") },
          ],
        },
      ],
    }),
  });

  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Anthropic API request failed (${res.status}): ${body.slice(0, 500)}`);
  }

  const json = await res.json();
  // Some responses can include a leading `thinking` block even when
  // disabled is requested -- select the text block by type, never assume
  // index 0 is the answer.
  const blocks: Array<{ type?: string; text?: string }> = Array.isArray(json?.content) ? json.content : [];
  const textBlock = blocks.find((b) => b.type === "text");
  const text = textBlock?.text;
  if (typeof text !== "string") {
    throw new Error(
      `Anthropic API response did not contain a text content block (stop_reason: ${json?.stop_reason}, block types: ${blocks.map((b) => b.type).join(",")}).`
    );
  }
  if (json?.stop_reason === "max_tokens") {
    throw new Error("The model's response was truncated by the token limit before it finished (stop_reason: max_tokens).");
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(stripCodeFences(text));
  } catch (err) {
    throw new Error(`Model response was not valid JSON: ${err instanceof Error ? err.message : String(err)}`);
  }

  return parsed as AuthoredFragment;
}
