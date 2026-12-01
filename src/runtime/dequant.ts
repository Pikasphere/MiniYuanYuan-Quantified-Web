// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
// Modified by MiniLM-JS Team, 2026-12-01 — browser/TypeScript rewrite of the GSQ-RCO packed inference path (see NOTICE).
/**
 * MiniYuanYuan web package loader + INT2/INT3/INT4/ternary dequantizer.
 *
 * This module is the TypeScript counterpart of
 * `miniyuanyuan_gsq_rco.packing.bitpack` and consumes the `manifest.json` /
 * `weights.bin` contract documented in `docs/web_format.md`:
 *
 * - packed rows: 4 codes/byte (int2), 8 codes/3 bytes (int3), 2 codes/byte
 *   (int4), 5 base-3 codes/byte (ternary); row tails are padded with neutral
 *   `q = 0` codes and truncated back to `cols` on unpack;
 * - `scales` are float16 `[rows, cols / group_size]`, stored in act-order
 *   (`W[:, perm]`) group order when `perm` is present;
 * - column `c` uses scale group `invPerm[c] / group_size`.
 *
 * The output is **pre-transposed** to `[in_features, out_features]` row-major
 * (`data[c * out + o]`), which is the layout the matvec inner loops in
 * `model.ts` consume (contiguous output row per input channel).
 *
 * Zero runtime dependencies, pure TS, ESM. Node 24 can import this file
 * directly (type stripping); browsers consume it through a bundler.
 */

export type ManifestBits = 2 | 3 | 4 | "ternary";

export interface ManifestLayer {
  name: string;
  bits: ManifestBits;
  group_size: number;
  /** `[rows(out), cols(in)]` of the original weight. */
  shape: [number, number];
  offset: number;
  nbytes: number;
  scales_offset: number;
  scales_nbytes: number;
  perm_offset: number | null;
  perm_nbytes: number | null;
}

export interface ManifestTensor {
  name: string;
  dtype: "float16" | "float32";
  shape: number[];
  offset: number;
  nbytes: number;
}

export interface ManifestConfig {
  arch_type?: string;
  vocab_size: number;
  hidden_size: number;
  num_hidden_layers: number;
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim: number;
  intermediate_size: number;
  ffn_share_group?: number;
  moe_groups?: number[];
  num_experts?: number;
  moe_top_k?: number;
  moe_intermediate_size?: number;
  max_position_embeddings?: number;
  rope_theta?: number;
  rms_norm_eps?: number;
  tie_word_embeddings?: boolean;
  qbilinear_act1?: string;
  qbilinear_act2?: string;
  eos_token_id?: number;
  [key: string]: unknown;
}

export interface ManifestLicense {
  name?: string;
  spdx?: string;
  url?: string;
  attribution?: string;
  commercial_use?: boolean;
  modification?: string;
  [key: string]: unknown;
}

export interface Manifest {
  format: string;
  model_key: string;
  created_at?: string;
  quant?: {
    method?: string;
    bpp?: number;
    group_size?: number;
    bits_histogram?: Record<string, number>;
    num_layers?: number;
    [key: string]: unknown;
  };
  config: ManifestConfig;
  layers: ManifestLayer[];
  tensors: ManifestTensor[];
  tied?: Record<string, string>;
  license?: ManifestLicense;
  [key: string]: unknown;
}

/** One dequantized linear weight, row-major `[in, out]` (pre-transposed). */
export interface LinearWeight {
  data: Float32Array;
  in: number;
  out: number;
  name: string;
}

/** The four projections of a BiCrossGate module. */
export interface FFNWeight {
  q: LinearWeight;
  gate: LinearWeight;
  up: LinearWeight;
  down: LinearWeight;
}

export interface FFNGroupWeight {
  index: number;
  isMoE: boolean;
  shared: FFNWeight;
  experts: FFNWeight[];
}

export interface LayerWeight {
  index: number;
  inputNorm: Float32Array;
  postNorm: Float32Array;
  qNorm: Float32Array;
  kNorm: Float32Array;
  q: LinearWeight;
  k: LinearWeight;
  v: LinearWeight;
  o: LinearWeight;
  /**
   * `[num_experts, hidden]` FP32 router projection (row = expert) for the MoE
   * layers 6/7/8/9. Each bound layer has its **own** router, so this lives on
   * the layer, not on the shared FFN group.
   */
  router: Float32Array | null;
  /** `[num_experts]` FP32 aux-loss-free routing bias for this layer. */
  expertBias: Float32Array | null;
}

export interface DequantStats {
  layers: number;
  dequantMs: number;
  packedBytes: number;
  f32Bytes: number;
  bpp: number;
  missingExpertBias: string[];
  missingRouter: string[];
}

export interface DequantizedWeights {
  manifest: Manifest;
  config: ManifestConfig;
  embed: Float32Array;
  finalNorm: Float32Array;
  layers: LayerWeight[];
  ffnGroups: FFNGroupWeight[];
  stats: DequantStats;
}

const FORMAT = "miniyuanyuan-web/1";

const CODES_PER_GROUP: Record<string, number> = { "2": 4, "3": 8, "4": 2, ternary: 5 };
const BYTES_PER_GROUP: Record<string, number> = { "2": 1, "3": 3, "4": 1, ternary: 1 };

function fail(message: string): never {
  throw new Error(`[web-format] ${message}`);
}

function asInt(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
    fail(`${label} must be a non-negative integer, got ${String(value)}`);
  }
  return value;
}

function normalizeBits(value: unknown): ManifestBits {
  if (value === 2 || value === 3 || value === 4) return value;
  if (typeof value === "string") {
    const token = value.trim().toLowerCase();
    if (token === "2" || token === "int2") return 2;
    if (token === "3" || token === "int3") return 3;
    if (token === "4" || token === "int4") return 4;
    if (token === "ternary" || token === "1.58") return "ternary";
  }
  fail(`unsupported bits ${String(value)}`);
}

function bitsKey(bits: ManifestBits): string {
  return bits === "ternary" ? "ternary" : String(bits);
}

/** Exactly the table documented in `docs/web_format.md` section 3. */
export function packedRowBytes(bits: ManifestBits, cols: number): number {
  const cpg = CODES_PER_GROUP[bitsKey(bits)];
  const bpg = BYTES_PER_GROUP[bitsKey(bits)];
  return Math.ceil(cols / cpg) * bpg;
}

/** Neutral-code padding offset: int2->2, int3->4, int4->8, ternary->1. */
export function packingOffset(bits: ManifestBits): number {
  if (bits === 2) return 2;
  if (bits === 3) return 4;
  if (bits === 4) return 8;
  return 1; // ternary
}

// ---------------------------------------------------------------------------
// float16 -> float32
// ---------------------------------------------------------------------------
let FP16_LUT: Float32Array | null = null;

function buildFp16Lut(): Float32Array {
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    let value: number;
    if (exp === 0) {
      value = sign * Math.pow(2, -14) * (frac / 1024);
    } else if (exp === 0x1f) {
      value = frac === 0 ? sign * Infinity : NaN;
    } else {
      value = sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
    }
    lut[h] = value;
  }
  return lut;
}

/** Convert one IEEE-754 half (uint16 bits) to a JS number (float32 value). */
export function fp16ToFp32(half: number): number {
  if (FP16_LUT === null) FP16_LUT = buildFp16Lut();
  return FP16_LUT[half & 0xffff];
}

/** Decode `count` little-endian float16 values starting at `offset`. */
export function decodeFloat16Array(
  bytes: Uint8Array,
  offset: number,
  count: number,
  out?: Float32Array,
): Float32Array {
  if (FP16_LUT === null) FP16_LUT = buildFp16Lut();
  const lut = FP16_LUT;
  const target = out ?? new Float32Array(count);
  if (target.length < count) throw new Error("decodeFloat16Array: output too small");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < count; i++) {
    target[i] = lut[view.getUint16(offset + i * 2, true)];
  }
  return target;
}

/** Read a little-endian float32 array (unaligned-safe). */
export function decodeFloat32Array(
  bytes: Uint8Array,
  offset: number,
  count: number,
): Float32Array {
  const out = new Float32Array(count);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < count; i++) out[i] = view.getFloat32(offset + i * 4, true);
  return out;
}

// ---------------------------------------------------------------------------
// manifest parsing / validation
// ---------------------------------------------------------------------------
export function parseManifest(source: string | Manifest): Manifest {
  let manifest: Manifest;
  if (typeof source === "string") {
    try {
      manifest = JSON.parse(source) as Manifest;
    } catch (error) {
      fail(`manifest.json is not valid JSON: ${(error as Error).message}`);
    }
  } else {
    manifest = source;
  }
  if (!manifest || typeof manifest !== "object") fail("manifest must be an object");
  if (manifest.format !== FORMAT) {
    fail(`unsupported format ${String(manifest.format)} (expected ${FORMAT})`);
  }
  if (typeof manifest.model_key !== "string" || !manifest.model_key) {
    fail("manifest.model_key must be a non-empty string");
  }
  if (!manifest.config || typeof manifest.config !== "object") fail("manifest.config missing");
  const config = manifest.config;
  for (const key of [
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
  ]) {
    asInt((config as Record<string, unknown>)[key], `config.${key}`);
  }
  if (!Array.isArray(manifest.layers)) fail("manifest.layers must be an array");
  if (!Array.isArray(manifest.tensors)) fail("manifest.tensors must be an array");

  const layerNames = new Set<string>();
  for (const [index, layer] of manifest.layers.entries()) {
    if (!layer || typeof layer !== "object") fail(`layers[${index}] must be an object`);
    if (typeof layer.name !== "string" || !layer.name) fail(`layers[${index}].name missing`);
    if (layerNames.has(layer.name)) fail(`duplicate layer name ${layer.name}`);
    layerNames.add(layer.name);
    layer.bits = normalizeBits(layer.bits) as ManifestBits;
    asInt(layer.group_size, `layers[${index}].group_size`);
    if (!Array.isArray(layer.shape) || layer.shape.length !== 2) {
      fail(`layers[${index}].shape must be [rows, cols]`);
    }
    const rows = asInt(layer.shape[0], `layers[${index}].shape[0]`);
    const cols = asInt(layer.shape[1], `layers[${index}].shape[1]`);
    if (rows === 0 || cols === 0) fail(`layers[${index}] has an empty shape`);
    if (cols % layer.group_size !== 0) {
      fail(`layers[${index}] cols=${cols} not divisible by group_size=${layer.group_size}`);
    }
    asInt(layer.offset, `layers[${index}].offset`);
    asInt(layer.nbytes, `layers[${index}].nbytes`);
    asInt(layer.scales_offset, `layers[${index}].scales_offset`);
    asInt(layer.scales_nbytes, `layers[${index}].scales_nbytes`);
    if (layer.perm_offset !== null && layer.perm_offset !== undefined) {
      asInt(layer.perm_offset, `layers[${index}].perm_offset`);
      asInt(layer.perm_nbytes, `layers[${index}].perm_nbytes`);
    } else {
      layer.perm_offset = null;
      layer.perm_nbytes = null;
    }
  }

  const tensorNames = new Set<string>();
  for (const [index, tensor] of manifest.tensors.entries()) {
    if (!tensor || typeof tensor !== "object") fail(`tensors[${index}] must be an object`);
    if (typeof tensor.name !== "string" || !tensor.name) fail(`tensors[${index}].name missing`);
    if (tensorNames.has(tensor.name)) fail(`duplicate tensor name ${tensor.name}`);
    tensorNames.add(tensor.name);
    if (tensor.dtype !== "float16" && tensor.dtype !== "float32") {
      fail(`tensors[${index}].dtype must be float16/float32`);
    }
    if (!Array.isArray(tensor.shape) || tensor.shape.length === 0) {
      fail(`tensors[${index}].shape must be a non-empty array`);
    }
    tensor.shape = tensor.shape.map((value, dim) =>
      asInt(value, `tensors[${index}].shape[${dim}]`),
    );
    asInt(tensor.offset, `tensors[${index}].offset`);
    asInt(tensor.nbytes, `tensors[${index}].nbytes`);
  }
  return manifest;
}

function checkRange(bytesLength: number, offset: number, nbytes: number, label: string): void {
  if (offset < 0 || nbytes < 0 || offset + nbytes > bytesLength) {
    fail(`${label} range [${offset}, ${offset + nbytes}) exceeds weights.bin length ${bytesLength}`);
  }
}

// ---------------------------------------------------------------------------
// packed-code unpackers (row at a time)
// ---------------------------------------------------------------------------
function unpackRow2(bytes: Uint8Array, rowStart: number, cols: number, codes: Int8Array): void {
  let c = 0;
  let offset = rowStart;
  while (c < cols) {
    const byte = bytes[offset++];
    codes[c++] = (byte & 0x03) - 2;
    if (c < cols) codes[c++] = ((byte >> 2) & 0x03) - 2;
    if (c < cols) codes[c++] = ((byte >> 4) & 0x03) - 2;
    if (c < cols) codes[c++] = ((byte >> 6) & 0x03) - 2;
  }
}

function unpackRow4(bytes: Uint8Array, rowStart: number, cols: number, codes: Int8Array): void {
  let c = 0;
  let offset = rowStart;
  while (c < cols) {
    const byte = bytes[offset++];
    codes[c++] = (byte & 0x0f) - 8;
    if (c < cols) codes[c++] = (byte >> 4) - 8;
  }
}

function unpackRow3(bytes: Uint8Array, rowStart: number, cols: number, codes: Int8Array): void {
  let c = 0;
  let offset = rowStart;
  while (c < cols) {
    const value = bytes[offset] | (bytes[offset + 1] << 8) | (bytes[offset + 2] << 16);
    offset += 3;
    for (let i = 0; i < 8 && c < cols; i++) codes[c++] = ((value >> (3 * i)) & 0x07) - 4;
  }
}

const TERNARY_DIGITS = (() => {
  const table = new Uint8Array(243 * 5);
  for (let byte = 0; byte < 243; byte++) {
    let value = byte;
    for (let i = 0; i < 5; i++) {
      table[byte * 5 + i] = (value % 3) - 1;
      value = Math.floor(value / 3);
    }
  }
  return table;
})();

function unpackRowTernary(bytes: Uint8Array, rowStart: number, cols: number, codes: Int8Array): void {
  let c = 0;
  let offset = rowStart;
  while (c < cols) {
    const byte = bytes[offset++];
    const base = byte * 5;
    for (let i = 0; i < 5 && c < cols; i++) codes[c++] = TERNARY_DIGITS[base + i];
  }
}

function unpackRowCodes(
  bits: ManifestBits,
  bytes: Uint8Array,
  rowStart: number,
  cols: number,
  codes: Int8Array,
): void {
  if (bits === 2) return unpackRow2(bytes, rowStart, cols, codes);
  if (bits === 4) return unpackRow4(bytes, rowStart, cols, codes);
  if (bits === 3) return unpackRow3(bytes, rowStart, cols, codes);
  return unpackRowTernary(bytes, rowStart, cols, codes);
}

// ---------------------------------------------------------------------------
// layer dequantization
// ---------------------------------------------------------------------------
export interface DequantizedLayer {
  data: Float32Array; // [in, out]
  in: number;
  out: number;
}

/**
 * Dequantize one packed weight matrix into pre-transposed FP32 `[in, out]`.
 *
 * `bytes` must be the whole `weights.bin` (or a view containing every offset);
 * `layer` offsets are absolute within it.
 */
export function dequantizeLayer(layer: ManifestLayer, bytes: Uint8Array): DequantizedLayer {
  const [rows, cols] = layer.shape;
  const bits = normalizeBits(layer.bits) as ManifestBits;
  const groupSize = layer.group_size;
  const groups = cols / groupSize;
  const expectedRowBytes = packedRowBytes(bits, cols);
  const expectedPacked = rows * expectedRowBytes;
  if (layer.nbytes !== expectedPacked) {
    fail(
      `${layer.name}: nbytes=${layer.nbytes} but bits=${bits} shape=${rows}x${cols} ` +
        `requires ${expectedPacked} bytes`,
    );
  }
  checkRange(bytes.length, layer.offset, layer.nbytes, `${layer.name}.packed`);
  const scaleCount = rows * groups;
  if (layer.scales_nbytes !== scaleCount * 2) {
    fail(`${layer.name}: scales_nbytes=${layer.scales_nbytes} but expected ${scaleCount * 2}`);
  }
  checkRange(bytes.length, layer.scales_offset, layer.scales_nbytes, `${layer.name}.scales`);

  // act-order: scales follow W[:, perm]; column c uses group invPerm[c] / g.
  const groupIndex = new Int32Array(cols);
  if (layer.perm_offset !== null) {
    if (layer.perm_nbytes !== cols * 4) {
      fail(`${layer.name}: perm_nbytes=${layer.perm_nbytes} but cols=${cols}`);
    }
    checkRange(bytes.length, layer.perm_offset, layer.perm_nbytes, `${layer.name}.perm`);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const seen = new Uint8Array(cols);
    const invariant = new Int32Array(cols);
    for (let c = 0; c < cols; c++) {
      const value = view.getInt32(layer.perm_offset + c * 4, true);
      if (value < 0 || value >= cols || seen[value] === 1) {
        fail(`${layer.name}: perm is not a permutation at index ${c}`);
      }
      seen[value] = 1;
      invariant[value] = c;
    }
    for (let c = 0; c < cols; c++) groupIndex[c] = (invariant[c] / groupSize) | 0;
  } else {
    for (let c = 0; c < cols; c++) groupIndex[c] = (c / groupSize) | 0;
  }

  const scaleRow = new Float32Array(groups);
  const scaleCol = new Float32Array(cols);
  const codes = new Int8Array(cols);
  const dense = new Float32Array(rows * cols);
  const packed = bytes;

  for (let r = 0; r < rows; r++) {
    decodeFloat16Array(packed, layer.scales_offset + r * groups * 2, groups, scaleRow);
    for (let c = 0; c < cols; c++) scaleCol[c] = scaleRow[groupIndex[c]];
    unpackRowCodes(bits, packed, layer.offset + r * expectedRowBytes, cols, codes);
    const rowBase = r * cols;
    for (let c = 0; c < cols; c++) dense[rowBase + c] = codes[c] * scaleCol[c];
  }

  // Transpose [rows, cols] -> [cols, rows] with 32x32 cache blocks.
  const out = new Float32Array(cols * rows);
  const block = 32;
  for (let i0 = 0; i0 < rows; i0 += block) {
    const i1 = Math.min(i0 + block, rows);
    for (let j0 = 0; j0 < cols; j0 += block) {
      const j1 = Math.min(j0 + block, cols);
      for (let r = i0; r < i1; r++) {
        const rowBase = r * cols;
        for (let c = j0; c < j1; c++) out[c * rows + r] = dense[rowBase + c];
      }
    }
  }
  return { data: out, in: cols, out: rows };
}

// ---------------------------------------------------------------------------
// whole-model assembly
// ---------------------------------------------------------------------------
function getLayer(manifest: Manifest, name: string): ManifestLayer {
  const found = manifest.layers.find((layer) => layer.name === name);
  if (!found) fail(`manifest.layers is missing ${name}`);
  return found;
}

function getTensor(manifest: Manifest, name: string): ManifestTensor {
  const found = manifest.tensors.find((tensor) => tensor.name === name);
  if (!found) fail(`manifest.tensors is missing ${name}`);
  return found;
}

function tensorShape(tensor: ManifestTensor): number[] {
  return tensor.shape;
}

function readTensorF32(manifest: Manifest, tensor: ManifestTensor, bytes: Uint8Array): Float32Array {
  const count = tensor.shape.reduce((a, b) => a * b, 1);
  if (tensor.nbytes !== count * (tensor.dtype === "float16" ? 2 : 4)) {
    fail(`${tensor.name}: nbytes does not match dtype/shape`);
  }
  checkRange(bytes.length, tensor.offset, tensor.nbytes, tensor.name);
  if (tensor.dtype === "float16") {
    return decodeFloat16Array(bytes, tensor.offset, count);
  }
  return decodeFloat32Array(bytes, tensor.offset, count);
}

function linearFromManifest(
  manifest: Manifest,
  bytes: Uint8Array,
  name: string,
): LinearWeight {
  const layer = getLayer(manifest, name);
  const result = dequantizeLayer(layer, bytes);
  return { data: result.data, in: result.in, out: result.out, name };
}

function ffnFromNames(
  manifest: Manifest,
  bytes: Uint8Array,
  prefix: string,
): FFNWeight {
  return {
    q: linearFromManifest(manifest, bytes, `${prefix}.q`),
    gate: linearFromManifest(manifest, bytes, `${prefix}.gate_proj`),
    up: linearFromManifest(manifest, bytes, `${prefix}.up_proj`),
    down: linearFromManifest(manifest, bytes, `${prefix}.down_proj`),
  };
}

export interface BuildWeightsOptions {
  /** Called as layers finish dequantizing (for worker progress messages). */
  onProgress?: (done: number, total: number) => void;
  /** Optional wall-clock accumulator for benchmarking. */
  now?: () => number;
}

/**
 * Dequantize a complete `manifest.json` + `weights.bin` pair into FP32 model
 * weights. Only one layer's temporary `[rows, cols]` buffer is alive at a
 * time; the persistent footprint is the FP32 weight set (~120 MB for the
 * 30.34M MoE package).
 */
export function buildWeights(
  manifestInput: string | Manifest,
  weightsBytes: ArrayBuffer | Uint8Array,
  options: BuildWeightsOptions = {},
): DequantizedWeights {
  const manifest = parseManifest(manifestInput);
  const bytes =
    weightsBytes instanceof Uint8Array ? weightsBytes : new Uint8Array(weightsBytes);
  const config = manifest.config;
  const d = config.hidden_size;
  const layersCount = config.num_hidden_layers;
  const heads = config.num_attention_heads;
  const kvHeads = config.num_key_value_heads;
  const hd = config.head_dim;
  const inter = config.intermediate_size;
  const share = Math.max(1, (config.ffn_share_group as number) ?? 1);
  const groups = Math.ceil(layersCount / share);
  const moeGroups = new Set<number>((config.moe_groups as number[]) ?? []);
  const numExperts = (config.num_experts as number) ?? 0;
  const moeInter = (config.moe_intermediate_size as number) ?? d;
  if (heads * hd !== d) fail(`config: num_attention_heads * head_dim (${heads * hd}) != hidden_size (${d})`);
  if (d % heads !== 0) fail("config: hidden_size must be divisible by num_attention_heads");

  const now = options.now ?? (() => Date.now());
  const started = now();
  const totalSteps = layersCount + groups + 1;
  let step = 0;
  const tick = () => {
    step += 1;
    options.onProgress?.(step, totalSteps);
  };

  const missingExpertBias: string[] = [];
  const missingRouter: string[] = [];
  const tensors = manifest.tensors;
  const hasTensor = (name: string) => tensors.some((tensor) => tensor.name === name);

  // Embedding (also used as the tied LM head) and the final norm.
  const embedTensor = getTensor(manifest, "model.embed_tokens.weight");
  if (tensorShape(embedTensor)[0] !== config.vocab_size || tensorShape(embedTensor)[1] !== d) {
    fail("model.embed_tokens.weight shape mismatch");
  }
  const embed = readTensorF32(manifest, embedTensor, bytes);
  const finalNorm = readTensorF32(manifest, getTensor(manifest, "model.norm.weight"), bytes);

  // Transformer layers.
  const layers: LayerWeight[] = [];
  for (let i = 0; i < layersCount; i++) {
    const prefix = `model.layers.${i}`;
    const layer: LayerWeight = {
      index: i,
      inputNorm: readTensorF32(manifest, getTensor(manifest, `${prefix}.input_layernorm.weight`), bytes),
      postNorm: readTensorF32(manifest, getTensor(manifest, `${prefix}.post_attention_layernorm.weight`), bytes),
      qNorm: readTensorF32(manifest, getTensor(manifest, `${prefix}.self_attn.q_norm.weight`), bytes),
      kNorm: readTensorF32(manifest, getTensor(manifest, `${prefix}.self_attn.k_norm.weight`), bytes),
      q: linearFromManifest(manifest, bytes, `${prefix}.self_attn.q_proj`),
      k: linearFromManifest(manifest, bytes, `${prefix}.self_attn.k_proj`),
      v: linearFromManifest(manifest, bytes, `${prefix}.self_attn.v_proj`),
      o: linearFromManifest(manifest, bytes, `${prefix}.self_attn.o_proj`),
      router: null,
      expertBias: null,
    };
    if (moeGroups.has((i / share) | 0)) {
      const routerName = `${prefix}.moe_router.proj.weight`;
      const routerTensor = tensors.find((tensor) => tensor.name === routerName);
      if (routerTensor) {
        const routerData = readTensorF32(manifest, routerTensor, bytes);
        if (routerData.length !== numExperts * d) fail(`${routerName} shape mismatch`);
        layer.router = routerData;
      } else {
        missingRouter.push(routerName);
      }
      const biasName = `${prefix}.moe_router.expert_bias`;
      const biasTensor = tensors.find((tensor) => tensor.name === biasName);
      if (biasTensor) {
        const biasData = readTensorF32(manifest, biasTensor, bytes);
        if (biasData.length !== numExperts) fail(`${biasName} shape mismatch`);
        layer.expertBias = biasData;
      } else {
        missingExpertBias.push(biasName);
      }
    }
    if (layer.q.out !== heads * hd || layer.q.in !== d) fail(`${prefix}.q_proj shape mismatch`);
    if (layer.k.out !== kvHeads * hd || layer.k.in !== d) fail(`${prefix}.k_proj shape mismatch`);
    if (layer.o.out !== d || layer.o.in !== heads * hd) fail(`${prefix}.o_proj shape mismatch`);
    layers.push(layer);
    tick();
  }

  // FFN groups (dense shared groups and MoE groups with shared + routed experts).
  const ffnGroups: FFNGroupWeight[] = [];
  for (let g = 0; g < groups; g++) {
    const prefix = `model.ffn_groups.${g}`;
    const isMoE = moeGroups.has(g);
    const group: FFNGroupWeight = {
      index: g,
      isMoE,
      shared: ffnFromNames(manifest, bytes, isMoE ? `${prefix}.shared` : prefix),
      experts: [],
    };
    if (group.shared.gate.in !== 2 * d || group.shared.gate.out !== inter) {
      fail(`${prefix}: gate_proj shape mismatch (expected [2d, inter])`);
    }
    if (group.shared.down.in !== inter || group.shared.down.out !== d) {
      fail(`${prefix}: down_proj shape mismatch (expected [inter, d])`);
    }
    if (isMoE) {
      for (let e = 0; e < numExperts; e++) {
        group.experts.push(ffnFromNames(manifest, bytes, `${prefix}.experts.${e}`));
      }
      for (const expert of group.experts) {
        if (expert.down.in !== moeInter || expert.down.out !== d) {
          fail(`${prefix}.experts: down_proj shape mismatch (expected [moe_inter, d])`);
        }
      }
    }
    ffnGroups.push(group);
    tick();
  }

  let f32Bytes = embed.byteLength + finalNorm.byteLength;
  const countLinear = (linear: LinearWeight) => {
    f32Bytes += linear.data.byteLength;
  };
  for (const layer of layers) {
    countLinear(layer.q);
    countLinear(layer.k);
    countLinear(layer.v);
    countLinear(layer.o);
    f32Bytes += (layer.inputNorm.length + layer.postNorm.length + layer.qNorm.length + layer.kNorm.length) * 4;
    if (layer.router) f32Bytes += layer.router.byteLength;
    if (layer.expertBias) f32Bytes += layer.expertBias.byteLength;
  }
  for (const group of ffnGroups) {
    for (const linear of [group.shared.q, group.shared.gate, group.shared.up, group.shared.down]) {
      countLinear(linear);
    }
    for (const expert of group.experts) {
      for (const linear of [expert.q, expert.gate, expert.up, expert.down]) countLinear(linear);
    }
  }

  const packedBytes =
    manifest.layers.reduce((sum, layer) => sum + layer.nbytes, 0) +
    manifest.tensors.reduce((sum, tensor) => sum + tensor.nbytes, 0);
  const quant = manifest.quant ?? {};
  const bpp =
    typeof quant.bpp === "number"
      ? quant.bpp
      : (() => {
          const params = manifest.layers.reduce(
            (sum, layer) => sum + layer.shape[0] * layer.shape[1],
            0,
          );
          return params > 0 ? (packedBytes * 8) / params : 0;
        })();

  return {
    manifest,
    config,
    embed,
    finalNorm,
    layers,
    ffnGroups,
    stats: {
      layers: manifest.layers.length,
      dequantMs: now() - started,
      packedBytes,
      f32Bytes,
      bpp,
      missingExpertBias,
      missingRouter,
    },
  };
}

/** Best-effort human-readable package summary for progress/ready messages. */
export function describePackage(manifest: Manifest, bytes: number): {
  modelKey: string;
  bpp: number;
  bytes: number;
  tokens: number;
  layers: number;
  experts: number;
} {
  return {
    modelKey: manifest.model_key,
    bpp: typeof manifest.quant?.bpp === "number" ? manifest.quant.bpp : 0,
    bytes,
    tokens: manifest.config.vocab_size,
    layers: manifest.layers.length,
    experts: (manifest.config.num_experts as number) ?? 0,
  };
}
