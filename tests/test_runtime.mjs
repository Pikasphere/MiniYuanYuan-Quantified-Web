// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
/**
 * Node 24 test suite for the MiniYuanYuan web runtime (`node --test`).
 *
 * Sections:
 * 1. dequant.ts: handcrafted 2/3/4/ternary byte vectors, act-order perm, f16,
 *    manifest validation;
 * 2. tokenizer.ts: longest match, whitespace, specials, prompt template,
 *    decode;
 * 3. sampler.ts / generate.ts / worker.ts: determinism, KV-cache equivalence,
 *    streaming, abort and the worker protocol, driven by a tiny synthetic
 *    package built inside this file;
 * 4. optional real-package tests: enabled when `model/30.34m_moe_modeb_2.5bpp/`
 *    and `ref/parity.json` exist (saturn's fixtures) or when
 *    `MINIYUANYUAN_WEB_MODEL` / `MINIYUANYUAN_WEB_REF` point at them.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  buildWeights,
  decodeFloat16Array,
  dequantizeLayer,
  fp16ToFp32,
  packedRowBytes,
  parseManifest,
} from "../src/runtime/dequant.ts";
import { MiniTokenizer, makeTokenizer } from "../src/runtime/tokenizer.ts";
import {
  Sampler,
  applyRepetitionPenalty,
  banRepeatedNgrams,
  resolveSamplingParams,
} from "../src/runtime/sampler.ts";
import { generate } from "../src/runtime/generate.ts";
import { RuntimeModel } from "../src/runtime/model.ts";
import { RuntimeWorker } from "../src/runtime/worker.ts";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const REAL_MODEL_DIR = process.env.MINIYUANYUAN_WEB_MODEL
  ? path.resolve(process.env.MINIYUANYUAN_WEB_MODEL)
  : path.join(ROOT, "model", "30.34m_moe_modeb_2.5bpp");
const REAL_REF_DIR = process.env.MINIYUANYUAN_WEB_REF
  ? path.resolve(process.env.MINIYUANYUAN_WEB_REF)
  : path.join(ROOT, "ref");
const HAS_REAL_MODEL =
  fs.existsSync(path.join(REAL_MODEL_DIR, "manifest.json")) &&
  fs.existsSync(path.join(REAL_MODEL_DIR, "weights.bin")) &&
  fs.existsSync(path.join(REAL_MODEL_DIR, "tokenizer.json"));
const HAS_REAL_REF =
  HAS_REAL_MODEL && fs.existsSync(path.join(REAL_REF_DIR, "parity.json"));

// ---------------------------------------------------------------------------
// dialogue encoding (mirror of data/tokenizer.py encode_row, for CE fixtures)
// ---------------------------------------------------------------------------
function encodeRow(tokenizer, row) {
  const ids = [tokenizer.bosId];
  const labels = [-100];
  const context = typeof row.context === "string" ? row.context : "";
  if (context) {
    ids.push(tokenizer.userId);
    labels.push(-100);
    const contextIds = tokenizer.encode(context);
    ids.push(...contextIds);
    labels.push(...contextIds.map(() => -100));
    ids.push(tokenizer.sepId);
    labels.push(-100);
  }
  const turns = row.type === "text" && typeof row.text === "string"
    ? [{ role: "assistant", text: row.text }]
    : Array.isArray(row.turns) ? row.turns : [];
  for (const turn of turns) {
    if (!turn || typeof turn.text !== "string") continue;
    const isAssistant = String(turn.role ?? "").toLowerCase() === "assistant";
    ids.push(isAssistant ? tokenizer.assistantId : tokenizer.userId);
    labels.push(-100);
    const textIds = tokenizer.encode(turn.text);
    ids.push(...textIds);
    labels.push(...textIds.map((id) => (isAssistant ? id : -100)));
    ids.push(tokenizer.sepId);
    labels.push(isAssistant ? tokenizer.sepId : -100);
  }
  ids.push(tokenizer.eosId);
  labels.push(tokenizer.eosId);
  return { ids, labels };
}

// ---------------------------------------------------------------------------
// binary helpers
// ---------------------------------------------------------------------------
function toHalfBits(value) {
  const f32 = new Float32Array(1);
  f32[0] = value;
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >>> 31) & 0x1;
  let exponent = (u32 >>> 23) & 0xff;
  let mantissa = u32 & 0x7fffff;
  if (exponent === 0xff) return (sign << 15) | 0x7c00 | (mantissa ? 0x200 : 0);
  if (exponent === 0) return sign << 15;
  exponent = exponent - 127 + 15;
  if (exponent <= 0) {
    // subnormal half (test values stay exact for our inputs)
    return (sign << 15) | (mantissa >>> (1 - exponent + 13));
  }
  if (exponent >= 0x1f) return (sign << 15) | 0x7c00;
  return (sign << 15) | (exponent << 10) | (mantissa >>> 13);
}

class BinWriter {
  constructor() {
    this.bytes = [];
    this.length = 0;
  }
  align(n = 4) {
    while (this.length % n !== 0) this.u8([0]);
  }
  u8(values) {
    for (const value of values) {
      this.bytes.push(value & 0xff);
      this.length += 1;
    }
  }
  raw(arrayLike) {
    for (const value of arrayLike) this.u8([value]);
  }
  f32(values) {
    this.align(4);
    const buffer = new Uint8Array(new Float32Array(values).buffer);
    this.u8(buffer);
  }
  i32(values) {
    this.align(4);
    const buffer = new Uint8Array(new Int32Array(values).buffer);
    this.u8(buffer);
  }
  f16(values) {
    this.align(2);
    for (const value of values) {
      const bits = toHalfBits(value);
      this.u8([bits & 0xff, (bits >> 8) & 0xff]);
    }
  }
  finish() {
    return new Uint8Array(this.bytes);
  }
}

function packCodes(codes, bits, cols) {
  const cpg = { 2: 4, 3: 8, 4: 2, ternary: 5 }[String(bits)];
  const offset = bits === 2 ? 2 : bits === 3 ? 4 : bits === 4 ? 8 : 1;
  const groups = Math.ceil(cols / cpg);
  const rowBytes = groups * ({ 2: 1, 3: 3, 4: 1, ternary: 1 }[String(bits)]);
  const out = new Uint8Array(rowBytes);
  const padded = [];
  for (let i = 0; i < groups * cpg; i++) {
    padded.push(i < cols ? codes[i] + offset : offset);
  }
  for (let g = 0; g < groups; g++) {
    if (bits === 2) {
      const [a, b, c, d] = padded.slice(g * 4, g * 4 + 4);
      out[g] = a | (b << 2) | (c << 4) | (d << 6);
    } else if (bits === 4) {
      const [a, b] = padded.slice(g * 2, g * 2 + 2);
      out[g] = a | (b << 4);
    } else if (bits === 3) {
      let value = 0;
      for (let i = 0; i < 8; i++) value |= padded[g * 8 + i] << (3 * i);
      out[g * 3] = value & 0xff;
      out[g * 3 + 1] = (value >> 8) & 0xff;
      out[g * 3 + 2] = (value >> 16) & 0xff;
    } else {
      let value = 0;
      for (let i = 0; i < 5; i++) value += padded[g * 5 + i] * 3 ** i;
      out[g] = value;
    }
  }
  return out;
}

/** Build one self-contained manifest layer + bytes for the handcrafted tests. */
function makeLayerPackage({
  name = "w",
  bits,
  rows,
  cols,
  groupSize,
  codes,
  scales,
  perm = null,
}) {
  const writer = new BinWriter();
  writer.align(4);
  const offset = writer.length;
  for (let r = 0; r < rows; r++) {
    writer.raw(packCodes(codes.slice(r * cols, (r + 1) * cols), bits, cols));
  }
  const nbytes = writer.length - offset;
  writer.align(4);
  const scalesOffset = writer.length;
  writer.f16(scales);
  const scalesNbytes = writer.length - scalesOffset;
  let permOffset = null;
  let permNbytes = null;
  if (perm) {
    writer.align(4);
    permOffset = writer.length;
    writer.i32(perm);
    permNbytes = writer.length - permOffset;
  }
  const layer = {
    name,
    bits,
    group_size: groupSize,
    shape: [rows, cols],
    offset,
    nbytes,
    scales_offset: scalesOffset,
    scales_nbytes: scalesNbytes,
    perm_offset: permOffset,
    perm_nbytes: permNbytes,
  };
  return { layer, bytes: writer.finish() };
}

function expectClose(actual, expected, tolerance = 1e-6, label = "values") {
  assert.equal(actual.length, expected.length, `${label} length`);
  for (let i = 0; i < expected.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    assert.ok(diff <= tolerance, `${label}[${i}] = ${actual[i]} != ${expected[i]} (diff ${diff})`);
  }
}

// ---------------------------------------------------------------------------
// 1. dequant
// ---------------------------------------------------------------------------
test("dequant: int4 codes, scales and pre-transposed layout", () => {
  const codes = [1, -2, 3, -6, -8, -1, 0, 7];
  const scales = [0.5, 2.0, 0.25, -1.5];
  const { layer, bytes } = makeLayerPackage({
    bits: 4,
    rows: 2,
    cols: 4,
    groupSize: 2,
    codes,
    scales,
  });
  assert.equal(packedRowBytes(4, 4), 2);
  assert.equal(layer.nbytes, 4);
  const result = dequantizeLayer(layer, bytes);
  assert.equal(result.in, 4);
  assert.equal(result.out, 2);
  // [in, out] layout: out[c * rows + r]
  expectClose(
    result.data,
    [0.5, -2, -1, -0.25, 6, 0, -12, -10.5],
    1e-6,
    "int4",
  );
});

test("dequant: int2 row padding is dropped", () => {
  const { layer, bytes } = makeLayerPackage({
    bits: 2,
    rows: 1,
    cols: 5,
    groupSize: 5,
    codes: [1, -2, 0, -1, 1],
    scales: [0.25],
  });
  assert.equal(packedRowBytes(2, 5), 2);
  const result = dequantizeLayer(layer, bytes);
  expectClose(result.data, [0.25, -0.5, 0, -0.25, 0.25], 1e-6, "int2");
});

test("dequant: int3 24-bit little-endian groups", () => {
  const { layer, bytes } = makeLayerPackage({
    bits: 3,
    rows: 1,
    cols: 8,
    groupSize: 8,
    codes: [-4, -3, -2, -1, 0, 1, 2, 3],
    scales: [1.0],
  });
  const result = dequantizeLayer(layer, bytes);
  expectClose(result.data, [-4, -3, -2, -1, 0, 1, 2, 3], 1e-6, "int3");
  // Neutral padding (u = offset = 4) is not part of the first 8 codes.
  assert.equal(packedRowBytes(3, 4), 3);
});

test("dequant: ternary base-3 digits and padding", () => {
  const { layer, bytes } = makeLayerPackage({
    bits: "ternary",
    rows: 1,
    cols: 3,
    groupSize: 3,
    codes: [-1, 0, 1],
    scales: [0.5],
  });
  // [0,1,2] base-3 plus neutral padding digits u=1 -> 0 + 3 + 18 + 27 + 81 = 129
  assert.equal(bytes[layer.offset], 129);
  const result = dequantizeLayer(layer, bytes);
  expectClose(result.data, [-0.5, 0, 0.5], 1e-6, "ternary");
});

test("dequant: act-order perm selects scales by inverse permutation", () => {
  const { layer, bytes } = makeLayerPackage({
    bits: 4,
    rows: 1,
    cols: 4,
    groupSize: 2,
    codes: [1, 2, 3, 4],
    scales: [0.5, 2.0],
    perm: [2, 0, 3, 1],
  });
  const result = dequantizeLayer(layer, bytes);
  // inv = [1,3,0,2]; groups = [0,1,0,1]
  expectClose(result.data, [0.5, 4, 1.5, 8], 1e-6, "perm");
});

test("dequant: float16 conversion and scale decode", () => {
  assert.equal(fp16ToFp32(0x3c00), 1);
  assert.equal(fp16ToFp32(0x3800), 0.5);
  assert.equal(fp16ToFp32(0xc100), -2.5);
  assert.equal(fp16ToFp32(0x0001), 2 ** -24);
  assert.ok(Number.isNaN(fp16ToFp32(0x7e00)));
  assert.equal(fp16ToFp32(0x7bff), 65504);
  const writer = new BinWriter();
  writer.u8([0x00, 0x3c, 0x00, 0x38, 0x00, 0xc1]);
  const decoded = decodeFloat16Array(writer.finish(), 0, 3);
  expectClose(decoded, [1, 0.5, -2.5], 0, "f16");
});

test("dequant: manifest and layer validation errors", () => {
  assert.throws(() => parseManifest({ format: "nope", model_key: "m", config: {}, layers: [], tensors: [] }), /format/);
  const valid = {
    format: "miniyuanyuan-web/1",
    model_key: "m",
    config: {
      vocab_size: 8,
      hidden_size: 8,
      num_hidden_layers: 1,
      num_attention_heads: 2,
      num_key_value_heads: 1,
      head_dim: 4,
      intermediate_size: 16,
    },
    layers: [
      {
        name: "w",
        bits: 4,
        group_size: 2,
        shape: [1, 4],
        offset: 0,
        nbytes: 99,
        scales_offset: 0,
        scales_nbytes: 4,
        perm_offset: null,
        perm_nbytes: null,
      },
    ],
    tensors: [],
  };
  const manifest = parseManifest(structuredClone(valid));
  assert.equal(manifest.layers[0].bits, 4);
  assert.throws(() => dequantizeLayer(manifest.layers[0], new Uint8Array(128)), /nbytes/);

  // Duplicate perm indices must be rejected.
  const { layer, bytes } = makeLayerPackage({
    bits: 4,
    rows: 1,
    cols: 4,
    groupSize: 2,
    codes: [1, 1, 1, 1],
    scales: [1, 1],
    perm: [0, 0, 2, 3],
  });
  assert.throws(() => dequantizeLayer(layer, bytes), /permutation/);

  // group_size that does not divide cols must be rejected by the manifest.
  const bad = structuredClone(valid);
  bad.layers[0].group_size = 3;
  assert.throws(() => parseManifest(bad), /divisible/);
});

// ---------------------------------------------------------------------------
// 2. tokenizer
// ---------------------------------------------------------------------------
const TOKENIZER_SPEC = (() => {
  const tokens = [
    "<pad>", "<unk>", "<bos>", "<eos>", "<sep>", "<user>", "<assistant>", "<system>",
    "<mask>", "<num>", "<space>", "<newline>",
    "你", "好", "你好", "问", "答", "。", "量化", "什", "么", "是", "，", "请",
  ];
  for (let i = tokens.length; i < 32; i++) tokens.push(`x${i}`);
  return {
    tokens,
    specials: {
      "<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "<sep>": 4,
      "<user>": 5, "<assistant>": 6, "<system>": 7, "<mask>": 8, "<num>": 9,
      "<space>": 10, "<newline>": 11,
    },
    max_token_chars: 4,
    ws_map: { " ": 10, "\n": 11, "\t": 10 },
  };
})();

test("tokenizer: longest match, whitespace and unknown handling", () => {
  const tokenizer = new MiniTokenizer(TOKENIZER_SPEC);
  assert.equal(tokenizer.vocabSize, 32);
  assert.deepEqual(tokenizer.encode("你好"), [14]);
  assert.deepEqual(tokenizer.encode("你好，量化"), [14, 22, 18]);
  assert.deepEqual(tokenizer.encode("a b\nc"), [1, 10, 1, 11, 1]);
  assert.deepEqual(tokenizer.encode("请<sep>你"), [
    tokenizer.encode("请")[0],
    4,
    tokenizer.encode("你")[0],
  ]);
  assert.deepEqual(tokenizer.encode("", { bos: true, eos: true }), [2, 3]);
});

test("tokenizer: prompt template, decode and truncation", () => {
  const tokenizer = new MiniTokenizer(TOKENIZER_SPEC);
  assert.deepEqual(tokenizer.encodePrompt("你好"), [2, 5, 14, 4, 6]);
  assert.deepEqual(tokenizer.encodePrompt("你好", "量化"), [2, 5, 18, 4, 5, 14, 4, 6]);
  assert.deepEqual(tokenizer.encodePrompt("你好", "", false), [2, 5, 14, 4]);
  assert.deepEqual(
    tokenizer.encodeMessages([{ role: "user", content: "你好" }]),
    [2, 5, 14, 4, 6],
  );
  assert.deepEqual(
    tokenizer.encodeMessages([
      { role: "user", content: "你好" },
      { role: "assistant", content: "答" },
    ]),
    [2, 5, 14, 4, 6, tokenizer.encode("答")[0]],
  );
  assert.equal(tokenizer.decode([14, 4, 22], { skipSpecialTokens: true }), "你好，");
  assert.equal(tokenizer.decode([14, 4], { skipSpecialTokens: true }), "你好");
  assert.equal(tokenizer.decode([12, 10, 17]), "你 。");
  assert.equal(tokenizer.decode([12, 11]), "你\n");
  assert.deepEqual(tokenizer.truncatePrompt([2, 5, 14, 4, 6], 3), [2, 4, 6]);
});

// ---------------------------------------------------------------------------
// 3. sampler
// ---------------------------------------------------------------------------
test("sampler: repetition penalty signs and n-gram bans", () => {
  const logits = new Float32Array([2, -2, 1]);
  const touched = applyRepetitionPenalty(logits, [0, 1], 2);
  assert.equal(touched, 2);
  assert.deepEqual(Array.from(logits), [1, -4, 1]);

  const scores = new Float32Array([0, 1, 2, 3]);
  const banned = banRepeatedNgrams(scores, [1, 2, 3, 4, 2, 3, 4], 4);
  assert.equal(banned, 1);
  assert.equal(scores[2], -Infinity);

  assert.equal(new Sampler({}).params.repetitionPenalty, 1.08);
  assert.throws(() => resolveSamplingParams({ topP: 0 }), /topP/);
  assert.throws(() => resolveSamplingParams({ repetitionPenalty: 0 }), /repetitionPenalty/);

  const greedy = new Sampler({ temperature: 0, repetitionPenalty: 2, noRepeatNgram: 0 }, () => 0.5);
  assert.equal(greedy.sample(new Float32Array([3, 3]), []), 0);
  assert.equal(greedy.sample(new Float32Array([3, 3]), [0]), 1);
});

test("sampler: greedy argmax and deterministic top-p", () => {
  const logits = new Float32Array([0.1, 5, -1, 2]);
  assert.equal(Sampler.argmax(logits), 1);
  assert.equal(new Sampler({ temperature: 0, repetitionPenalty: 1, noRepeatNgram: 0 }).sample(logits), 1);

  const top = new Sampler({ temperature: 1, topP: 0.1, repetitionPenalty: 1, noRepeatNgram: 0 }, () => 0);
  assert.equal(top.sample(logits), 1);
  const all = new Sampler({ temperature: 1, topP: 1, repetitionPenalty: 1, noRepeatNgram: 0 }, () => 0.999999);
  assert.equal(all.sample(logits), 2);
});

// ---------------------------------------------------------------------------
// 4. tiny end-to-end package (model / generate / worker)
// ---------------------------------------------------------------------------
const D = 8;
const HEADS = 2;
const KV_HEADS = 1;
const HD = 4;
const INTER = 16;
const VOCAB = 32;
const MAX_POS = 32;

function makeLcg(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function makeTinyPackage() {
  const manifest = {
    format: "miniyuanyuan-web/1",
    model_key: "tiny-test",
    quant: { method: "unit-test", bpp: 4, group_size: 4, num_layers: 12 },
    config: {
      arch_type: "tiny",
      vocab_size: VOCAB,
      hidden_size: D,
      num_hidden_layers: 2,
      num_attention_heads: HEADS,
      num_key_value_heads: KV_HEADS,
      head_dim: HD,
      intermediate_size: INTER,
      ffn_share_group: 2,
      moe_groups: [],
      num_experts: 0,
      moe_top_k: 2,
      moe_intermediate_size: D,
      max_position_embeddings: MAX_POS,
      rope_theta: 1e6,
      rms_norm_eps: 1e-6,
      tie_word_embeddings: true,
      eos_token_id: 3,
    },
    layers: [],
    tensors: [],
    tied: { "lm_head.weight": "model.embed_tokens.weight" },
  };
  const rand = makeLcg(1234);
  const writer = new BinWriter();

  const addTensor = (name, dtype, shape, values) => {
    writer.align(4);
    const offset = writer.length;
    if (dtype === "float32") writer.f32(values);
    else writer.f16(values);
    manifest.tensors.push({ name, dtype, shape, offset, nbytes: writer.length - offset });
  };
  const addQuantLayer = (name, rows, cols, groupSize = 4) => {
    const groups = cols / groupSize;
    const codes = new Int32Array(rows * cols);
    for (let i = 0; i < codes.length; i++) codes[i] = Math.floor(rand() * 16) - 8;
    const scales = new Array(rows * groups).fill(0).map(() => 0.01 + 0.02 * rand());
    writer.align(4);
    const offset = writer.length;
    for (let r = 0; r < rows; r++) {
      writer.raw(packCodes(Array.from(codes.subarray(r * cols, (r + 1) * cols)), 4, cols));
    }
    const nbytes = writer.length - offset;
    writer.align(4);
    const scalesOffset = writer.length;
    writer.f16(scales);
    manifest.layers.push({
      name,
      bits: 4,
      group_size: groupSize,
      shape: [rows, cols],
      offset,
      nbytes,
      scales_offset: scalesOffset,
      scales_nbytes: writer.length - scalesOffset,
      perm_offset: null,
      perm_nbytes: null,
    });
  };

  addTensor("model.embed_tokens.weight", "float32", [VOCAB, D], Array.from({ length: VOCAB * D }, () => (rand() - 0.5) * 0.2));
  addTensor("model.norm.weight", "float32", [D], new Array(D).fill(1));
  for (let i = 0; i < 2; i++) {
    const prefix = `model.layers.${i}`;
    addTensor(`${prefix}.input_layernorm.weight`, "float32", [D], new Array(D).fill(1));
    addTensor(`${prefix}.post_attention_layernorm.weight`, "float32", [D], new Array(D).fill(1));
    addTensor(`${prefix}.self_attn.q_norm.weight`, "float32", [HD], new Array(HD).fill(1));
    addTensor(`${prefix}.self_attn.k_norm.weight`, "float32", [HD], new Array(HD).fill(1));
    addQuantLayer(`${prefix}.self_attn.q_proj`, HEADS * HD, D);
    addQuantLayer(`${prefix}.self_attn.k_proj`, KV_HEADS * HD, D);
    addQuantLayer(`${prefix}.self_attn.v_proj`, KV_HEADS * HD, D);
    addQuantLayer(`${prefix}.self_attn.o_proj`, D, HEADS * HD);
  }
  const ffnPrefix = "model.ffn_groups.0";
  addQuantLayer(`${ffnPrefix}.q`, 2 * D, D);
  addQuantLayer(`${ffnPrefix}.gate_proj`, INTER, 2 * D);
  addQuantLayer(`${ffnPrefix}.up_proj`, INTER, D);
  addQuantLayer(`${ffnPrefix}.down_proj`, D, INTER);
  return { manifest, weightsBytes: writer.finish() };
}

const TINY = makeTinyPackage();

test("weights: manifest assembly, stats and no expert-bias warnings", () => {
  const weights = buildWeights(TINY.manifest, TINY.weightsBytes);
  assert.equal(weights.layers.length, 2);
  assert.equal(weights.ffnGroups.length, 1);
  assert.equal(weights.ffnGroups[0].isMoE, false);
  assert.equal(weights.embed.length, VOCAB * D);
  assert.ok(weights.stats.f32Bytes > 0);
  assert.deepEqual(weights.stats.missingExpertBias, []);
  // Pre-transposed layout: [in, out].
  assert.equal(weights.layers[0].q.data.length, D * HEADS * HD);
  assert.equal(weights.layers[0].q.in, D);
  assert.equal(weights.layers[0].q.out, HEADS * HD);
  assert.equal(weights.ffnGroups[0].shared.gate.in, 2 * D);
  assert.equal(weights.ffnGroups[0].shared.gate.out, INTER);
});

test("model: prefill/decode determinism and KV-cache equivalence", () => {
  const model = new RuntimeModel(buildWeights(TINY.manifest, TINY.weightsBytes), { maxChunk: 4 });
  model.prefill([1, 2, 3]);
  const full = Float32Array.from(model.logits);
  assert.equal(model.cachedTokens, 3);
  assert.ok(full.every((value) => Number.isFinite(value)));

  model.prefill([1, 2]);
  const partial = Float32Array.from(model.decode(3));
  expectClose(partial, full, 1e-5, "kv equivalence");

  model.prefill([1, 2, 3]);
  expectClose(Float32Array.from(model.logits), full, 0, "determinism");
  assert.throws(() => model.prefill(new Array(MAX_POS).fill(1)), /maxPos/);
});

test("generate: greedy streaming is deterministic and reports stats", async () => {
  const model = new RuntimeModel(buildWeights(TINY.manifest, TINY.weightsBytes), { maxChunk: 4 });
  const tokenizer = new MiniTokenizer(TOKENIZER_SPEC);
  const run = async () => {
    const ids = [];
    const pieces = [];
    const stats = await generate(
      model,
      tokenizer,
      { prompt: "你好", params: { maxTokens: 5, temperature: 0, repetitionPenalty: 1, noRepeatNgram: 0 } },
      {
        onToken: (id, text) => {
          ids.push(id);
          pieces.push(text);
        },
        yieldToEventLoop: false,
      },
    );
    return { ids, pieces, stats };
  };
  const first = await run();
  const second = await run();
  assert.deepEqual(first.ids, second.ids);
  assert.ok(first.stats.generated > 0 && first.stats.generated <= 5);
  assert.equal(first.stats.promptTokens, 5);
  assert.ok(first.stats.decodeTokPerSec > 0);
  assert.equal(piecesJoin(first.pieces), tokenizer.decode(first.ids, { skipSpecialTokens: true }));
});

function piecesJoin(pieces) {
  return pieces.join("");
}

test("generate: abort stops the loop", async () => {
  const model = new RuntimeModel(buildWeights(TINY.manifest, TINY.weightsBytes), { maxChunk: 4 });
  const tokenizer = new MiniTokenizer(TOKENIZER_SPEC);
  const controller = new AbortController();
  let seen = 0;
  const stats = await generate(
    model,
    tokenizer,
    { prompt: "你好", params: { maxTokens: 20, temperature: 0, repetitionPenalty: 1, noRepeatNgram: 0 } },
    {
      onToken: () => {
        seen += 1;
        if (seen === 2) controller.abort();
      },
      signal: controller.signal,
      yieldToEventLoop: true,
    },
  );
  assert.equal(stats.aborted, true);
  assert.ok(stats.generated <= 3);
});

test("worker: init + generate protocol with injected IO", async () => {
  const posted = [];
  const files = new Map([
    ["http://test/manifest.json", TINY.manifest],
    ["http://test/weights.bin", TINY.weightsBytes.buffer],
    ["http://test/tokenizer.json", TOKENIZER_SPEC],
  ]);
  const worker = new RuntimeWorker({
    fetchJson: async (url) => {
      if (!files.has(url)) throw new Error(`missing ${url}`);
      return structuredClone(files.get(url));
    },
    fetchBytes: async (url) => {
      if (!files.has(url)) throw new Error(`missing ${url}`);
      return files.get(url);
    },
    post: (message) => posted.push(message),
  });

  await worker.handle({ type: "init", manifestUrl: "http://test/manifest.json", dtype: "f32" });
  const ready = posted.find((message) => message.type === "ready");
  assert.ok(ready);
  assert.equal(ready.info.modelKey, "tiny-test");
  assert.equal(ready.info.backend, "cpu");
  assert.ok(posted.some((message) => message.type === "progress" && message.phase === "dequant"));

  await worker.handle({
    type: "generate",
    messages: [{ role: "user", content: "你好" }],
    context: "",
    params: { maxTokens: 3, temperature: 0, repetitionPenalty: 1, noRepeatNgram: 0 },
  });
  const tokens = posted.filter((message) => message.type === "token");
  const done = posted.find((message) => message.type === "done");
  assert.ok(done);
  assert.ok(done.stats.generated >= 1);
  assert.ok(tokens.length >= 1);
  assert.ok(tokens.every((message) => typeof message.text === "string"));

  // A second generate while the first one is still running is rejected.
  const busyFirst = worker.handle({
    type: "generate",
    messages: [{ role: "user", content: "你好" }],
    params: { maxTokens: 4, temperature: 0, repetitionPenalty: 1, noRepeatNgram: 0 },
  });
  const busySecond = worker.handle({
    type: "generate",
    messages: [{ role: "user", content: "你好" }],
    params: { maxTokens: 2, temperature: 0, repetitionPenalty: 1, noRepeatNgram: 0 },
  });
  await Promise.all([busyFirst, busySecond]);
  assert.ok(posted.some((message) => message.type === "error" && /busy/.test(message.message)));
});

test("worker: abort message stops an in-flight generation", { timeout: 30000 }, async () => {
  const posted = [];
  const files = new Map([
    ["http://test/manifest.json", TINY.manifest],
    ["http://test/weights.bin", TINY.weightsBytes.buffer],
    ["http://test/tokenizer.json", TOKENIZER_SPEC],
  ]);
  const worker = new RuntimeWorker({
    fetchJson: async (url) => structuredClone(files.get(url)),
    fetchBytes: async (url) => files.get(url),
    post: (message) => posted.push(message),
  });
  await worker.handle({ type: "init", manifestUrl: "http://test/manifest.json" });
  const generated = [];
  const pending = worker.handle({
    type: "generate",
    messages: [{ role: "user", content: "你好" }],
    params: { maxTokens: 64, temperature: 0, repetitionPenalty: 1, noRepeatNgram: 0, stopIds: [] },
  });
  for (let i = 0; i < 200 && generated.length === 0; i++) {
    await new Promise((resolve) => setTimeout(resolve, 2));
    generated.push(...posted.filter((message) => message.type === "token"));
  }
  await worker.handle({ type: "abort" });
  await pending;
  const done = posted.find((message) => message.type === "done");
  assert.ok(done, "worker should still report done after abort");
  assert.equal(done.stats.aborted, true);
  assert.ok(done.stats.generated < 64, "abort should stop before the budget");
});

test("worker: rejects unsupported dtype and unknown messages", async () => {
  const posted = [];
  const worker = new RuntimeWorker({ post: (message) => posted.push(message) });
  await worker.handle({ type: "init", manifestUrl: "http://test/manifest.json", dtype: "f16" });
  assert.ok(posted.some((message) => message.type === "error" && /dtype/.test(message.message)));
  posted.length = 0;
  await worker.handle({ type: "bogus" });
  assert.ok(posted.some((message) => message.type === "error" && /unknown/.test(message.message)));
});

// ---------------------------------------------------------------------------
// 5. optional real package / parity fixtures (saturn)
// ---------------------------------------------------------------------------
test("real package: dequantize 30.34M MoE manifest", { skip: !HAS_REAL_MODEL }, () => {
  const manifestText = fs.readFileSync(path.join(REAL_MODEL_DIR, "manifest.json"), "utf8");
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(REAL_MODEL_DIR, "weights.bin")));
  const weights = buildWeights(manifestText, weightsBytes);
  assert.equal(weights.layers.length, 12);
  assert.equal(weights.ffnGroups.length, 6);
  assert.equal(weights.ffnGroups[3].isMoE, true);
  assert.equal(weights.ffnGroups[3].experts.length, 6);
  assert.ok(weights.stats.f32Bytes > 100 * 1024 * 1024);
  const manifest = parseManifest(manifestText);
  assert.equal(manifest.layers.length, 120);
});

function loadParityFixture() {
  const parity = JSON.parse(fs.readFileSync(path.join(REAL_REF_DIR, "parity.json"), "utf8"));
  const cases = parity.cases ?? parity.prompts ?? [];
  const logitsBuffer = fs.existsSync(path.join(REAL_REF_DIR, "logits.bin"))
    ? new Uint8Array(fs.readFileSync(path.join(REAL_REF_DIR, "logits.bin")))
    : null;
  const maxSteps = parity.logits?.shape?.[1] ?? parity.decode?.max_steps ?? 16;
  return { parity, cases, logitsBuffer, maxSteps };
}

function topK(logits, k) {
  const ids = Array.from({ length: logits.length }, (_, i) => i);
  ids.sort((a, b) => logits[b] - logits[a]);
  return ids.slice(0, k);
}

test("real tokenizer: prompt template matches the parity fixture", { skip: !HAS_REAL_REF }, () => {
  const { cases } = loadParityFixture();
  const tokenizerJson = JSON.parse(fs.readFileSync(path.join(REAL_MODEL_DIR, "tokenizer.json"), "utf8"));
  const tokenizer = MiniTokenizer.fromJSON(tokenizerJson);
  for (const item of cases) {
    const ids = tokenizer.encodePrompt(item.question, item.context ?? "");
    assert.deepEqual(ids, item.prompt_ids, `case ${item.index}: prompt ids differ from fixture`);
    assert.equal(tokenizer.vocabSize, 8302);
  }
});

test("real model: generate.ts greedy parity with tokenizer", { skip: !HAS_REAL_REF, timeout: 600000 }, async () => {
  const { cases } = loadParityFixture();
  const tokenizerJson = JSON.parse(fs.readFileSync(path.join(REAL_MODEL_DIR, "tokenizer.json"), "utf8"));
  const tokenizer = MiniTokenizer.fromJSON(tokenizerJson);
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(REAL_MODEL_DIR, "weights.bin")));
  const model = new RuntimeModel(
    buildWeights(fs.readFileSync(path.join(REAL_MODEL_DIR, "manifest.json"), "utf8"), weightsBytes),
  );
  for (const item of cases) {
    const ids = [];
    const stats = await generate(
      model,
      tokenizer,
      {
        prompt: item.question,
        context: item.context ?? "",
        params: { maxTokens: item.tokens.length, temperature: 0, repetitionPenalty: 1, noRepeatNgram: 0, stopIds: [] },
      },
      {
        onToken: (id) => ids.push(id),
        yieldToEventLoop: false,
      },
    );
    assert.deepEqual(ids, item.tokens, `case ${item.index}: generate token mismatch`);
    assert.equal(stats.promptTokens, item.prompt_ids.length);
    assert.ok(stats.decodeTokPerSec > 0);
  }
});

test("real model: greedy parity (tokens exact, logits <= 0.05, top-8 >= 7)", { skip: !HAS_REAL_REF, timeout: 600000 }, () => {
  const { parity, cases, logitsBuffer, maxSteps } = loadParityFixture();
  assert.ok(cases.length >= 1, "parity fixture has no cases");
  const manifestText = fs.readFileSync(path.join(REAL_MODEL_DIR, "manifest.json"), "utf8");
  const tokenizerJson = JSON.parse(fs.readFileSync(path.join(REAL_MODEL_DIR, "tokenizer.json"), "utf8"));
  const tokenizer = MiniTokenizer.fromJSON(tokenizerJson);
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(REAL_MODEL_DIR, "weights.bin")));
  const weights = buildWeights(manifestText, weightsBytes);
  const model = new RuntimeModel(weights);
  const manifest = parseManifest(manifestText);
  const vocab = manifest.config.vocab_size;

  for (const [caseIndex, item] of cases.entries()) {
    const promptIds = item.prompt_ids ?? item.input_ids;
    const expected = item.generated_ids ?? item.tokens ?? item.ids;
    assert.ok(Array.isArray(promptIds) && Array.isArray(expected), "parity case needs prompt_ids + tokens");
    const index = typeof item.index === "number" ? item.index : caseIndex;
    const got = [];
    const logitsRows = [];
    model.prefill(promptIds, { chunkSize: 64 });
    let logits = model.logits;
    for (let step = 0; step < expected.length; step++) {
      logitsRows.push(Float32Array.from(logits));
      const id = Sampler.argmax(logits);
      got.push(id);
      if (step + 1 < expected.length) logits = model.decode(id);
    }
    assert.deepEqual(got, expected, `case ${index}: generated token mismatch`);

    if (logitsBuffer !== null) {
      const steps = Math.min(4, expected.length);
      for (let step = 0; step < steps; step++) {
        const offset = ((index * maxSteps) + step) * vocab * 2;
        const reference = decodeFloat16Array(logitsBuffer, offset, vocab);
        let maxDiff = 0;
        for (let v = 0; v < vocab; v++) {
          maxDiff = Math.max(maxDiff, Math.abs(logitsRows[step][v] - reference[v]));
        }
        assert.ok(
          maxDiff <= 0.05,
          `case ${index} step ${step}: logits max err ${maxDiff.toFixed(4)} > 0.05`,
        );
        const expectedTop = new Set((item.steps?.[step]?.top8 ?? []).map((entry) => entry.id));
        if (expectedTop.size > 0) {
          const intersection = topK(logitsRows[step], 8).filter((id) => expectedTop.has(id)).length;
          assert.ok(
            intersection >= 7,
            `case ${index} step ${step}: top-8 intersection ${intersection} < 7`,
          );
        }
      }
    }
  }
  assert.ok(parity.vocab_size === undefined || parity.vocab_size === vocab);
});

// ---------------------------------------------------------------------------
// 6. optional acceptance benchmarks (run with env vars)
// ---------------------------------------------------------------------------
test("real model: holdout CE matches native fixture", {
  skip: !HAS_REAL_MODEL || !process.env.MINIYUANYUAN_WEB_VAL_CASES,
  timeout: 1800000,
}, () => {
  const fixtures = JSON.parse(fs.readFileSync(process.env.MINIYUANYUAN_WEB_VAL_CASES, "utf8"));
  const ref = JSON.parse(fs.readFileSync(path.join(REAL_REF_DIR, "val_ce.json"), "utf8"));
  const vocab = 8302;
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(REAL_MODEL_DIR, "weights.bin")));
  const model = new RuntimeModel(
    buildWeights(fs.readFileSync(path.join(REAL_MODEL_DIR, "manifest.json"), "utf8"), weightsBytes),
  );
  // 两种夹具都接受：{cases:[{input_ids,labels}],global}（预编码），或
  // tests/extract_val_rows.py 的原始 {rows:[{id,shard,row}]}（此处用运行时分词器现编）。
  let cases;
  let expectedTokens;
  let expectedCe;
  if (Array.isArray(fixtures.cases)) {
    cases = fixtures.cases;
    expectedTokens = fixtures.global.tokens;
    expectedCe = fixtures.global.ce;
  } else {
    const tokenizer = makeTokenizer(
      fs.readFileSync(path.join(REAL_MODEL_DIR, "tokenizer.json"), "utf8"),
    );
    cases = (fixtures.rows || []).map((rec) => {
      const sample = encodeRow(tokenizer, rec.row || {});
      return { input_ids: sample.ids, labels: sample.labels };
    });
    expectedTokens = ref.global.tokens;
    expectedCe = ref.global.ce;
  }
  let lossSum = 0;
  let tokens = 0;
  for (const item of cases) {
    const ids = item.input_ids;
    const labels = item.labels;
    const logits = model.logitsAll(ids);
    for (let t = 1; t < ids.length; t++) {
      const y = labels[t];
      if (y === -100) continue;
      const row = (t - 1) * vocab;
      let max = -Infinity;
      for (let v = 0; v < vocab; v++) if (logits[row + v] > max) max = logits[row + v];
      let sum = 0;
      for (let v = 0; v < vocab; v++) sum += Math.exp(logits[row + v] - max);
      lossSum += max + Math.log(sum) - logits[row + y];
      tokens += 1;
    }
  }
  const ce = lossSum / tokens;
  assert.equal(tokens, expectedTokens);
  assert.ok(
    Math.abs(ce - expectedCe) <= 0.01,
    `CE=${ce.toFixed(6)} vs native ${expectedCe.toFixed(6)}`,
  );
});

test("real model: decode/prefill performance targets", {
  skip: !HAS_REAL_MODEL || process.env.WEB_BENCH !== "1",
  timeout: 600000,
}, () => {
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(REAL_MODEL_DIR, "weights.bin")));
  const model = new RuntimeModel(
    buildWeights(fs.readFileSync(path.join(REAL_MODEL_DIR, "manifest.json"), "utf8"), weightsBytes),
  );
  const parity = JSON.parse(fs.readFileSync(path.join(REAL_REF_DIR, "parity.json"), "utf8"));
  model.prefill(parity.prompts[0].prompt_ids);
  let logits = model.logits;
  const steps = 48;
  const started = performance.now();
  for (let i = 0; i < steps; i++) logits = model.decode(Sampler.argmax(logits));
  const tokPerSec = steps / ((performance.now() - started) / 1000);
  assert.ok(tokPerSec >= 8, `decode ${tokPerSec.toFixed(1)} tok/s < 8`);

  const longIds = parity.prompts[2].prompt_ids.slice(0, 100);
  const prefillStart = performance.now();
  model.prefill(longIds, { chunkSize: 64 });
  const prefillSec = (performance.now() - prefillStart) / 1000;
  assert.ok(prefillSec <= 15, `prefill ${longIds.length} tokens took ${prefillSec.toFixed(2)}s > 15s`);

  const rss = process.memoryUsage().rss / 1e6;
  assert.ok(rss <= 512, `RSS ${rss.toFixed(0)} MB > 512 MB`);
  console.log(
    `[bench] decode ${tokPerSec.toFixed(1)} tok/s, prefill ${prefillSec.toFixed(2)}s/${longIds.length} tok, RSS ${rss.toFixed(0)} MB`,
  );
});
