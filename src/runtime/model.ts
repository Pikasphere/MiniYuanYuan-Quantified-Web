// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
// Modified by MiniLM-JS Team, 2026-12-01 — browser/TypeScript rewrite of the GSQ-RCO packed inference path (see NOTICE).
/**
 * MiniYuanYuan 30.34M MoE forward pass for the web runtime (CPU, FP32).
 *
 * Implements exactly the semantics of `docs/web_format.md` section 5 and the
 * upstream `moxing/model_moe.py` + `model_p4.py` + `model_arena.py`:
 *
 * - RMSNorm;
 * - RoPE with precomputed cos/sin tables (positions up to
 *   `max_position_embeddings`);
 * - GQA attention (12 Q heads / 2 KV heads, 32-d heads, per-head q_norm /
 *   k_norm, causal mask, KV cache stores the *rotated* k);
 * - BiCrossGateFFN: `q1,q2 = chunk(q(x),2)`,
 *   `gate = gate_proj(cat(gelu(q1*x), silu(q2*x)))`, `y = down_proj(gate*up(x))`;
 * - MoE (groups 3/4): per-bound-layer router,
 *   `sigmoid(router(x)) + expert_bias`, top-2 with
 *   `w = scores[idx] / (sum + 1e-6)`, `shared(x) + Σ w_j * expert_j(x)`;
 * - tied LM head (`embed_tokens`).
 *
 * Weights come from `dequant.ts` pre-transposed to `[in, out]`, so every
 * matvec streams a contiguous weight row per input channel. All activations
 * and scratch buffers are preallocated; a decode step allocates nothing.
 */

import type {
  DequantizedWeights,
  FFNGroupWeight,
  FFNWeight,
  LayerWeight,
  LinearWeight,
  ManifestConfig,
} from "./dequant.ts";

export interface RuntimeModelOptions {
  /** Prompt chunk size for prefill (positions per forward pass). */
  maxChunk?: number;
  /** Override `max_position_embeddings` from the manifest. */
  maxPos?: number;
  onProgress?: (done: number, total: number) => void;
}

export interface PrefillOptions {
  chunkSize?: number;
  onProgress?: (done: number, total: number) => void;
}

function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

// Abramowitz & Stegun 7.1.26; max abs error 1.5e-7 over the real line.
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

function gelu(x: number): number {
  return 0.5 * x * (1 + erf(x / Math.SQRT2));
}

export class RuntimeModel {
  readonly weights: DequantizedWeights;
  readonly config: ManifestConfig;
  readonly d: number;
  readonly heads: number;
  readonly kvHeads: number;
  readonly hd: number;
  readonly headDimHalf: number;
  readonly inter: number;
  readonly moeInter: number;
  readonly vocab: number;
  readonly layerCount: number;
  readonly share: number;
  readonly groupCount: number;
  readonly maxPos: number;
  readonly maxChunk: number;
  readonly eps: number;

  private readonly kvK: Float32Array;
  private readonly kvV: Float32Array;
  private readonly cosTable: Float32Array;
  private readonly sinTable: Float32Array;
  private readonly invFreq: Float32Array;

  // Preallocated activation scratch (maxChunk rows).
  private readonly x: Float32Array;
  private readonly xnorm: Float32Array;
  private readonly attnQ: Float32Array;
  private readonly attnK: Float32Array;
  private readonly attnV: Float32Array;
  private readonly attnOut: Float32Array;
  private readonly attnProj: Float32Array;
  private readonly ffnQ: Float32Array;
  private readonly ffnB: Float32Array;
  private readonly gateBuf: Float32Array;
  private readonly upBuf: Float32Array;
  private readonly downBuf: Float32Array;
  private readonly ffnOut: Float32Array;
  private readonly routerScores: Float32Array;
  private readonly scoreBuf: Float32Array;

  readonly logits: Float32Array;

  private pos: number;

  constructor(weights: DequantizedWeights, options: RuntimeModelOptions = {}) {
    this.weights = weights;
    const cfg = weights.config;
    this.config = cfg;
    this.d = cfg.hidden_size;
    this.heads = cfg.num_attention_heads;
    this.kvHeads = cfg.num_key_value_heads;
    this.hd = cfg.head_dim;
    this.headDimHalf = this.hd / 2;
    this.inter = cfg.intermediate_size;
    this.moeInter = (cfg.moe_intermediate_size as number) ?? this.d;
    this.vocab = cfg.vocab_size;
    this.layerCount = cfg.num_hidden_layers;
    this.share = Math.max(1, (cfg.ffn_share_group as number) ?? 1);
    this.groupCount = Math.ceil(this.layerCount / this.share);
    this.maxPos = options.maxPos ?? (cfg.max_position_embeddings as number) ?? 1088;
    this.maxChunk = Math.max(1, options.maxChunk ?? 64);
    this.eps = (cfg.rms_norm_eps as number) ?? 1e-6;
    if (this.hd % 2 !== 0) throw new Error("[model] head_dim must be even for RoPE");
    if (this.heads % this.kvHeads !== 0) throw new Error("[model] heads % kvHeads != 0");

    this.kvK = new Float32Array(this.layerCount * this.kvHeads * this.maxPos * this.hd);
    this.kvV = new Float32Array(this.layerCount * this.kvHeads * this.maxPos * this.hd);

    const half = this.headDimHalf;
    const theta = (cfg.rope_theta as number) ?? 1e6;
    this.invFreq = new Float32Array(half);
    for (let j = 0; j < half; j++) this.invFreq[j] = Math.pow(theta, -j / half);
    this.cosTable = new Float32Array(this.maxPos * half);
    this.sinTable = new Float32Array(this.maxPos * half);
    for (let p = 0; p < this.maxPos; p++) {
      for (let j = 0; j < half; j++) {
        const angle = p * this.invFreq[j];
        this.cosTable[p * half + j] = Math.cos(angle);
        this.sinTable[p * half + j] = Math.sin(angle);
      }
    }

    const maxInter = Math.max(this.inter, this.moeInter, this.d);
    this.x = new Float32Array(this.maxChunk * this.d);
    this.xnorm = new Float32Array(this.maxChunk * this.d);
    this.attnQ = new Float32Array(this.maxChunk * this.d);
    this.attnK = new Float32Array(this.maxChunk * this.kvHeads * this.hd);
    this.attnV = new Float32Array(this.maxChunk * this.kvHeads * this.hd);
    this.attnOut = new Float32Array(this.maxChunk * this.d);
    this.attnProj = new Float32Array(this.maxChunk * this.d);
    this.ffnQ = new Float32Array(this.maxChunk * 2 * this.d);
    this.ffnB = new Float32Array(this.maxChunk * 2 * this.d);
    this.gateBuf = new Float32Array(this.maxChunk * maxInter);
    this.upBuf = new Float32Array(this.maxChunk * maxInter);
    this.downBuf = new Float32Array(this.maxChunk * this.d);
    this.ffnOut = new Float32Array(this.maxChunk * this.d);
    this.routerScores = new Float32Array((cfg.num_experts as number) ?? 6);
    this.scoreBuf = new Float32Array(this.maxPos);
    this.logits = new Float32Array(this.vocab);
    this.pos = 0;
  }

  get position(): number {
    return this.pos;
  }

  reset(): void {
    this.pos = 0;
  }

  // ------------------------------------------------------------------
  // primitives
  // ------------------------------------------------------------------
  private rmsNormRow(
    src: Float32Array,
    srcOff: number,
    weight: Float32Array,
    dst: Float32Array,
    dstOff: number,
  ): void {
    const d = this.d;
    let sum = 0;
    for (let j = 0; j < d; j++) {
      const v = src[srcOff + j];
      sum += v * v;
    }
    const scale = 1 / Math.sqrt(sum / d + this.eps);
    for (let j = 0; j < d; j++) dst[dstOff + j] = src[srcOff + j] * scale * weight[j];
  }

  private rmsNormHead(
    buf: Float32Array,
    off: number,
    weight: Float32Array,
  ): void {
    const hd = this.hd;
    let sum = 0;
    for (let j = 0; j < hd; j++) {
      const v = buf[off + j];
      sum += v * v;
    }
    const scale = 1 / Math.sqrt(sum / hd + this.eps);
    for (let j = 0; j < hd; j++) buf[off + j] = buf[off + j] * scale * weight[j];
  }

  /**
   * Batched `y[t, :] += x[t, :] @ W` with `W` stored `[in, out]`.
   * `xOff` selects a row inside a larger activation buffer (experts use T=1).
   */
  private linearT(
    x: Float32Array,
    xOff: number,
    rows: number,
    weight: LinearWeight,
    out: Float32Array,
  ): void {
    const inF = weight.in;
    const outF = weight.out;
    const data = weight.data;
    const len = rows * outF;
    out.fill(0, 0, len);
    for (let c = 0; c < inF; c++) {
      const woff = c * outF;
      for (let t = 0; t < rows; t++) {
        const a = x[xOff + t * inF + c];
        if (a === 0) continue;
        const yoff = t * outF;
        for (let o = 0; o < outF; o++) out[yoff + o] += a * data[woff + o];
      }
    }
  }

  private applyRopeAt(buf: Float32Array, off: number, pos: number): void {
    const half = this.headDimHalf;
    const base = pos * half;
    for (let j = 0; j < half; j++) {
      const x1 = buf[off + j];
      const x2 = buf[off + half + j];
      const c = this.cosTable[base + j];
      const s = this.sinTable[base + j];
      buf[off + j] = x1 * c - x2 * s;
      buf[off + half + j] = x2 * c + x1 * s;
    }
  }

  // ------------------------------------------------------------------
  // attention (writes into this.attnProj and adds the residual into x)
  // ------------------------------------------------------------------
  private attention(layer: LayerWeight, rows: number, startPos: number): void {
    const d = this.d;
    const hd = this.hd;
    const kv = this.kvHeads;
    const heads = this.heads;
    const nRep = heads / kv;
    const maxPos = this.maxPos;
    const kvLayerBase = layer.index * kv * maxPos * hd;

    this.linearT(this.xnorm, 0, rows, layer.q, this.attnQ);
    this.linearT(this.xnorm, 0, rows, layer.k, this.attnK);
    this.linearT(this.xnorm, 0, rows, layer.v, this.attnV);

    for (let t = 0; t < rows; t++) {
      const qBase = t * d;
      for (let h = 0; h < heads; h++) this.rmsNormHead(this.attnQ, qBase + h * hd, layer.qNorm);
      const kBase = t * kv * hd;
      for (let h = 0; h < kv; h++) this.rmsNormHead(this.attnK, kBase + h * hd, layer.kNorm);
      const pos = startPos + t;
      for (let h = 0; h < heads; h++) this.applyRopeAt(this.attnQ, qBase + h * hd, pos);
      for (let h = 0; h < kv; h++) this.applyRopeAt(this.attnK, kBase + h * hd, pos);
    }

    // Append rotated k / v into the per-layer cache.
    for (let t = 0; t < rows; t++) {
      const pos = startPos + t;
      for (let h = 0; h < kv; h++) {
        const src = (t * kv + h) * hd;
        const dst = kvLayerBase + (h * maxPos + pos) * hd;
        for (let j = 0; j < hd; j++) {
          this.kvK[dst + j] = this.attnK[src + j];
          this.kvV[dst + j] = this.attnV[src + j];
        }
      }
    }

    const scale = 1 / Math.sqrt(hd);
    const scores = this.scoreBuf;
    for (let t = 0; t < rows; t++) {
      const kvLen = startPos + t + 1;
      const qBase = t * d;
      for (let h = 0; h < heads; h++) {
        const kvh = (h / nRep) | 0;
        const qOff = qBase + h * hd;
        const kBase = kvLayerBase + kvh * maxPos * hd;
        let maxScore = -Infinity;
        for (let j = 0; j < kvLen; j++) {
          let acc = 0;
          const kOff = kBase + j * hd;
          for (let jj = 0; jj < hd; jj++) acc += this.attnQ[qOff + jj] * this.kvK[kOff + jj];
          const score = acc * scale;
          scores[j] = score;
          if (score > maxScore) maxScore = score;
        }
        let sum = 0;
        for (let j = 0; j < kvLen; j++) {
          const e = Math.exp(scores[j] - maxScore);
          scores[j] = e;
          sum += e;
        }
        const inv = 1 / sum;
        const outOff = qBase + h * hd;
        for (let j = 0; j < kvLen; j++) scores[j] *= inv;
        for (let jj = 0; jj < hd; jj++) {
          let acc = 0;
          for (let j = 0; j < kvLen; j++) acc += scores[j] * this.kvV[kBase + j * hd + jj];
          this.attnOut[outOff + jj] = acc;
        }
      }
    }
    this.linearT(this.attnOut, 0, rows, layer.o, this.attnProj);
    for (let i = 0; i < rows * d; i++) this.x[i] += this.attnProj[i];
  }

  // ------------------------------------------------------------------
  // feed-forward
  // ------------------------------------------------------------------
  private ffnForward(
    ffn: FFNWeight,
    x: Float32Array,
    xOff: number,
    rows: number,
    out: Float32Array,
    add: boolean,
  ): void {
    const d = this.d;
    this.linearT(x, xOff, rows, ffn.q, this.ffnQ);
    for (let t = 0; t < rows; t++) {
      const xb = xOff + t * d;
      const qb = t * 2 * d;
      for (let j = 0; j < d; j++) {
        const xv = x[xb + j];
        this.ffnB[qb + j] = gelu(this.ffnQ[qb + j] * xv);
        this.ffnB[qb + d + j] = silu(this.ffnQ[qb + d + j] * xv);
      }
    }
    this.linearT(this.ffnB, 0, rows, ffn.gate, this.gateBuf);
    this.linearT(x, xOff, rows, ffn.up, this.upBuf);
    const inter = ffn.gate.out;
    for (let i = 0; i < rows * inter; i++) this.gateBuf[i] *= this.upBuf[i];
    this.linearT(this.gateBuf, 0, rows, ffn.down, this.downBuf);
    if (add) {
      for (let i = 0; i < rows * d; i++) out[i] += this.downBuf[i];
    } else {
      out.set(this.downBuf.subarray(0, rows * d), 0);
    }
  }

  private moeForward(layer: LayerWeight, group: FFNGroupWeight, rows: number): void {
    const d = this.d;
    // Shared expert is always active: full batch.
    this.ffnForward(group.shared, this.xnorm, 0, rows, this.ffnOut, false);
    // Each bound layer has its own router (layers 6/7 and 8/9 in the 30.34M
    // MoE model), so routing is resolved per layer, not per shared group.
    const router = layer.router;
    const bias = layer.expertBias;
    const experts = group.experts;
    if (router === null) throw new Error(`[model] MoE layer ${layer.index} has no router`);
    const E = experts.length;
    const scores = this.routerScores;

    for (let t = 0; t < rows; t++) {
      const xb = t * d;
      let top1 = -Infinity;
      let top2 = -Infinity;
      let i1 = 0;
      let i2 = 0;
      for (let e = 0; e < E; e++) {
        let acc = 0;
        const roff = e * d;
        for (let c = 0; c < d; c++) acc += this.xnorm[xb + c] * router[roff + c];
        const sig = 1 / (1 + Math.exp(-acc));
        scores[e] = sig;
        const sel = sig + (bias ? bias[e] : 0);
        if (sel > top1) {
          top2 = top1;
          i2 = i1;
          top1 = sel;
          i1 = e;
        } else if (sel > top2) {
          top2 = sel;
          i2 = e;
        }
      }
      const denom = scores[i1] + scores[i2] + 1e-6;
      const w1 = scores[i1] / denom;
      const w2 = scores[i2] / denom;
      const first = experts[i1];
      this.ffnForward(first, this.xnorm, xb, 1, this.downBuf, false);
      for (let o = 0; o < d; o++) this.ffnOut[xb + o] += w1 * this.downBuf[o];
      const second = experts[i2];
      this.ffnForward(second, this.xnorm, xb, 1, this.downBuf, false);
      for (let o = 0; o < d; o++) this.ffnOut[xb + o] += w2 * this.downBuf[o];
    }
    for (let i = 0; i < rows * d; i++) this.x[i] += this.ffnOut[i];
  }

  // ------------------------------------------------------------------
  // chunk forward + logits
  // ------------------------------------------------------------------
  private forwardChunk(
    ids: ArrayLike<number>,
    rows: number,
    startPos: number,
    logitsOut: Float32Array | null = null,
    logitsRowBase = 0,
  ): void {
    if (rows <= 0 || rows > this.maxChunk) throw new Error(`[model] chunk ${rows} exceeds maxChunk ${this.maxChunk}`);
    if (startPos + rows > this.maxPos) throw new Error(`[model] position ${startPos + rows} exceeds maxPos ${this.maxPos}`);
    const d = this.d;
    const vocab = this.vocab;
    const embed = this.weights.embed;

    for (let t = 0; t < rows; t++) {
      const id = ids[t];
      if (!Number.isInteger(id) || id < 0 || id >= vocab) throw new Error(`[model] token id ${id} out of range`);
      this.x.set(embed.subarray(id * d, id * d + d), t * d);
    }

    for (let i = 0; i < this.layerCount; i++) {
      const layer = this.weights.layers[i];
      for (let t = 0; t < rows; t++) {
        this.rmsNormRow(this.x, t * d, layer.inputNorm, this.xnorm, t * d);
      }
      this.attention(layer, rows, startPos);
      for (let t = 0; t < rows; t++) {
        this.rmsNormRow(this.x, t * d, layer.postNorm, this.xnorm, t * d);
      }
      const group = this.weights.ffnGroups[(i / this.share) | 0];
      if (group.isMoE) {
        this.moeForward(layer, group, rows);
      } else {
        this.ffnForward(group.shared, this.xnorm, 0, rows, this.ffnOut, false);
        for (let k = 0; k < rows * d; k++) this.x[k] += this.ffnOut[k];
      }
    }

    if (logitsOut !== null) {
      // Teacher-forcing / CE path: final norm + tied LM head for every row.
      for (let t = 0; t < rows; t++) {
        this.rmsNormRow(this.x, t * d, this.weights.finalNorm, this.xnorm, t * d);
      }
      for (let t = 0; t < rows; t++) {
        const hOff = t * d;
        const outRow = (logitsRowBase + t) * vocab;
        for (let v = 0; v < vocab; v++) {
          let acc = 0;
          const base = v * d;
          for (let c = 0; c < d; c++) acc += this.xnorm[hOff + c] * embed[base + c];
          logitsOut[outRow + v] = acc;
        }
      }
    } else {
      // Generation only needs the last position's logits.
      this.rmsNormRow(this.x, (rows - 1) * d, this.weights.finalNorm, this.xnorm, 0);
      const h = this.xnorm;
      for (let v = 0; v < vocab; v++) {
        let acc = 0;
        const base = v * d;
        for (let c = 0; c < d; c++) acc += h[c] * embed[base + c];
        this.logits[v] = acc;
      }
    }
    this.pos = startPos + rows;
  }

  /** Run the prompt through the model in chunks, keeping the KV cache. */
  prefill(ids: number[], options: PrefillOptions = {}): void {
    this.reset();
    const chunkSize = Math.max(1, Math.min(options.chunkSize ?? this.maxChunk, this.maxChunk));
    const total = ids.length;
    if (total === 0) throw new Error("[model] prefill needs at least one token");
    if (total >= this.maxPos) throw new Error(`[model] prompt length ${total} ≥ maxPos ${this.maxPos}`);
    for (let start = 0; start < total; start += chunkSize) {
      const end = Math.min(start + chunkSize, total);
      this.forwardChunk(ids.slice(start, end), end - start, start);
      options.onProgress?.(end, total);
    }
  }

  /**
   * Teacher-forcing path used by parity/CE evaluation: run `ids` and return
   * FP32 logits for **every** position, row-major `[T, vocab]`.
   */
  logitsAll(ids: number[]): Float32Array {
    this.reset();
    const total = ids.length;
    if (total <= 0) throw new Error("[model] logitsAll needs at least one token");
    if (total >= this.maxPos) throw new Error(`[model] sequence length ${total} ≥ maxPos ${this.maxPos}`);
    const out = new Float32Array(total * this.vocab);
    const chunkSize = Math.min(this.maxChunk, total);
    for (let start = 0; start < total; start += chunkSize) {
      const end = Math.min(start + chunkSize, total);
      this.forwardChunk(ids.slice(start, end), end - start, start, out, start);
    }
    return out;
  }

  /** Decode one token and return the logits view (valid until the next call). */
  decode(tokenId: number): Float32Array {
    this.forwardChunk([tokenId], 1, this.pos);
    return this.logits;
  }

  /** Number of KV-cached positions (prompt + generated). */
  get cachedTokens(): number {
    return this.pos;
  }
}

export { erf, gelu, silu };
