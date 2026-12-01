// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
// Modified by MiniLM-JS Team, 2026-12-01 — browser/TypeScript rewrite of the GSQ-RCO packed inference path (see NOTICE).
/**
 * Sampling for the web runtime, matching the native deploy engine
 * (`MiniYuanYuan-Deploy/app/engines/native_engine.py`):
 *
 * 1. repetition penalty (positive logits divided, negative multiplied) over
 *    the unique tokens of the whole history;
 * 2. 4-gram (configurable) repetition ban: forbid tokens that would reproduce
 *    an n-gram already present;
 * 3. `temperature <= 1e-5` -> greedy argmax;
 * 4. otherwise temperature scaling + optional top-p nucleus sampling,
 *    sampled with an injectable RNG (deterministic in tests).
 *
 * If penalties/ngram bans leave no finite candidate the raw logits are used,
 * exactly like the native engine.
 */

export interface SamplingParams {
  temperature?: number;
  topP?: number;
  repetitionPenalty?: number;
  noRepeatNgram?: number;
}

export interface ResolvedSamplingParams {
  temperature: number;
  topP: number;
  repetitionPenalty: number;
  noRepeatNgram: number;
}

export const DEFAULT_SAMPLING: ResolvedSamplingParams = {
  temperature: 0.7,
  topP: 0.9,
  repetitionPenalty: 1.08,
  noRepeatNgram: 4,
};

export function resolveSamplingParams(params: SamplingParams = {}): ResolvedSamplingParams {
  const temperature = Number(params.temperature ?? DEFAULT_SAMPLING.temperature);
  const topP = Number(params.topP ?? DEFAULT_SAMPLING.topP);
  const repetitionPenalty = Number(
    params.repetitionPenalty ?? DEFAULT_SAMPLING.repetitionPenalty,
  );
  const noRepeatNgram = Number(params.noRepeatNgram ?? DEFAULT_SAMPLING.noRepeatNgram);
  if (!Number.isFinite(temperature) || temperature < 0) {
    throw new Error(`[sampler] temperature must be >= 0, got ${temperature}`);
  }
  if (!Number.isFinite(topP) || topP <= 0 || topP > 1) {
    throw new Error(`[sampler] topP must be in (0, 1], got ${topP}`);
  }
  if (!Number.isFinite(repetitionPenalty) || repetitionPenalty <= 0) {
    throw new Error(`[sampler] repetitionPenalty must be > 0, got ${repetitionPenalty}`);
  }
  if (!Number.isInteger(noRepeatNgram) || noRepeatNgram < 0) {
    throw new Error(`[sampler] noRepeatNgram must be a non-negative integer, got ${noRepeatNgram}`);
  }
  return { temperature, topP, repetitionPenalty, noRepeatNgram };
}

/**
 * Apply the upstream repetition penalty **in place** to `scores`.
 * Returns the number of tokens modified.
 */
export function applyRepetitionPenalty(
  scores: Float32Array,
  history: ArrayLike<number>,
  penalty: number,
): number {
  if (!(penalty > 0)) throw new Error(`[sampler] repetitionPenalty must be > 0, got ${penalty}`);
  if (penalty === 1.0 || history.length === 0) return 0;
  const seen = new Set<number>();
  let touched = 0;
  for (let i = 0; i < history.length; i++) {
    const id = history[i];
    if (!Number.isInteger(id) || id < 0 || id >= scores.length || seen.has(id)) continue;
    seen.add(id);
    const value = scores[id];
    scores[id] = value > 0 ? value / penalty : value * penalty;
    touched += 1;
  }
  return touched;
}

/**
 * Ban tokens that would immediately repeat an existing n-gram. Returns the
 * number of banned ids (may exceed the number actually set if out of range).
 */
export function banRepeatedNgrams(
  scores: Float32Array,
  history: ArrayLike<number>,
  ngramSize: number,
): number {
  const n = Math.trunc(ngramSize);
  if (n < 2 || history.length < n) return 0;
  const ids = Array.from({ length: history.length }, (_, i) => history[i]);
  const prefixLen = n - 1;
  const prefix = ids.slice(ids.length - prefixLen);
  const banned = new Set<number>();
  for (let start = 0; start + n <= ids.length; start++) {
    let match = true;
    for (let k = 0; k < prefixLen; k++) {
      if (ids[start + k] !== prefix[k]) {
        match = false;
        break;
      }
    }
    if (match) banned.add(ids[start + n - 1]);
  }
  if (banned.size === 0) return 0;
  const valid = [...banned].filter((id) => id >= 0 && id < scores.length);
  if (valid.length > 0 && valid.length < scores.length) {
    for (const id of valid) scores[id] = -Infinity;
  }
  return banned.size;
}

export type Rng = () => number;

/**
 * Stateful sampler with reusable scratch buffers (one instance per worker).
 * `sample()` returns the chosen token id and does not mutate the input logits.
 */
export class Sampler {
  params: ResolvedSamplingParams;
  private work: Float32Array | null = null;
  private order: Int32Array | null = null;
  private cumulative: Float32Array | null = null;
  private rng: Rng;

  constructor(params: SamplingParams = {}, rng: Rng = Math.random) {
    this.params = resolveSamplingParams(params);
    this.rng = rng;
  }

  setParams(params: SamplingParams): void {
    this.params = resolveSamplingParams(params);
  }

  setRng(rng: Rng): void {
    this.rng = rng;
  }

  private ensure(size: number): void {
    if (this.work === null || this.work.length !== size) {
      this.work = new Float32Array(size);
      this.order = new Int32Array(size);
      this.cumulative = new Float32Array(size);
    }
  }

  /** Greedy argmax over a logits vector (ties resolved to the lower id). */
  static argmax(logits: Float32Array): number {
    let best = 0;
    let bestValue = logits[0];
    for (let i = 1; i < logits.length; i++) {
      if (logits[i] > bestValue) {
        bestValue = logits[i];
        best = i;
      }
    }
    return best;
  }

  sample(logits: Float32Array, history: ArrayLike<number> = []): number {
    const { temperature, topP, repetitionPenalty, noRepeatNgram } = this.params;
    this.ensure(logits.length);
    const work = this.work as Float32Array;
    work.set(logits);

    applyRepetitionPenalty(work, history, repetitionPenalty);
    banRepeatedNgrams(work, history, noRepeatNgram);

    let allBanned = true;
    for (let i = 0; i < work.length; i++) {
      if (work[i] > -Infinity) {
        allBanned = false;
        break;
      }
    }
    if (allBanned) work.set(logits);

    if (temperature <= 1e-5) return Sampler.argmax(work);

    const invTemp = 1 / Math.max(temperature, 1e-5);
    for (let i = 0; i < work.length; i++) work[i] *= invTemp;

    let maxValue = -Infinity;
    for (let i = 0; i < work.length; i++) if (work[i] > maxValue) maxValue = work[i];
    let total = 0;
    for (let i = 0; i < work.length; i++) {
      const value = Math.exp(work[i] - maxValue);
      work[i] = value;
      total += value;
    }

    const order = this.order as Int32Array;
    const cumulative = this.cumulative as Float32Array;
    for (let i = 0; i < work.length; i++) order[i] = i;
    order.sort((a, b) => work[b] - work[a]);

    let running = 0;
    for (let i = 0; i < work.length; i++) {
      running += work[order[i]];
      cumulative[i] = running / total;
    }

    // Keep the prefix whose *previous* cumulative mass is still <= topP, i.e.
    // the same shift-by-one cutoff as the native torch implementation.
    let kept = work.length;
    if (topP < 1) {
      kept = 0;
      for (let i = 0; i < work.length; i++) {
        if (i === 0 || cumulative[i - 1] <= topP) kept = i + 1;
        else break;
      }
      kept = Math.max(1, kept);
    }
    let mass = 0;
    for (let i = 0; i < kept; i++) mass += work[order[i]];
    let target = this.rng() * mass;
    if (!(target >= 0) || !Number.isFinite(target)) target = 0;
    let picked = order[kept - 1];
    let acc = 0;
    for (let i = 0; i < kept; i++) {
      acc += work[order[i]];
      if (target < acc) {
        picked = order[i];
        break;
      }
    }
    return picked;
  }
}
