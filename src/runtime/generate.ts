// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
// Modified by MiniLM-JS Team, 2026-12-01 — browser/TypeScript rewrite of the GSQ-RCO packed inference path (see NOTICE).
/**
 * Streaming generation loop for the web runtime, mirroring
 * `MiniYuanYuan-Deploy/app/engines/native_engine.py`:
 *
 * - prompt is encoded with the chat template (`context` + messages, or a raw
 *   prompt string), truncated to `maxPos - 1` keeping `<bos>` + recent tail;
 * - prefill runs in chunks and reports progress;
 * - each decode step samples from the model logits (repetition penalty 1.08
 *   and 4-gram ban by default), appends the token, and streams only the
 *   newly decoded text suffix (`skip_special_tokens=true`);
 * - generation stops on `<eos>` / `<sep>` (native behaviour) or `maxTokens`;
 * - an `AbortSignal` stops the loop and returns partial stats.
 */

import type { RuntimeModel } from "./model.ts";
import { Sampler, resolveSamplingParams, type ResolvedSamplingParams, type SamplingParams } from "./sampler.ts";
import type { ChatMessage, MiniTokenizer } from "./tokenizer.ts";

export interface GenerateParams extends SamplingParams {
  maxTokens?: number;
  /** Overrides the default `[<eos>, <sep>]` stop set when provided. */
  stopIds?: number[] | null;
}

export interface GenerateRequest {
  messages?: ChatMessage[];
  prompt?: string;
  context?: string;
  params?: GenerateParams;
}

export interface GenerateStats {
  promptTokens: number;
  generated: number;
  decodeTokPerSec: number;
  prefillSec: number;
  totalSec: number;
  aborted: boolean;
}

export interface GenerateHooks {
  onToken?: (id: number, text: string, generatedCount: number) => void;
  onPrefill?: (done: number, total: number) => void;
  signal?: AbortSignal | { aborted: boolean } | null;
  /** Await a macrotask between tokens so a Worker message loop stays live. */
  yieldToEventLoop?: boolean;
  now?: () => number;
}

function isAborted(signal: GenerateHooks["signal"]): boolean {
  return signal !== null && signal !== undefined && Boolean(signal.aborted);
}

function yieldNow(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** `[bos] ([user]context[sep]) user question [sep] [assistant]` etc. */
export function buildPromptIds(
  tokenizer: MiniTokenizer,
  request: GenerateRequest,
  maxPos: number,
): number[] {
  const context = typeof request.context === "string" ? request.context : "";
  let ids: number[];
  if (typeof request.prompt === "string" && request.prompt.length > 0) {
    ids = tokenizer.encodePrompt(request.prompt, context, true);
  } else if (Array.isArray(request.messages) && request.messages.length > 0) {
    ids = tokenizer.encodeMessages(request.messages, context, true);
  } else {
    throw new Error("[generate] request needs either `messages` or `prompt`");
  }
  const limit = Math.max(1, Math.floor(maxPos) - 1);
  return tokenizer.truncatePrompt(ids, limit);
}

const DEFAULT_MAX_TOKENS = 128;

/**
 * Run one generation request to completion (or abort). Returns token/time
 * statistics; streamed text goes through `hooks.onToken`.
 */
export async function generate(
  model: RuntimeModel,
  tokenizer: MiniTokenizer,
  request: GenerateRequest,
  hooks: GenerateHooks = {},
): Promise<GenerateStats> {
  const now = hooks.now ?? (() => performance.now());
  const params: ResolvedSamplingParams = resolveSamplingParams(request.params ?? {});
  const sampler = new Sampler(request.params ?? {});
  const startedAt = now();

  const promptIds = buildPromptIds(tokenizer, request, model.maxPos);
  const promptTokens = promptIds.length;
  const requested = Math.trunc(Number(request.params?.maxTokens ?? DEFAULT_MAX_TOKENS));
  if (!Number.isFinite(requested) || requested < 0) {
    throw new Error(`[generate] maxTokens must be a non-negative integer, got ${request.params?.maxTokens}`);
  }
  const budget = Math.min(
    requested,
    model.maxPos - promptTokens - 1,
  );
  const stopIds = new Set<number>(
    request.params?.stopIds ?? [tokenizer.eosId, tokenizer.sepId],
  );

  if (budget <= 0) {
    return {
      promptTokens,
      generated: 0,
      decodeTokPerSec: 0,
      prefillSec: 0,
      totalSec: now() - startedAt,
      aborted: false,
    };
  }

  const prefillStart = now();
  model.prefill(promptIds, {
    onProgress: (done, total) => hooks.onPrefill?.(done, total),
  });
  const prefillSec = (now() - prefillStart) / 1000;
  const decodeStart = now();

  const generated: number[] = [];
  let decoded = "";
  let aborted = false;
  let logits = model.logits;

  for (let step = 0; step < budget; step++) {
    if (isAborted(hooks.signal)) {
      aborted = true;
      break;
    }
    const history = promptIds.concat(generated);
    const token = sampler.sample(logits, history);
    generated.push(token);

    const text = tokenizer.decode(generated, { skipSpecialTokens: true });
    const previous = decoded;
    const delta = text.startsWith(previous) ? text.slice(previous.length) : text;
    decoded = text;
    // Always report the sampled id (delta may be empty for special/EOS tokens);
    // the worker decides whether an empty text piece is worth streaming.
    hooks.onToken?.(token, delta, generated.length);

    if (stopIds.has(token)) break;
    if (generated.length >= budget) break;

    logits = model.decode(token);
    if (hooks.yieldToEventLoop !== false) await yieldNow();
    if (isAborted(hooks.signal)) {
      aborted = true;
      break;
    }
  }

  const decodeSec = (now() - decodeStart) / 1000;
  return {
    promptTokens,
    generated: generated.length,
    decodeTokPerSec: decodeSec > 0 ? generated.length / decodeSec : 0,
    prefillSec,
    totalSec: (now() - startedAt) / 1000,
    aborted,
  };
}
