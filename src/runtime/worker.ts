// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
// Modified by MiniLM-JS Team, 2026-12-01 — browser/TypeScript rewrite of the GSQ-RCO packed inference path (see NOTICE).
/**
 * Web Worker front-end for the MiniYuanYuan runtime (`docs/web_format.md` §7).
 *
 * Protocol (main thread -> worker):
 *   {type:"init", manifestUrl, dtype?}
 *   {type:"generate", messages|prompt, context, params}
 *   {type:"abort"}
 *
 * Protocol (worker -> main thread):
 *   {type:"ready", info}
 *   {type:"progress", phase:"download"|"dequant"|"prefill"|"ready", loaded, total}
 *   {type:"token", text, id}
 *   {type:"done", stats}
 *   {type:"error", message}
 *
 * The class is injectable (`io`) so the same handler can run under Node tests
 * with a filesystem loader; the default IO uses `fetch` and works in any
 * browser Worker. The runtime is CPU/FP32 only (`dtype: "f32"`).
 */

import {
  buildWeights,
  describePackage,
  parseManifest,
  type DequantizedWeights,
  type Manifest,
} from "./dequant.ts";
import { generate, type GenerateRequest, type GenerateStats } from "./generate.ts";
import { RuntimeModel } from "./model.ts";
import { MiniTokenizer } from "./tokenizer.ts";

export interface RuntimeWorkerIO {
  fetchJson(url: string): Promise<unknown>;
  fetchBytes(
    url: string,
    onProgress?: (loaded: number, total: number) => void,
    signal?: AbortSignal | null,
  ): Promise<ArrayBuffer>;
  post(message: unknown): void;
}

export interface ReadyInfo {
  modelKey: string;
  bpp: number;
  bytes: number;
  tokens: number;
  backend: "cpu";
  layers?: number;
  f32Bytes?: number;
  loadSec?: number;
}

export type WorkerMessage =
  | { type: "init"; manifestUrl: string; dtype?: string }
  | { type: "generate"; messages?: GenerateRequest["messages"]; prompt?: string; context?: string; params?: GenerateRequest["params"] }
  | { type: "abort" };

function joinUrl(base: string, name: string): string {
  if (base.endsWith("/")) return `${base}${name}`;
  return `${base}/${name}`;
}

function dirname(url: string): string {
  const cleaned = url.split("?")[0].split("#")[0];
  const index = cleaned.lastIndexOf("/");
  return index >= 0 ? cleaned.slice(0, index + 1) : "";
}

const defaultIO: RuntimeWorkerIO = {
  async fetchJson(url: string): Promise<unknown> {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`fetch ${url} failed: HTTP ${response.status}`);
    return response.json();
  },
  async fetchBytes(
    url: string,
    onProgress?: (loaded: number, total: number) => void,
    signal?: AbortSignal | null,
  ): Promise<ArrayBuffer> {
    const response = await fetch(url, signal ? { signal } : undefined);
    if (!response.ok) throw new Error(`fetch ${url} failed: HTTP ${response.status}`);
    const total = Number(response.headers.get("content-length") ?? 0);
    if (response.body === null) {
      const buffer = await response.arrayBuffer();
      onProgress?.(buffer.byteLength, buffer.byteLength);
      return buffer;
    }
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.(loaded, total || loaded);
      }
    }
    const merged = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return merged.buffer;
  },
  post(message: unknown): void {
    const scope = globalThis as unknown as { postMessage?: (value: unknown) => void };
    if (typeof scope.postMessage === "function") scope.postMessage(message);
  },
};

export class RuntimeWorker {
  readonly io: RuntimeWorkerIO;
  private model: RuntimeModel | null = null;
  private tokenizer: MiniTokenizer | null = null;
  private weights: DequantizedWeights | null = null;
  private info: ReadyInfo | null = null;
  private busy = false;
  private abortRequested = false;
  private loadSec = 0;

  constructor(io: Partial<RuntimeWorkerIO> = {}) {
    this.io = { ...defaultIO, ...io };
  }

  get ready(): boolean {
    return this.model !== null && this.tokenizer !== null;
  }

  get readyInfo(): ReadyInfo | null {
    return this.info;
  }

  post(message: unknown): void {
    this.io.post(message);
  }

  async handle(message: unknown): Promise<void> {
    try {
      if (!message || typeof message !== "object") {
        throw new Error("worker message must be an object");
      }
      const type = (message as { type?: unknown }).type;
      if (type === "init") {
        await this.init(message as Extract<WorkerMessage, { type: "init" }>);
        return;
      }
      if (type === "generate") {
        await this.runGenerate(message as Extract<WorkerMessage, { type: "generate" }>);
        return;
      }
      if (type === "abort") {
        this.abortRequested = true;
        return;
      }
      throw new Error(`unknown worker message type ${String(type)}`);
    } catch (error) {
      this.post({ type: "error", message: error instanceof Error ? error.message : String(error) });
    }
  }

  private async init(message: Extract<WorkerMessage, { type: "init" }>): Promise<void> {
    const started = Date.now();
    if (typeof message.manifestUrl !== "string" || message.manifestUrl.length === 0) {
      throw new Error("init.manifestUrl must be a non-empty string");
    }
    if (message.dtype !== undefined && message.dtype !== "f32") {
      throw new Error(`unsupported dtype ${String(message.dtype)} (only f32 is implemented)`);
    }
    const manifestUrl = message.manifestUrl;
    const base = dirname(manifestUrl);
    const manifest = parseManifest((await this.io.fetchJson(manifestUrl)) as Manifest);

    this.post({ type: "progress", phase: "download", loaded: 0, total: manifest.layers.length });
    const weightsBuffer = await this.io.fetchBytes(joinUrl(base, "weights.bin"), (loaded, total) => {
      this.post({ type: "progress", phase: "download", loaded, total });
    });
    const tokenizerJson = await this.io.fetchJson(joinUrl(base, "tokenizer.json"));
    this.tokenizer = MiniTokenizer.fromJSON(tokenizerJson as Parameters<typeof MiniTokenizer.fromJSON>[0]);

    this.post({ type: "progress", phase: "dequant", loaded: 0, total: manifest.layers.length });
    this.weights = buildWeights(manifest, weightsBuffer, {
      onProgress: (done, total) => {
        this.post({ type: "progress", phase: "dequant", loaded: done, total });
      },
    });
    this.model = new RuntimeModel(this.weights);
    this.loadSec = (Date.now() - started) / 1000;
    const summary = describePackage(manifest, weightsBuffer.byteLength);
    this.info = {
      modelKey: summary.modelKey,
      bpp: summary.bpp,
      bytes: summary.bytes,
      tokens: summary.tokens,
      backend: "cpu",
      layers: summary.layers,
      f32Bytes: this.weights.stats.f32Bytes,
      loadSec: this.loadSec,
    };
    this.post({ type: "progress", phase: "ready", loaded: summary.bytes, total: summary.bytes });
    this.post({ type: "ready", info: this.info });
  }

  private async runGenerate(message: Extract<WorkerMessage, { type: "generate" }>): Promise<void> {
    if (!this.model || !this.tokenizer) throw new Error("worker is not initialized (send init first)");
    if (this.busy) throw new Error("worker is busy generating; send abort first");
    this.busy = true;
    this.abortRequested = false;
    const model = this.model;
    const tokenizer = this.tokenizer;
    const self = this;
    try {
      const stats: GenerateStats = await generate(
        model,
        tokenizer,
        {
          messages: message.messages,
          prompt: message.prompt,
          context: message.context,
          params: message.params,
        },
        {
          onToken: (id, text) => {
            if (text.length > 0) this.post({ type: "token", text, id });
          },
          onPrefill: (done, total) => {
            this.post({ type: "progress", phase: "prefill", loaded: done, total });
          },
          signal: {
            get aborted() {
              return self.abortRequested;
            },
          },
        },
      );
      this.post({
        type: "done",
        stats: { ...stats, loadSec: this.loadSec, aborted: stats.aborted },
      });
    } finally {
      this.busy = false;
    }
  }
}

/**
 * Install a worker message handler on the given scope. Called automatically
 * in a real Worker (where `onmessage` is part of the global scope); Node tests
 * import :class:`RuntimeWorker` directly.
 */
export function installWorkerHandler(
  scope: { addEventListener: (type: string, handler: (event: { data: unknown }) => void) => void },
  io: Partial<RuntimeWorkerIO> = {},
): RuntimeWorker {
  const worker = new RuntimeWorker(io);
  scope.addEventListener("message", (event) => {
    void worker.handle(event.data);
  });
  return worker;
}

const globalScope = globalThis as unknown as {
  onmessage?: unknown;
  addEventListener?: (type: string, handler: (event: { data: unknown }) => void) => void;
};
if ("onmessage" in globalScope && typeof globalScope.addEventListener === "function") {
  installWorkerHandler(globalScope as { addEventListener: (type: string, handler: (event: { data: unknown }) => void) => void });
}
