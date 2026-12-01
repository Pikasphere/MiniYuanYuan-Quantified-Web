// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
/// <reference lib="webworker" />
/*
 * MiniYuanYuan Web —— ?mock=1 的内置假引擎（Worker）。
 *
 * 与真实 worker 使用完全相同的 postMessage 协议（docs/web_format.md §7），
 * 只是不下载/反量化任何文件，用来在没有模型包或 runtime 时演示 UI 与跑 E2E。
 *
 * 协议：
 *   主线程 → worker  {"type":"init","manifestUrl":...,"dtype":"f32"}
 *                    {"type":"generate","messages":[...],"context":"","params":{...}}
 *                    {"type":"abort"}
 *   worker → 主线程  {"type":"progress","phase":"download|dequant|ready","loaded":n,"total":m}
 *                    {"type":"ready","info":{"modelKey","bpp","bytes","tokens","backend"}}
 *                    {"type":"token","text":"字","id":n}
 *                    {"type":"done","stats":{"promptTokens","generated","decodeTokPerSec","prefillSec","loadSec"}}
 *                    {"type":"error","message":"..."}
 */

type Role = 'system' | 'user' | 'assistant';
interface ChatMessage { role: Role; content: string }
interface GenParams {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  repetitionPenalty?: number;
  noRepeatNgram?: number;
}
type Inbound =
  | { type: 'init'; manifestUrl?: string; dtype?: string }
  | { type: 'generate'; messages: ChatMessage[]; context?: string; params?: GenParams }
  | { type: 'abort' };

const scope = self as unknown as DedicatedWorkerGlobalScope;

const MOCK_BYTES = 15_716_393;
const CHAR_DELAY_MS = 24;

let ready = false;
let generating = false;
let aborted = false;
let timer: ReturnType<typeof setTimeout> | null = null;
let loadStartedAt = 0;
let loadSec = 0;
let generatedCount = 0;
let currentPromptTokens = 0;

function post(message: unknown): void {
  scope.postMessage(message);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function boot(): Promise<void> {
  loadStartedAt = performance.now();
  ready = false;

  const downloadSteps = 12;
  for (let i = 1; i <= downloadSteps; i++) {
    post({
      type: 'progress',
      phase: 'download',
      loaded: Math.round((MOCK_BYTES * i) / downloadSteps),
      total: MOCK_BYTES,
    });
    await sleep(40);
  }

  const dequantSteps = 6;
  for (let i = 1; i <= dequantSteps; i++) {
    post({ type: 'progress', phase: 'dequant', loaded: i, total: dequantSteps });
    await sleep(30);
  }

  loadSec = Math.round((performance.now() - loadStartedAt) / 100) / 10;
  post({ type: 'progress', phase: 'ready', loaded: 1, total: 1 });
  post({
    type: 'ready',
    info: {
      modelKey: '30.34m_moe (mock)',
      bpp: 2.425724637681159,
      bytes: MOCK_BYTES,
      tokens: 8302,
      backend: 'mock',
    },
  });
  ready = true;
}

function stopTimer(): void {
  if (timer !== null) {
    clearTimeout(timer);
    timer = null;
  }
}

function generate(message: Extract<Inbound, { type: 'generate' }>): void {
  if (!ready) {
    post({ type: 'error', message: 'mock 引擎尚未就绪，请等待 ready 事件后再发送。' });
    return;
  }
  stopTimer();
  aborted = false;
  generating = true;

  const params = message.params || {};
  const maxTokens = Math.max(1, Math.min(4096, params.maxTokens ?? 128));
  const messages = Array.isArray(message.messages) ? message.messages : [];
  const lastUser = [...messages].reverse().find((m) => m && m.role === 'user');
  const promptTokens = messages.reduce(
    (sum, m) => sum + (m && typeof m.content === 'string' ? Array.from(m.content).length : 0),
    0,
  );

  const reply =
    `收到：「${lastUser ? lastUser.content : ''}」\n\n` +
    '这是 ?mock=1 的离线演示回复：没有下载真实模型，逐字回显你的消息。' +
    '真实模式会把同样的请求交给浏览器内的 30.34M MoE 模型。';

  const chars = Array.from(reply).slice(0, maxTokens);
  const decodeStartedAt = performance.now();
  let index = 0;
  generatedCount = 0;
  currentPromptTokens = promptTokens;

  const tick = (): void => {
    if (aborted) {
      generating = false;
      return;
    }
    if (index >= chars.length) {
      const elapsed = Math.max(1, performance.now() - decodeStartedAt) / 1000;
      post({
        type: 'done',
        stats: {
          promptTokens,
          generated: chars.length,
          decodeTokPerSec: Math.round((chars.length / elapsed) * 10) / 10,
          prefillSec: 0.02,
          loadSec: Math.round((decodeStartedAt - loadStartedAt) * 10) / 10000,
        },
      });
      generating = false;
      return;
    }
    const text = chars[index++];
    generatedCount += 1;
    post({ type: 'token', text, id: text.codePointAt(0) ?? 0 });
    timer = setTimeout(tick, CHAR_DELAY_MS);
  };

  tick();
}

function abort(): void {
  const wasGenerating = generating;
  aborted = true;
  generating = false;
  stopTimer();
  // 与真实运行时一致：abort 后在边界处回 done(aborted=true)，主线程据此收尾。
  if (wasGenerating) {
    post({
      type: 'done',
      stats: {
        promptTokens: currentPromptTokens,
        generated: generatedCount,
        decodeTokPerSec: 0,
        prefillSec: 0,
        loadSec,
        aborted: true,
      },
    });
  }
}

scope.onmessage = (event: MessageEvent<Inbound>): void => {
  const message = event.data;
  if (!message || typeof message.type !== 'string') {
    return;
  }
  try {
    if (message.type === 'init') {
      void boot().catch((error: unknown) => {
        post({ type: 'error', message: `mock 初始化失败：${String(error)}` });
      });
      return;
    }
    if (message.type === 'generate') {
      generate(message);
      return;
    }
    if (message.type === 'abort') {
      abort();
      return;
    }
    post({ type: 'error', message: `mock 引擎不认识的消息类型：${String((message as { type?: unknown }).type)}` });
  } catch (error) {
    post({ type: 'error', message: `mock 引擎异常：${String(error)}` });
  }
};

export {};
