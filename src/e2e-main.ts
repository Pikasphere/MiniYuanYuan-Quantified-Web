// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
/// <reference lib="dom" />
/*
 * tests/e2e.html 的主线程入口（esbuild 打包成 web/dist/e2e-main.js）。
 *
 * 设计目标：让 `chrome --headless=new --dump-dom --virtual-time-budget=N`
 * 稳定拿到最终结果。
 *
 * 为什么不用 Worker / 不用异步 fetch：
 *   --virtual-time-budget 的虚拟时间在渲染器空闲时会快速推进，且不会等待
 *   Worker 或 fetch 的完成；如果页面里有 setTimeout 看门狗，它会在虚拟时间里
 *   瞬间到期。因此本文件**同步**完成整条链路（同步 XHR 取 manifest/weights/
 *   tokenizer → 同步反量化 → 同步贪心生成），全部发生在模块脚本执行期间，
 *   虚拟时间没有机会插入；dump 时标题已经写好。
 *
 * 代价：会短暂阻塞主线程（~0.5 s），对测试页可以接受；页面 UI 的 Worker 路径
 * 由 CDP 验收覆盖（?mock=1 与真实模型都验证过）。
 *
 * 输出（<pre id="out">，逐行 key: value）：
 *   status: done | error
 *   model / bpp / bytes / backend
 *   prompt / max_tokens
 *   generated / ids / text
 *   stats: {...}
 *   load_sec / elapsed_sec
 *
 * 成功时 document.title = "E2E-DONE"，失败时 "E2E-FAIL"。
 */

import { buildWeights, describePackage, parseManifest } from './runtime/dequant';
import { generate } from './runtime/generate';
import { RuntimeModel } from './runtime/model';
import { MiniTokenizer } from './runtime/tokenizer';

(window as unknown as Record<string, unknown>).__E2E_BOOT__ = true;

const DEFAULT_MODEL = '../model/30.34m_moe_modeb_2.5bpp/manifest.json';
const query = new URLSearchParams(location.search);
const prompt = query.get('prompt') || '你好';
const maxTokens = Math.max(1, Math.min(512, parseInt(query.get('max_tokens') || '8', 10) || 8));
const modelParam = query.get('model') || DEFAULT_MODEL;

const out = document.getElementById('out') as HTMLPreElement | null;
const startedAt = performance.now();
const lines: string[] = [];
let finished = false;

function render(status: string): void {
  if (!out) return;
  out.textContent = ['status: ' + status].concat(lines).join('\n');
}

function finish(status: string, title: string, extra: Record<string, unknown>): void {
  if (finished) return;
  finished = true;
  render(status);
  document.title = title;
  (window as unknown as Record<string, unknown>).__E2E__ = { status, lines: lines.slice(), ...extra };
}

function fail(message: string): void {
  lines.length = 0;
  lines.push('message: ' + String(message).replace(/\s+/g, ' ').slice(0, 2000));
  finish('error', 'E2E-FAIL', { message: String(message) });
}

function joinUrl(base: string, name: string): string {
  return base.endsWith('/') ? base + name : base + '/' + name;
}

function dirname(url: string): string {
  const cleaned = url.split('?')[0].split('#')[0];
  const index = cleaned.lastIndexOf('/');
  return index >= 0 ? cleaned.slice(0, index + 1) : '';
}

/** 同步 XHR：保证整个 E2E 在模块脚本执行期间完成，虚拟时间无法插入。 */
function syncText(url: string): string {
  const xhr = new XMLHttpRequest();
  xhr.open('GET', url, false);
  xhr.send(null);
  if (xhr.status < 200 || xhr.status >= 300) {
    throw new Error(`fetch ${url} failed: HTTP ${xhr.status}`);
  }
  return xhr.responseText;
}

function syncBuffer(url: string): ArrayBuffer {
  // 同步 XHR 在 document 里不允许设置 responseType='arraybuffer'，
  // 用 x-user-defined 让每个字节落在字符低 8 位，再还原成 Uint8Array。
  const xhr = new XMLHttpRequest();
  xhr.open('GET', url, false);
  xhr.overrideMimeType('text/plain; charset=x-user-defined');
  xhr.send(null);
  if (xhr.status < 200 || xhr.status >= 300) {
    throw new Error(`fetch ${url} failed: HTTP ${xhr.status}`);
  }
  const text = xhr.responseText;
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) {
    bytes[i] = text.charCodeAt(i) & 0xff;
  }
  return bytes.buffer;
}

function run(): void {
  let manifestUrl: string;
  try {
    manifestUrl = new URL(modelParam, document.baseURI).href;
  } catch {
    manifestUrl = modelParam;
  }

  render('loading');
  if (out) out.textContent = 'status: running\nphase: loading';

  const loadStart = performance.now();
  const manifest = parseManifest(syncText(manifestUrl));
  const base = dirname(manifestUrl);
  const weightsBuffer = syncBuffer(joinUrl(base, 'weights.bin'));
  const tokenizer = MiniTokenizer.fromJSON(syncText(joinUrl(base, 'tokenizer.json')));
  const weights = buildWeights(manifest, weightsBuffer, {});
  const model = new RuntimeModel(weights);
  const loadSec = (performance.now() - loadStart) / 1000;
  const summary = describePackage(manifest, weightsBuffer.byteLength);

  lines.push('model: ' + summary.modelKey);
  lines.push('bpp: ' + summary.bpp);
  lines.push('bytes: ' + summary.bytes);
  lines.push('backend: cpu');
  lines.push('prompt: ' + prompt);
  lines.push('max_tokens: ' + maxTokens);
  lines.push('load_sec: ' + loadSec.toFixed(2));
  render('running');

  const tokens: { text: string; id: number }[] = [];
  // yieldToEventLoop:false -> 生成循环同步跑完，不产生宏任务。
  void generate(
    model,
    tokenizer,
    {
      messages: [{ role: 'user', content: prompt }],
      context: '',
      params: {
        maxTokens,
        temperature: 0, // 贪心
        topP: 1,
        repetitionPenalty: 1,
        noRepeatNgram: 0,
      },
    },
    {
      onToken: (id, text) => tokens.push({ id, text }),
      yieldToEventLoop: false,
    },
  )
    .then((stats) => {
      lines.push('generated: ' + tokens.length);
      lines.push('ids: ' + tokens.map((t) => t.id).join(','));
      lines.push('text: ' + tokens.map((t) => t.text).join(''));
      lines.push('stats: ' + JSON.stringify(stats));
      lines.push('elapsed_sec: ' + ((performance.now() - startedAt) / 1000).toFixed(2));
      finish('done', 'E2E-DONE', {
        model: summary.modelKey,
        ids: tokens.map((t) => t.id),
        text: tokens.map((t) => t.text).join(''),
      });
    })
    .catch((error: unknown) => {
      fail(error instanceof Error ? error.message : String(error));
    });
}

try {
  run();
} catch (error) {
  fail(error instanceof Error ? error.message : String(error));
}
