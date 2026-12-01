#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team

/**
 * Chrome DevTools Protocol E2E 驱动。
 *
 * 为什么不是 `--dump-dom --virtual-time-budget`：Chrome 的 virtual time 只等
 * 页面定时器；`tests/e2e.html` 的关键路径是 Worker 的 fetch(weights.bin)，
 * 页面 load 后就没有 pending timer，Chrome 会在 0.3s 就直接 dump（实测
 * 0.3s、phase download 0%）。因此本脚本用 CDP 轮询 title / DOM，真正等到
 * E2E-DONE；e2e-chrome.sh 仍用 `--headless=new` 启动 Chrome。
 *
 * 用法：
 *   node tests/e2e-cdp.mjs --port 9223 --mode e2e --url http://127.0.0.1:8011/tests/e2e.html
 *   node tests/e2e-cdp.mjs --port 9223 --mode index --url http://127.0.0.1:8011/
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const REF_PARITY = path.join(ROOT, 'ref', 'parity.json');

function parseArgs(argv) {
  const args = { port: 9223, mode: 'e2e', url: 'http://127.0.0.1:8011/tests/e2e.html', timeout: 180000, host: '127.0.0.1' };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i];
    if (key === '--port') args.port = Number(argv[++i]);
    else if (key === '--host') args.host = argv[++i];
    else if (key === '--mode') args.mode = argv[++i];
    else if (key === '--url') args.url = argv[++i];
    else if (key === '--timeout') args.timeout = Number(argv[++i]);
    else if (key === '--help' || key === '-h') {
      console.log('用法: node tests/e2e-cdp.mjs --port 9223 --mode e2e|index|bench --url URL [--timeout ms]');
      process.exit(0);
    } else throw new Error(`未知参数：${key}`);
  }
  return args;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function connect(port, host) {
  const endpoint = `http://${host}:${port}`;
  let targets = [];
  for (let attempt = 0; attempt < 100; attempt++) {
    try {
      targets = await (await fetch(`${endpoint}/json/list`)).json();
      if (Array.isArray(targets) && targets.some((item) => item.type === 'page')) break;
    } catch (error) {
      // Chrome 尚未就绪
    }
    await sleep(100);
  }
  const page = targets.find((item) => item.type === 'page');
  if (!page) throw new Error(`CDP 没有 page target（${endpoint}/json/list）`);
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  const pending = new Map();
  const errors = [];
  let nextId = 0;
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = () => reject(new Error('无法连接 CDP WebSocket'));
  });
  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.id) {
      const waiter = pending.get(message.id);
      if (!waiter) return;
      pending.delete(message.id);
      if (message.error) waiter.reject(new Error(JSON.stringify(message.error)));
      else waiter.resolve(message.result);
      return;
    }
    if (message.method === 'Runtime.exceptionThrown') {
      const details = message.params.exceptionDetails || {};
      errors.push(`exception: ${details.text || details.exception?.description || 'unknown'}`);
    } else if (message.method === 'Runtime.consoleAPICalled' && message.params.type === 'error') {
      errors.push(`console: ${message.params.args?.map((arg) => arg.value ?? arg.description).join(' ') || 'error'}`);
    } else if (message.method === 'Log.entryAdded' && message.params.entry.level === 'error') {
      const entry = message.params.entry;
      const url = entry.url || '';
      // 浏览器自动请求 /favicon.ico 的 404 不是页面资源错误。
      if (url.endsWith('/favicon.ico')) return;
      errors.push(`log: ${entry.text}${url ? ` (${url})` : ''}`);
    }
  };

  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = ++nextId;
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
      const timer = setTimeout(() => {
        if (pending.delete(id)) reject(new Error(`CDP ${method} 超时`));
      }, 30000);
      timer.unref?.();
    });

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Log.enable');
  return { ws, send, errors };
}

async function evaluate(send, expression) {
  const result = await send('Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise: true,
    userGesture: true,
  });
  if (result.exceptionDetails) {
    throw new Error(`页面表达式异常：${result.exceptionDetails.text || JSON.stringify(result.exceptionDetails)}`);
  }
  return result.result ? result.result.value : undefined;
}

async function poll(send, expression, done, timeoutMs, label) {
  const started = Date.now();
  let last = undefined;
  while (Date.now() - started < timeoutMs) {
    try {
      last = await evaluate(send, expression);
      if (done(last)) return last;
    } catch (error) {
      last = { error: String(error) };
    }
    await sleep(250);
  }
  throw new Error(`${label} 超时（${timeoutMs} ms）；最后状态：${JSON.stringify(last)}`);
}

async function runE2E(send, args) {
  const parity = JSON.parse(fs.readFileSync(REF_PARITY, 'utf8'));
  const expectedTokens = parity.prompts[0].tokens.slice(0, 8);
  const expectedIds = expectedTokens.join(',');
  await send('Page.navigate', { url: args.url });
  const state = await poll(
    send,
    `(() => {
      const out = document.getElementById('out');
      return {
        title: document.title,
        text: out ? out.textContent : '',
        e2e: window.__E2E__ || null,
        href: location.href,
      };
    })()`,
    (value) => value && (value.title === 'E2E-DONE' || value.title === 'E2E-FAIL'),
    args.timeout,
    'E2E title',
  );

  const text = state.text || '';
  const lines = Object.fromEntries(
    text.split('\n').map((line) => {
      const index = line.indexOf(': ');
      return index >= 0 ? [line.slice(0, index), line.slice(index + 2)] : [line, ''];
    }),
  );
  const ids = (lines.ids || '').trim();
  const generated = Number(lines.generated || 0);
  const stats = (() => {
    try { return JSON.parse(lines.stats || '{}'); } catch (error) { return {}; }
  })();
  const failures = [];
  if (state.title !== 'E2E-DONE') failures.push(`title=${state.title}`);
  if (lines.status !== 'done') failures.push(`status=${lines.status || 'missing'}`);
  if (generated !== 8) failures.push(`generated=${generated} (expect 8)`);
  if (ids !== expectedIds) failures.push(`ids=${ids || 'missing'} (expect ${expectedIds})`);
  return {
    mode: 'e2e',
    passed: failures.length === 0,
    failures,
    title: state.title,
    status: lines.status,
    generated,
    ids,
    expectedIds,
    text: lines.text || '',
    stats,
    load_sec: Number(lines.load_sec || 0),
    elapsed_sec: stats.totalSec ?? null,
    consoleErrors: [],
  };
}

async function runIndex(send, args) {
  await send('Page.navigate', { url: args.url });
  const state = await poll(
    send,
    `(() => ({
      title: document.title,
      ready: window.__MYLM__ ? window.__MYLM__.ready === true : null,
      info: window.__MYLM__ ? window.__MYLM__.info : null,
      status: (document.getElementById('status-text') || {}).textContent || '',
      memory: performance.memory ? {
        usedJSHeapSize: performance.memory.usedJSHeapSize,
        totalJSHeapSize: performance.memory.totalJSHeapSize,
        jsHeapSizeLimit: performance.memory.jsHeapSizeLimit,
      } : null,
    }))()`,
    (value) => value && value.ready === true,
    args.timeout,
    'index ready',
  );
  const failures = [];
  if (!state.ready) failures.push('window.__MYLM__.ready 不是 true');
  if (!/就绪/.test(state.status || '')) failures.push(`status=${state.status}`);
  if (!state.info || !state.info.modelKey) failures.push('ready.info 缺少 modelKey');
  return {
    mode: 'index',
    passed: failures.length === 0,
    failures,
    title: state.title,
    ready: state.ready,
    status: state.status,
    info: state.info,
    memory: state.memory,
    consoleErrors: [],
  };
}

function parseE2EState(state) {
  const text = state.text || '';
  const lines = {};
  for (const line of text.split('\n')) {
    const index = line.indexOf(': ');
    if (index >= 0) lines[line.slice(0, index)] = line.slice(index + 2);
  }
  let stats = {};
  try { stats = JSON.parse(lines.stats || '{}'); } catch (error) { stats = {}; }
  return { text, lines, stats };
}

async function runBench(send, args) {
  await send('Page.navigate', { url: args.url });
  const state = await poll(
    send,
    `(() => {
      const out = document.getElementById('out');
      return {
        title: document.title,
        text: out ? out.textContent : '',
        e2e: window.__E2E__ || null,
        memory: performance.memory ? {
          usedJSHeapSize: performance.memory.usedJSHeapSize,
          totalJSHeapSize: performance.memory.totalJSHeapSize,
          jsHeapSizeLimit: performance.memory.jsHeapSizeLimit,
        } : null,
      };
    })()`,
    (value) => value && (value.title === 'E2E-DONE' || value.title === 'E2E-FAIL'),
    args.timeout,
    'bench title',
  );
  const parsed = parseE2EState(state);
  const failures = [];
  if (state.title !== 'E2E-DONE') failures.push(`title=${state.title}`);
  if (parsed.lines.status !== 'done') failures.push(`status=${parsed.lines.status || 'missing'}`);
  if (!(Number(parsed.stats.promptTokens) > 0)) failures.push('stats.promptTokens 缺失');
  if (!(Number(parsed.stats.decodeTokPerSec) > 0)) failures.push('stats.decodeTokPerSec 缺失');
  return {
    mode: 'bench',
    passed: failures.length === 0,
    failures,
    title: state.title,
    status: parsed.lines.status,
    promptTokens: Number(parsed.stats.promptTokens || 0),
    generated: Number(parsed.stats.generated || 0),
    loadSec: Number(parsed.stats.loadSec || 0),
    prefillSec: Number(parsed.stats.prefillSec || 0),
    decodeTokPerSec: Number(parsed.stats.decodeTokPerSec || 0),
    totalSec: Number(parsed.stats.totalSec || 0),
    text: parsed.lines.text || '',
    memory: state.memory,
    consoleErrors: [],
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const { ws, send, errors } = await connect(args.port, args.host);
  let result;
  try {
    if (args.mode === 'index') result = await runIndex(send, args);
    else if (args.mode === 'bench') result = await runBench(send, args);
    else result = await runE2E(send, args);
  } finally {
    try { ws.close(); } catch (error) { /* ignore */ }
  }
  result.consoleErrors = errors;
  if (errors.length > 0) {
    result.failures.push(...errors.map((error) => `console/error: ${error}`));
    result.passed = false;
  }
  console.log(JSON.stringify(result, null, 2));
  process.exitCode = result.passed ? 0 : 1;
}

main().catch((error) => {
  console.error(`e2e-cdp 失败：${error && error.stack ? error.stack : String(error)}`);
  process.exitCode = 1;
});
