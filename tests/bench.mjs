#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team

/**
 * Node 24 CPU 性能基准：冷加载、预填 100 token、解码 tok/s、常驻内存。
 *
 * 目标（docs/web_format.md §8）：冷加载 ≤8s；预填 100 token ≤15s；解码 ≥8 tok/s；
 * 内存 ≤512MB。实测值为本机 Node 24 + 真实 30.34m_moe 包。
 *
 * 用法：
 *   node --experimental-strip-types tests/bench.mjs
 *   node --expose-gc --experimental-strip-types tests/bench.mjs --json /tmp/bench-node.json
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildWeights } from '../src/runtime/dequant.ts';
import { RuntimeModel } from '../src/runtime/model.ts';
import { Sampler } from '../src/runtime/sampler.ts';
import { makeTokenizer } from '../src/runtime/tokenizer.ts';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MODEL_DIR = path.join(ROOT, 'model', '30.34m_moe_modeb_2.5bpp');
const TARGETS = { coldLoadSec: 8, prefill100Sec: 15, decodeTokPerSec: 8, memoryMB: 512 };

function parseArgs(argv) {
  const args = { model: MODEL_DIR, json: '' };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--model') args.model = path.resolve(argv[++i]);
    else if (argv[i] === '--json') args.json = path.resolve(argv[++i]);
    else if (argv[i] === '--help' || argv[i] === '-h') {
      console.log('用法: node --experimental-strip-types tests/bench.mjs [--model DIR] [--json FILE]');
      process.exit(0);
    } else throw new Error(`未知参数：${argv[i]}`);
  }
  return args;
}

function now() {
  return performance.now();
}

function memMB() {
  const memory = process.memoryUsage();
  return {
    rssMB: memory.rss / 1048576,
    heapUsedMB: memory.heapUsed / 1048576,
    heapTotalMB: memory.heapTotal / 1048576,
    arrayBuffersMB: memory.arrayBuffers / 1048576,
  };
}

function makeHundredTokenPrompt(tokenizer) {
  // 96 个普通 token + <bos>/<user>/<sep>/<assistant> = 100。
  const content = tokenizer.encode('你好'.repeat(80)).slice(0, 96);
  if (content.length < 96) throw new Error('无法构造 96 个普通 token');
  return [tokenizer.bosId, tokenizer.userId, ...content, tokenizer.sepId, tokenizer.assistantId];
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  if (typeof globalThis.gc === 'function') globalThis.gc();
  const baseline = memMB();

  const tRead0 = now();
  const manifest = JSON.parse(fs.readFileSync(path.join(args.model, 'manifest.json'), 'utf8'));
  const tokenizer = makeTokenizer(JSON.parse(fs.readFileSync(path.join(args.model, 'tokenizer.json'), 'utf8')));
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(args.model, 'weights.bin')));
  const readMs = now() - tRead0;

  const tDequant0 = now();
  const weights = buildWeights(manifest, weightsBytes);
  const dequantMs = now() - tDequant0;

  const tInit0 = now();
  const model = new RuntimeModel(weights);
  const initMs = now() - tInit0;

  const tWarm0 = now();
  model.prefill([tokenizer.bosId]);
  model.decode(tokenizer.bosId);
  const warmupMs = now() - tWarm0;
  const coldLoadSec = (readMs + dequantMs + initMs + warmupMs) / 1000;

  const promptIds = makeHundredTokenPrompt(tokenizer);
  let progressCalls = 0;
  const tPrefill0 = now();
  model.prefill(promptIds, { onProgress: () => { progressCalls += 1; } });
  const prefillSec = (now() - tPrefill0) / 1000;

  const tDecode0 = now();
  let generated = 0;
  for (let i = 0; i < 32; i++) {
    const token = Sampler.argmax(model.logits);
    generated += 1;
    if (i < 31) model.decode(token);
  }
  const decodeSec = (now() - tDecode0) / 1000;
  const decodeTokPerSec = generated / Math.max(decodeSec, 1e-9);

  if (typeof globalThis.gc === 'function') globalThis.gc();
  const memory = memMB();
  const passed = {
    coldLoad: coldLoadSec <= TARGETS.coldLoadSec,
    prefill100: prefillSec <= TARGETS.prefill100Sec,
    decode: decodeTokPerSec >= TARGETS.decodeTokPerSec,
    memory: memory.rssMB <= TARGETS.memoryMB,
  };

  const report = {
    format: 'miniyuanyuan-web/bench-node/1',
    model: path.relative(ROOT, args.model),
    node: process.version,
    weightsBytes: weightsBytes.length,
    targets: TARGETS,
    cold: {
      readMs,
      dequantMs,
      initMs,
      warmupMs,
      totalSec: coldLoadSec,
      passed: passed.coldLoad,
    },
    prefill: {
      tokens: promptIds.length,
      progressCalls,
      sec: prefillSec,
      passed: passed.prefill100,
    },
    decode: {
      tokens: generated,
      sec: decodeSec,
      tokPerSec: decodeTokPerSec,
      passed: passed.decode,
    },
    memory: {
      baseline,
      after: memory,
      targetMB: TARGETS.memoryMB,
      passed: passed.memory,
      note: 'process.memoryUsage().rss；包含 Node/V8 基线，权重 FP32 121.4 MiB',
    },
    allPassed: Object.values(passed).every(Boolean),
  };

  console.log(`Node ${process.version} · ${args.model}`);
  console.log(`冷加载：${coldLoadSec.toFixed(3)} s（read ${readMs.toFixed(0)} ms + dequant ${dequantMs.toFixed(0)} ms + init ${initMs.toFixed(1)} ms + warmup ${warmupMs.toFixed(1)} ms）  ${passed.coldLoad ? 'PASS' : 'FAIL'} (≤${TARGETS.coldLoadSec}s)`);
  console.log(`预填：${promptIds.length} token / ${prefillSec.toFixed(3)} s（progress ${progressCalls} 次）  ${passed.prefill100 ? 'PASS' : 'FAIL'} (≤${TARGETS.prefill100Sec}s)`);
  console.log(`解码：${decodeTokPerSec.toFixed(2)} tok/s（${generated} token / ${decodeSec.toFixed(3)} s）  ${passed.decode ? 'PASS' : 'FAIL'} (≥${TARGETS.decodeTokPerSec})`);
  console.log(`内存：RSS ${memory.rssMB.toFixed(1)} MB（heap ${memory.heapUsedMB.toFixed(1)} MB, arrayBuffers ${memory.arrayBuffersMB.toFixed(1)} MB）  ${passed.memory ? 'PASS' : 'FAIL'} (≤${TARGETS.memoryMB} MB)`);
  console.log('结论：' + (report.allPassed ? 'PASS' : 'FAIL'));

  if (args.json) {
    fs.mkdirSync(path.dirname(args.json), { recursive: true });
    fs.writeFileSync(args.json, JSON.stringify(report, null, 2) + '\n');
    console.log(`已写 JSON：${args.json}`);
  }
  process.exitCode = report.allPassed ? 0 : 1;
}

try {
  main();
} catch (error) {
  console.error(`bench 失败：${error && error.stack ? error.stack : String(error)}`);
  process.exitCode = 1;
}
