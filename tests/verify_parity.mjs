#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team

/**
 * 对拍 30.34m_moe 浏览器运行时与 ref/parity.json 的 3×16 步贪心夹具。
 *
 * 判定（docs/web_format.md §6/§8）：
 *   - 3 条提示的 16 步 argmax token 序列逐 token 完全一致；
 *   - 首 4 步 logits max-abs ≤ 0.05；
 *   - 首 4 步 top-8 交集 ≥ 7；
 *   - 输出每一步的 max-abs / top-8 交集误差曲线。
 *
 * 用法：
 *   node --experimental-strip-types tests/verify_parity.mjs
 *   node --experimental-strip-types tests/verify_parity.mjs --json /tmp/parity.json
 *
 * 只读 model/ 与 ref/；不修改 runtime。Node 24 直接执行 .ts（type stripping）。
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildWeights, decodeFloat16Array } from '../src/runtime/dequant.ts';
import { RuntimeModel } from '../src/runtime/model.ts';
import { Sampler } from '../src/runtime/sampler.ts';
import { makeTokenizer } from '../src/runtime/tokenizer.ts';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MODEL_DIR = path.join(ROOT, 'model', '30.34m_moe_modeb_2.5bpp');
const REF_DIR = path.join(ROOT, 'ref');
const MAX_ERR = 0.05;
const MIN_TOP8 = 7;

function parseArgs(argv) {
  const args = { model: MODEL_DIR, ref: REF_DIR, json: '' };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i];
    if (key === '--model') args.model = path.resolve(argv[++i]);
    else if (key === '--ref') args.ref = path.resolve(argv[++i]);
    else if (key === '--json') args.json = path.resolve(argv[++i]);
    else if (key === '--help' || key === '-h') {
      console.log('用法: node --experimental-strip-types tests/verify_parity.mjs [--model DIR] [--ref DIR] [--json FILE]');
      process.exit(0);
    } else {
      throw new Error(`未知参数：${key}`);
    }
  }
  return args;
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function topIndices(logits, k) {
  const ids = Array.from(logits, (_, i) => i);
  ids.sort((a, b) => (logits[b] - logits[a]) || (a - b));
  return ids.slice(0, k);
}

function fmt(value) {
  return Number.isFinite(value) ? value.toFixed(4) : String(value);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const parity = readJson(path.join(args.ref, 'parity.json'));
  const manifest = readJson(path.join(args.model, 'manifest.json'));
  const tokenizer = makeTokenizer(readJson(path.join(args.model, 'tokenizer.json')));
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(args.model, 'weights.bin')));

  const loadStarted = Date.now();
  const weights = buildWeights(manifest, weightsBytes);
  const loadMs = Date.now() - loadStarted;

  const logitsInfo = parity.logits;
  const logitsFile = path.join(args.ref, logitsInfo.file);
  const refLogits = decodeFloat16Array(
    new Uint8Array(fs.readFileSync(logitsFile)),
    0,
    logitsInfo.shape[0] * logitsInfo.shape[1] * logitsInfo.shape[2],
  );
  const vocab = logitsInfo.shape[2];
  if (vocab !== tokenizer.vocabSize) {
    throw new Error(`ref vocab=${vocab} 与 tokenizer vocab=${tokenizer.vocabSize} 不一致`);
  }

  console.log(`模型：${args.model}`);
  console.log(`权重：${weightsBytes.length.toLocaleString()} B；反量化 ${loadMs} ms；FP32 ${(weights.stats.f32Bytes / 1048576).toFixed(1)} MiB`);
  console.log(`夹具：${parity.prompts.length} prompts × ${parity.decode.max_steps} steps × ${vocab} vocab；dtype=${logitsInfo.dtype}`);
  console.log('');

  const prompts = [];
  let failed = false;

  for (let pi = 0; pi < parity.prompts.length; pi++) {
    const prompt = parity.prompts[pi];
    const expected = prompt.tokens;
    const steps = parity.decode.max_steps;
    const model = new RuntimeModel(weights);
    const promptIds = prompt.prompt_ids;
    const encoded = tokenizer.encodePrompt(prompt.question, prompt.context ?? '');
    const promptOk = encoded.length === promptIds.length && encoded.every((v, i) => v === promptIds[i]);

    const started = Date.now();
    model.prefill(promptIds);
    const tokens = [];
    const curve = [];
    let tokenMismatch = -1;
    let first4Ok = true;

    for (let s = 0; s < steps; s++) {
      const logits = Float32Array.from(model.logits);
      const predicted = Sampler.argmax(logits);
      tokens.push(predicted);

      const base = (pi * steps + s) * vocab;
      let maxAbs = 0;
      for (let v = 0; v < vocab; v++) {
        const diff = Math.abs(logits[v] - refLogits[base + v]);
        if (diff > maxAbs) maxAbs = diff;
      }
      const top = topIndices(logits, 8);
      const refTop = prompt.steps[s].top8.map((item) => item.id);
      const refSet = new Set(refTop);
      const top8Hits = top.filter((id) => refSet.has(id)).length;
      const tokenOk = predicted === expected[s];
      if (!tokenOk && tokenMismatch < 0) tokenMismatch = s;
      if (s < 4 && (maxAbs > MAX_ERR || top8Hits < MIN_TOP8)) first4Ok = false;
      curve.push({ step: s, token: predicted, expected: expected[s], tokenOk, maxAbs, top8Hits });
      if (s < steps - 1) model.decode(predicted);
    }

    const exact = tokenMismatch < 0;
    const elapsed = Date.now() - started;
    if (!exact || !first4Ok || !promptOk) failed = true;
    prompts.push({
      index: pi,
      question: prompt.question,
      promptIds,
      promptOk,
      encoded,
      expected,
      tokens,
      exact,
      tokenMismatch,
      first4Ok,
      curve,
      elapsedMs: elapsed,
    });

    console.log(`[${pi}] ${JSON.stringify(prompt.question)}`);
    console.log(`  prompt ids: ${promptOk ? 'OK' : 'MISMATCH'} (${promptIds.length})`);
    console.log(`  greedy: ${exact ? 'EXACT' : `MISMATCH at step ${tokenMismatch}`} (${elapsed} ms)`);
    if (tokenMismatch >= 0) {
      console.log(`    got      ${tokens.slice(0, 8).join(', ')} ...`);
      console.log(`    expected ${expected.slice(0, 8).join(', ')} ...`);
    }
    console.log('  step  max-abs    top8  token  expected');
    for (const row of curve) {
      console.log(
        `  ${String(row.step).padStart(2)}   ${fmt(row.maxAbs).padStart(8)}  ${String(row.top8Hits).padStart(4)}  ` +
        `${String(row.token).padStart(5)}  ${String(row.expected).padStart(8)}${row.tokenOk ? '' : '  ✗'}`,
      );
    }
    console.log('');
  }

  const summary = {
    format: 'miniyuanyuan-web/verify-parity/1',
    createdAt: new Date().toISOString(),
    model: path.relative(ROOT, args.model),
    fixture: path.relative(ROOT, path.join(args.ref, 'parity.json')),
    weightsBytes: weightsBytes.length,
    dequantMs: loadMs,
    fp32MiB: weights.stats.f32Bytes / 1048576,
    thresholds: { first4MaxAbs: MAX_ERR, first4Top8: MIN_TOP8, allStepsExact: true },
    passed: !failed,
    prompts,
  };

  if (args.json) {
    fs.mkdirSync(path.dirname(args.json), { recursive: true });
    fs.writeFileSync(args.json, JSON.stringify(summary, null, 2) + '\n');
    console.log(`已写 JSON：${args.json}`);
  }

  console.log('结论：' + (failed ? 'FAIL（对拍未通过）' : 'PASS（3 条提示逐 token 一致，首 4 步误差达标）'));
  process.exitCode = failed ? 1 : 0;
}

main().catch((error) => {
  console.error(`verify_parity 失败：${error && error.stack ? error.stack : String(error)}`);
  process.exitCode = 1;
});
