#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team

/**
 * 用浏览器运行时计算 30 条留出集 val- 的 assistant-only CE 与 top-1，和
 * `ref/val_ce.json`（native，CE 2.918541）比较：
 *   - |CE_runtime - CE_ref| ≤ 0.01；
 *   - runtime top-1 与 native top-1 的差 ≤ 1pp。
 *
 * 口径与量化仓库 eval 一致：`labels != -100` 的位置，用 `logits[t-1]` 预测
 * `ids[t]`，即 shifted loss（assistant 文本 + assistant 的 `<sep>`）。
 *
 * 用法（先抽 30 行，再跑；没给 --rows 时自动抽取）：
 *   node --experimental-strip-types tests/verify_ce.mjs
 *   node --experimental-strip-types tests/verify_ce.mjs --json /tmp/ce.json
 *
 * native 基线由 `tests/native_ce.py` 生成（需要带 torch 的 venv）。只读 runtime，
 * 不修改 model/ 与 ref/。
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildWeights } from '../src/runtime/dequant.ts';
import { RuntimeModel } from '../src/runtime/model.ts';
import { Sampler } from '../src/runtime/sampler.ts';
import { makeTokenizer } from '../src/runtime/tokenizer.ts';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MODEL_DIR = path.join(ROOT, 'model', '30.34m_moe_modeb_2.5bpp');
const REF_DIR = path.join(ROOT, 'ref');
const DEFAULT_ROWS = path.join(os.tmpdir(), 'miniyuanyuan-web-val30.json');
const DEFAULT_NATIVE = path.join(os.tmpdir(), 'miniyuanyuan-web-native-ce.json');
const DEFAULT_NATIVE_PYTHON = path.join(ROOT, '..', 'MiniYuanYuan-Deploy', '.venv-native', 'bin', 'python');
const MAX_CE_DELTA = 0.01;
const MAX_TOP1_DELTA_PP = 1.0;

function parseArgs(argv) {
  const args = {
    model: MODEL_DIR,
    ref: REF_DIR,
    rows: DEFAULT_ROWS,
    native: DEFAULT_NATIVE,
    json: '',
    upstream: '',
    noNative: false,
    threads: '4',
  };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i];
    if (key === '--model') args.model = path.resolve(argv[++i]);
    else if (key === '--ref') args.ref = path.resolve(argv[++i]);
    else if (key === '--rows') args.rows = path.resolve(argv[++i]);
    else if (key === '--native') args.native = path.resolve(argv[++i]);
    else if (key === '--json') args.json = path.resolve(argv[++i]);
    else if (key === '--upstream') args.upstream = path.resolve(argv[++i]);
    else if (key === '--no-native') args.noNative = true;
    else if (key === '--threads') args.threads = argv[++i];
    else if (key === '--help' || key === '-h') {
      console.log('用法: node --experimental-strip-types tests/verify_ce.mjs [--rows FILE] [--native FILE] [--json FILE] [--no-native]');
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

function runPython(script, args, python) {
  const exe = python || process.env.NATIVE_PYTHON || (fs.existsSync(DEFAULT_NATIVE_PYTHON) ? DEFAULT_NATIVE_PYTHON : 'python3');
  execFileSync(exe, [path.join(ROOT, 'tests', script), ...args], {
    cwd: ROOT,
    stdio: 'inherit',
    env: { ...process.env, OMP_NUM_THREADS: process.env.OMP_NUM_THREADS ?? '4' },
  });
}

/** Python `MiniYuanYuanTokenizer.encode_row` 的等价实现。 */
function encodeRow(tokenizer, row) {
  const ids = [tokenizer.bosId];
  const labels = [-100];
  const context = typeof row.context === 'string' ? row.context : '';
  if (context) {
    ids.push(tokenizer.userId);
    labels.push(-100);
    const contextIds = tokenizer.encode(context);
    ids.push(...contextIds);
    labels.push(...contextIds.map(() => -100));
    ids.push(tokenizer.sepId);
    labels.push(-100);
  }

  let turns;
  if (row.type === 'text' && typeof row.text === 'string') {
    turns = [{ role: 'assistant', text: row.text }];
  } else {
    turns = Array.isArray(row.turns) ? row.turns : [];
  }
  for (const turn of turns) {
    if (!turn || typeof turn.text !== 'string') continue;
    const isAssistant = String(turn.role ?? '').toLowerCase() === 'assistant';
    const roleId = isAssistant ? tokenizer.assistantId : tokenizer.userId;
    ids.push(roleId);
    labels.push(-100);
    const textIds = tokenizer.encode(turn.text);
    ids.push(...textIds);
    labels.push(...textIds.map((id) => (isAssistant ? id : -100)));
    ids.push(tokenizer.sepId);
    labels.push(isAssistant ? tokenizer.sepId : -100);
  }
  ids.push(tokenizer.eosId);
  labels.push(tokenizer.eosId);

  const maxLen = 1088;
  if (ids.length > maxLen) {
    ids.length = maxLen;
    labels.length = maxLen;
  }
  return { ids, labels };
}

function logSumExp(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
  return max + Math.log(sum);
}

/** 用 KV cache 逐步前向，取每个 assistant 位置的 CE 与 top-1。 */
function evaluateSample(model, sample) {
  const { ids, labels } = sample;
  model.prefill([ids[0]]);
  let loss = 0;
  let tokens = 0;
  let correct = 0;
  for (let t = 1; t < ids.length; t++) {
    const target = ids[t];
    if (labels[t] !== -100) {
      const logits = model.logits;
      loss += logSumExp(logits) - logits[target];
      tokens += 1;
      if (Sampler.argmax(logits) === target) correct += 1;
    }
    if (t < ids.length - 1) model.decode(ids[t]);
  }
  return { loss, tokens, correct };
}

function fmt(value, digits = 4) {
  return Number.isFinite(value) ? value.toFixed(digits) : String(value);
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const ref = readJson(path.join(args.ref, 'val_ce.json'));
  const expectedRows = ref.rows || [];
  const manifest = readJson(path.join(args.model, 'manifest.json'));
  const tokenizer = makeTokenizer(readJson(path.join(args.model, 'tokenizer.json')));
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(args.model, 'weights.bin')));

  if (!fs.existsSync(args.rows)) {
    console.log(`未找到 ${args.rows}，从上游抽取 30 条 val- 原始行…`);
    const extractArgs = ['--ref', path.join(args.ref, 'val_ce.json'), '--out', args.rows];
    if (args.upstream) extractArgs.push('--upstream', args.upstream);
    runPython('extract_val_rows.py', extractArgs, 'python3');
  }
  const rawRows = readJson(args.rows).rows || [];
  if (rawRows.length !== expectedRows.length) {
    throw new Error(`val 行数 ${rawRows.length} != ref ${expectedRows.length}`);
  }

  let native = null;
  if (!args.noNative) {
    if (!fs.existsSync(args.native)) {
      console.log(`未找到 native 基线 ${args.native}，运行 native_ce.py…`);
      const nativeArgs = [
        '--rows', args.rows,
        '--out', args.native,
        '--threads', String(args.threads),
      ];
      runPython('native_ce.py', nativeArgs);
    }
    native = readJson(args.native);
    if (
      native.rows.length !== expectedRows.length ||
      native.rows.some((row, index) => row.id !== expectedRows[index].id)
    ) {
      throw new Error('native 基线与 ref/val_ce.json 的行 id 顺序不一致，请删除缓存重跑');
    }
  }

  console.log(`模型：${args.model}`);
  console.log(`权重：${weightsBytes.length.toLocaleString()} B`);
  console.log(`留出集：${rawRows.length} 行；ref CE=${fmt(ref.global.ce, 6)}；native top-1=${native ? fmt(native.global.top1_agreement * 100, 2) + '%' : 'N/A'}`);
  console.log('');

  const loadStarted = Date.now();
  const weights = buildWeights(manifest, weightsBytes);
  console.log(`反量化：${Date.now() - loadStarted} ms（FP32 ${(weights.stats.f32Bytes / 1048576).toFixed(1)} MiB）`);
  console.log('');

  const rows = [];
  let totalLoss = 0;
  let totalTokens = 0;
  let totalCorrect = 0;
  let tokenizerMismatch = 0;
  const started = Date.now();

  for (let i = 0; i < rawRows.length; i++) {
    const rec = rawRows[i];
    const expected = expectedRows[i];
    const sample = encodeRow(tokenizer, rec.row || {});
    const nTokens = sample.ids.length;
    const nLoss = sample.labels.filter((v) => v !== -100).length;
    if (nTokens !== expected.n_tokens || nLoss !== expected.n_loss_tokens) {
      tokenizerMismatch += 1;
      throw new Error(
        `[${i}] ${rec.id} tokenizer 口径不匹配：tokens ${nTokens}/${expected.n_tokens}，` +
        `loss ${nLoss}/${expected.n_loss_tokens}`,
      );
    }

    const model = new RuntimeModel(weights);
    const result = evaluateSample(model, sample);
    const ce = result.loss / result.tokens;
    totalLoss += result.loss;
    totalTokens += result.tokens;
    totalCorrect += result.correct;
    rows.push({
      index: i,
      id: rec.id,
      shard: rec.shard,
      n_tokens: nTokens,
      n_loss_tokens: result.tokens,
      loss_sum: result.loss,
      ce,
      top1_correct: result.correct,
      top1_accuracy: result.correct / result.tokens,
      ref_ce: expected.ce,
      ce_delta: ce - expected.ce,
    });
    console.log(
      `[${String(i).padStart(2)}] ${rec.id}  CE ${fmt(ce, 6)} (ref ${fmt(expected.ce, 6)}, Δ ${fmt(ce - expected.ce, 6)})  ` +
      `top1 ${fmt((result.correct / result.tokens) * 100, 2)}%`,
    );
  }

  const elapsed = (Date.now() - started) / 1000;
  const ce = totalLoss / totalTokens;
  const top1 = totalCorrect / totalTokens;
  const ceDelta = ce - ref.global.ce;
  const nativeTop1 = native ? native.global.top1_agreement : null;
  const top1DeltaPp = nativeTop1 === null ? null : (top1 - nativeTop1) * 100;
  const cePass = Math.abs(ceDelta) <= MAX_CE_DELTA;
  const top1Pass = top1DeltaPp === null ? null : Math.abs(top1DeltaPp) <= MAX_TOP1_DELTA_PP;
  const passed = cePass && (top1Pass !== false);

  console.log('');
  console.log('汇总：');
  console.log(`  rows=${rows.length} tokens=${totalTokens} tokenizerMismatch=${tokenizerMismatch}`);
  console.log(`  CE runtime=${fmt(ce, 6)}  ref=${fmt(ref.global.ce, 6)}  Δ=${fmt(ceDelta, 6)}  (阈值 ±${MAX_CE_DELTA})  ${cePass ? 'PASS' : 'FAIL'}`);
  if (nativeTop1 !== null) {
    console.log(`  top-1 runtime=${fmt(top1 * 100, 2)}%  native=${fmt(nativeTop1 * 100, 2)}%  Δ=${fmt(top1DeltaPp, 2)}pp  (阈值 ±${MAX_TOP1_DELTA_PP}pp)  ${top1Pass ? 'PASS' : 'FAIL'}`);
  } else {
    console.log('  top-1：未提供 native 基线（--no-native），跳过 |Δ|≤1pp 判定');
  }
  console.log(`  elapsed=${elapsed.toFixed(1)} s`);
  console.log('结论：' + (passed ? 'PASS' : 'FAIL'));

  const report = {
    format: 'miniyuanyuan-web/verify-ce/1',
    createdAt: new Date().toISOString(),
    model: path.relative(ROOT, args.model),
    fixture: path.relative(ROOT, path.join(args.ref, 'val_ce.json')),
    rowsFile: args.rows,
    nativeFile: native ? args.native : null,
    thresholds: { ceAbs: MAX_CE_DELTA, top1DeltaPp: MAX_TOP1_DELTA_PP },
    passed,
    global: {
      rows: rows.length,
      tokens: totalTokens,
      loss_sum: totalLoss,
      ce,
      ref_ce: ref.global.ce,
      ce_delta: ceDelta,
      top1_accuracy: top1,
      native_top1_accuracy: nativeTop1,
      top1_delta_pp: top1DeltaPp,
      elapsed_sec: elapsed,
    },
    rows,
  };
  if (args.json) {
    fs.mkdirSync(path.dirname(args.json), { recursive: true });
    fs.writeFileSync(args.json, JSON.stringify(report, null, 2) + '\n');
    console.log(`已写 JSON：${args.json}`);
  }
  process.exitCode = passed ? 0 : 1;
}

try {
  main();
} catch (error) {
  console.error(`verify_ce 失败：${error && error.stack ? error.stack : String(error)}`);
  process.exitCode = 1;
}
