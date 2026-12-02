// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
/*
 * MiniYuanYuan Web 对话前端 —— 纯静态、零依赖、ES module。
 *
 * 与 docs/web_format.md §7 的 Worker 协议对接：
 *   主线程 → worker  {"type":"init","manifestUrl":...,"dtype":"f32"}
 *                    {"type":"generate","messages":[...],"context":"","params":{...}}
 *                    {"type":"abort"}
 *   worker → 主线程  progress / ready / token / done / error
 *
 * ?mock=1     使用内置假引擎 web/dist/worker-mock.js（无模型可演示）
 * ?model=URL  覆盖模型 manifest 地址（默认 ./model/30.34m_moe_modeb_2.5bpp/manifest.json）
 *
 * 页面只请求同源静态资源，不调用任何后端 API。
 */

const DEFAULT_MANIFEST = './model/30.34m_moe_modeb_2.5bpp/manifest.json';
const STORAGE = {
  params: 'mylm.web.params.v2',
  system: 'mylm.web.system.v1',
};
const DEFAULTS = {
  temperature: 0.7,
  topP: 0.9,
  maxTokens: 128,
  contextTurns: 4,
};
// §7 协议里的其余采样参数，UI 暂不暴露，使用协议示例的默认值。
const SAMPLING_DEFAULTS = { repetitionPenalty: 1.08, noRepeatNgram: 4 };
const INIT_TIMEOUT_MS = 180000;
const NEAR_BOTTOM_PX = 72;

const COPY_ICON =
  '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" focusable="false">' +
  '<rect x="5.2" y="5.2" width="7.8" height="8.6" rx="1.6" fill="none" stroke="currentColor" stroke-width="1.3"/>' +
  '<path d="M10.8 3.2V2.8a1.3 1.3 0 0 0-1.3-1.3H3.2A1.3 1.3 0 0 0 1.9 2.8v7.9a1.3 1.3 0 0 0 1.3 1.3h.4" ' +
  'fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg>';

const el = {};
const state = {
  worker: null,
  ready: false,
  info: null,
  isMock: false,
  manifestUrl: DEFAULT_MANIFEST,
  initTimer: 0,
  messages: [],
  params: null,
  systemPrompt: '',
  streaming: null,
  turnSeq: 0,
  lastTurn: null,
  busy: false,
  composing: false,
  stick: true,
  bannerId: null,
};

/* ------------------------------------------------------------------ */
/* 小工具                                                              */
/* ------------------------------------------------------------------ */

function $(id) {
  return document.getElementById(id);
}

function loadJSON(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch (error) {
    return fallback;
  }
}

function saveJSON(key, value) {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch (error) {
    /* 隐私模式忽略 */
  }
}

function clampNum(value, min, max, fallback) {
  const n = typeof value === 'number' ? value : parseFloat(value);
  if (!isFinite(n)) {
    return fallback;
  }
  return Math.min(max, Math.max(min, n));
}

function round(n, digits) {
  const f = Math.pow(10, digits);
  return Math.round(n * f) / f;
}

function formatBytes(bytes) {
  const n = Number(bytes);
  if (!isFinite(n) || n <= 0) {
    return '—';
  }
  if (n >= 1e6) {
    return (n / 1e6).toFixed(1) + ' MB';
  }
  if (n >= 1000) {
    return (n / 1000).toFixed(1) + ' KB';
  }
  return Math.round(n) + ' B';
}

function describeError(error) {
  if (error && typeof error.message === 'string' && error.message) {
    return error.message;
  }
  return String(error);
}

/* ------------------------------------------------------------------ */
/* 横幅 / 状态条 / 进度                                                */
/* ------------------------------------------------------------------ */

function showBanner(id, text, action, kind) {
  state.bannerId = id;
  el.banner.hidden = false;
  el.banner.dataset.kind = kind || 'error';
  el.bannerText.textContent = text;
  if (action) {
    el.bannerAction.hidden = false;
    el.bannerAction.textContent = action.label;
    el.bannerAction.onclick = action.action;
  } else {
    el.bannerAction.hidden = true;
    el.bannerAction.onclick = null;
  }
}

function hideBanner(id) {
  if (id && state.bannerId !== id) {
    return;
  }
  state.bannerId = null;
  el.banner.hidden = true;
}

function setStatus(kind, text) {
  el.statusDot.dataset.state = kind;
  el.statusText.textContent = text;
}

function setProgress(percent) {
  el.progress.hidden = false;
  el.progressFill.style.width = Math.max(0, Math.min(100, percent)) + '%';
}

function hideProgress() {
  el.progress.hidden = true;
  el.progressFill.style.width = '0%';
}

function renderModelInfo(info) {
  if (el.modelinfo) {
    el.modelinfo.dataset.ready = info ? 'true' : 'false';
  }
  if (!info) {
    el.infoModel.textContent = '—';
    el.infoBpp.textContent = '—';
    el.infoBytes.textContent = '—';
    el.infoVocab.textContent = '—';
    el.infoBackend.textContent = '—';
    return;
  }
  el.infoModel.textContent = info.modelKey || '—';
  el.infoBpp.textContent = typeof info.bpp === 'number' ? info.bpp.toFixed(3) + ' bpp' : '—';
  el.infoBytes.textContent = formatBytes(info.bytes);
  el.infoVocab.textContent = typeof info.tokens === 'number' ? info.tokens.toLocaleString() : '—';
  el.infoBackend.textContent = info.backend || '—';
}

/* ------------------------------------------------------------------ */
/* Worker 生命周期与协议                                                */
/* ------------------------------------------------------------------ */

function createWorker() {
  if (state.worker) {
    try {
      state.worker.terminate();
    } catch (error) {
      /* 已终止 */
    }
    state.worker = null;
  }
  state.ready = false;
  state.info = null;
  clearTimeout(state.initTimer);
  renderModelInfo(null);
  el.send.disabled = true;

  const workerPath = state.isMock ? './dist/worker-mock.js' : './dist/worker.js';
  const workerUrl = new URL(workerPath, import.meta.url);

  let worker;
  try {
    worker = new Worker(workerUrl, { type: 'module' });
  } catch (error) {
    setStatus('error', 'Worker 创建失败');
    showBanner(
      'init',
      '无法创建 Worker：' + describeError(error) +
        '。请确认已运行 scripts/build.sh，并通过 http:// 访问（file:// 不支持 module worker）。',
      null,
    );
    return;
  }

  state.worker = worker;
  worker.onmessage = onWorkerMessage;
  worker.onerror = (event) => {
    hideProgress();
    setStatus('error', 'Worker 加载失败');
    showBanner(
      'init',
      'Worker 加载失败：' + (event.message || '未知错误') +
        '。请先运行 scripts/build.sh 生成 web/dist/worker.js。',
      { label: '重试', action: reloadModel },
    );
  };

  setStatus('loading', '正在启动推理 Worker…');
  worker.postMessage({ type: 'init', manifestUrl: state.manifestUrl, dtype: 'f32' });

  state.initTimer = window.setTimeout(() => {
    if (state.ready) {
      return;
    }
    hideProgress();
    setStatus('error', '加载超时');
    showBanner(
      'init',
      '模型加载超过 ' + Math.round(INIT_TIMEOUT_MS / 1000) + ' 秒仍未就绪：' +
        '请检查 model/ 是否已导出、网络是否正常，或改用 ?mock=1 演示。',
      { label: '重试', action: reloadModel },
    );
  }, INIT_TIMEOUT_MS);
}

function onWorkerMessage(event) {
  const message = event.data;
  if (!message || typeof message.type !== 'string') {
    return;
  }
  switch (message.type) {
    case 'progress':
      handleProgress(message);
      break;
    case 'ready':
      handleReady(message);
      break;
    case 'token':
      handleToken(message);
      break;
    case 'done':
      handleDone(message);
      break;
    case 'error':
      handleError(message);
      break;
    default:
      break;
  }
}

function handleProgress(message) {
  const loaded = Number(message.loaded) || 0;
  const total = Number(message.total) || 0;
  const percent = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0;
  const phase = message.phase;

  if (phase === 'download') {
    if (total < 1024) {
      return; // runtime 先发一条 total=层数 的占位进度，忽略
    }
    setStatus('loading', '下载模型 ' + formatBytes(loaded) + ' / ' + formatBytes(total) + '（' + percent + '%）');
    setProgress(percent);
  } else if (phase === 'dequant') {
    setStatus('loading', '反量化权重 ' + loaded + ' / ' + total + '（' + percent + '%）');
    setProgress(percent);
  } else if (phase === 'prefill') {
    if (total > 0 && loaded >= total) {
      setStatus('loading', '预填完成（' + total + ' token），开始生成…');
      setProgress(100);
    } else {
      setStatus('loading', '预填提示 ' + loaded + ' / ' + total + '（' + percent + '%）');
      setProgress(percent);
    }
  } else if (phase === 'ready') {
    setStatus('loading', '预热模型…');
    setProgress(100);
  }
}

function handleReady(message) {
  clearTimeout(state.initTimer);
  state.ready = true;
  state.info = message.info || {};
  hideProgress();
  hideBanner('init');
  renderModelInfo(state.info);
  setStatus('ok', '就绪 · ' + (state.info.backend || 'cpu'));

  el.chipBackend.hidden = !state.isMock;
  el.chipBackend.classList.toggle('is-mock', state.isMock);
  el.chipBackend.textContent = state.isMock ? '离线演示（mock）' : '';
  el.chipBackend.title = state.isMock ? '?mock=1：没有加载真实模型，仅演示交互流程' : '';

  el.send.disabled = false;
  el.input.focus();
}

function handleToken(message) {
  const turn = state.streaming;
  if (!turn || turn.stopping || typeof message.text !== 'string' || !message.text) {
    return;
  }
  turn.acc += message.text;
  if (turn.raf) {
    return;
  }
  turn.raf = window.requestAnimationFrame(() => {
    turn.raf = 0;
    turn.content.textContent = turn.acc;
    maybeScroll();
  });
}

function handleDone(message) {
  const turn = state.streaming;
  if (!turn) {
    return;
  }
  const stats = message.stats || null;
  const stopped = turn.stopping === true || Boolean(stats && stats.aborted === true);
  finalizeTurn(stopped ? 'stopped' : 'done', stats, '');
}

function handleError(message) {
  const text = message && message.message ? String(message.message) : '未知错误';

  if (!state.ready) {
    clearTimeout(state.initTimer);
    hideProgress();
    setStatus('error', '模型加载失败');
    const mockable = /未交付|尚未就绪|runtime/i.test(text);
    const detail = /^fetch /.test(text)
      ? '模型加载失败：' + text + '。请确认 model/ 已导出（tools/export_web_model.py），或用 ?model= 指定正确的 manifest 地址。'
      : text;
    showBanner(
      'init',
      detail,
      mockable
        ? { label: '用 mock 演示', action: () => { window.location.search = '?mock=1'; } }
        : { label: '重试', action: reloadModel },
    );
    return;
  }

  if (state.streaming) {
    finalizeTurn('error', null, text);
  } else {
    showBanner('chat', '生成失败：' + text, { label: '重试这一轮', action: retryLastTurn });
  }
}

function reloadModel() {
  hideBanner();
  clearTimeout(state.initTimer);
  if (state.streaming) {
    try {
      state.worker.postMessage({ type: 'abort' });
    } catch (error) {
      /* 已结束 */
    }
    state.streaming = null;
  }
  state.turnSeq++;
  state.lastTurn = null;
  state.ready = false;
  setBusy(false);
  setStatus('loading', '正在重新加载模型…');
  hideProgress();
  createWorker();
}

/* ------------------------------------------------------------------ */
/* 参数面板                                                            */
/* ------------------------------------------------------------------ */

function readParams() {
  const saved = loadJSON(STORAGE.params, null) || {};
  return {
    temperature: round(clampNum(saved.temperature, 0, 2, DEFAULTS.temperature), 2),
    topP: round(clampNum(saved.topP, 0.05, 1, DEFAULTS.topP), 2),
    maxTokens: Math.round(clampNum(saved.maxTokens, 1, 512, DEFAULTS.maxTokens)),
    contextTurns: Math.round(clampNum(saved.contextTurns, 1, 20, DEFAULTS.contextTurns)),
  };
}

function readSystemPrompt() {
  try {
    const raw = window.localStorage.getItem(STORAGE.system);
    return raw ? JSON.parse(raw) : '';
  } catch (error) {
    return '';
  }
}

function applyParamsToUI() {
  const p = state.params;
  el.tempRange.value = String(p.temperature);
  el.toppRange.value = String(p.topP);
  el.maxtokInput.value = String(p.maxTokens);
  el.ctxInput.value = String(p.contextTurns);
  el.systemInput.value = state.systemPrompt;
  renderParamLabels();
}

function renderParamLabels() {
  const p = state.params;
  el.tempVal.textContent = p.temperature.toFixed(1);
  el.toppVal.textContent = p.topP.toFixed(2);
  el.maxtokVal.textContent = String(p.maxTokens);
  el.ctxVal.textContent = String(p.contextTurns);
  el.tempRange.setAttribute('aria-valuetext', p.temperature.toFixed(1));
  el.toppRange.setAttribute('aria-valuetext', p.topP.toFixed(2));
  el.maxtokInput.setAttribute('aria-valuetext', String(p.maxTokens));
  el.ctxInput.setAttribute('aria-valuetext', String(p.contextTurns));
  el.paramsSummary.textContent =
    'T ' + p.temperature.toFixed(1) +
    ' · p ' + p.topP.toFixed(2) +
    ' · ' + p.maxTokens +
    ' · ctx ' + p.contextTurns;
}

let paramsStatusTimer = 0;

function flashParamsStatus(text, ms) {
  el.paramsStatus.textContent = text;
  clearTimeout(paramsStatusTimer);
  paramsStatusTimer = window.setTimeout(() => {
    el.paramsStatus.textContent = '';
  }, ms || 1200);
}

function onParamInput() {
  const p = state.params;
  p.temperature = round(clampNum(parseFloat(el.tempRange.value), 0, 2, DEFAULTS.temperature), 2);
  p.topP = round(clampNum(parseFloat(el.toppRange.value), 0.05, 1, DEFAULTS.topP), 2);
  p.maxTokens = Math.round(clampNum(parseInt(el.maxtokInput.value, 10), 1, 512, DEFAULTS.maxTokens));
  p.contextTurns = Math.round(clampNum(parseInt(el.ctxInput.value, 10), 1, 20, DEFAULTS.contextTurns));
  el.maxtokInput.value = String(p.maxTokens);
  el.ctxInput.value = String(p.contextTurns);
  saveJSON(STORAGE.params, p);
  renderParamLabels();
  flashParamsStatus('已保存');
}

function onSystemInput() {
  state.systemPrompt = el.systemInput.value;
  try {
    window.localStorage.setItem(STORAGE.system, JSON.stringify(state.systemPrompt));
  } catch (error) {
    /* 忽略 */
  }
  flashParamsStatus('已保存');
}

function resetParams() {
  state.params = {
    temperature: DEFAULTS.temperature,
    topP: DEFAULTS.topP,
    maxTokens: DEFAULTS.maxTokens,
    contextTurns: DEFAULTS.contextTurns,
  };
  state.systemPrompt = '';
  saveJSON(STORAGE.params, state.params);
  try {
    window.localStorage.setItem(STORAGE.system, JSON.stringify(''));
  } catch (error) {
    /* 忽略 */
  }
  applyParamsToUI();
  flashParamsStatus('已重置为默认值', 1800);
}

function buildParams() {
  return {
    maxTokens: state.params.maxTokens,
    temperature: state.params.temperature,
    topP: state.params.topP,
    repetitionPenalty: SAMPLING_DEFAULTS.repetitionPenalty,
    noRepeatNgram: SAMPLING_DEFAULTS.noRepeatNgram,
  };
}

function buildMessages() {
  const turns = state.params.contextTurns;
  const history = state.messages.slice(-turns * 2);
  const messages = history.map((m) => ({ role: m.role, content: m.content }));
  if (state.systemPrompt.trim()) {
    messages.unshift({ role: 'system', content: state.systemPrompt.trim() });
  }
  return messages;
}

/* ------------------------------------------------------------------ */
/* 消息渲染                                                            */
/* ------------------------------------------------------------------ */

function appendMessage(role, text) {
  const wrap = document.createElement('article');
  wrap.className = 'msg ' + role;
  wrap.setAttribute('aria-label', role === 'user' ? '我的消息' : '助手消息');

  const head = document.createElement('div');
  head.className = 'msg-head';
  head.textContent = role === 'user' ? '我' : '助手';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  const content = document.createElement('div');
  content.className = 'bubble-text';
  content.textContent = text || '';
  bubble.appendChild(content);

  const foot = document.createElement('div');
  foot.className = 'msg-foot';

  const actions = document.createElement('div');
  actions.className = 'msg-actions';
  const copyBtn = document.createElement('button');
  copyBtn.type = 'button';
  copyBtn.className = 'icon-btn';
  copyBtn.innerHTML = COPY_ICON;
  copyBtn.title = '复制这条消息';
  copyBtn.setAttribute('aria-label', '复制这条消息');
  copyBtn.addEventListener('click', () => {
    copyText(content.textContent || '', copyBtn);
  });
  actions.appendChild(copyBtn);
  foot.appendChild(actions);

  wrap.appendChild(head);
  wrap.appendChild(bubble);
  wrap.appendChild(foot);
  el.log.appendChild(wrap);

  el.empty.hidden = true;
  return { el: wrap, content, foot };
}

function copyText(text, button) {
  const ok = () => flash(button, '✓');
  const fail = () => flash(button, '×');

  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(ok, () => {
      if (legacyCopy(text)) {
        ok();
      } else {
        fail();
      }
    });
  } else if (legacyCopy(text)) {
    ok();
  } else {
    fail();
  }
}

function legacyCopy(text) {
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.top = '-1000px';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch (error) {
    ok = false;
  }
  document.body.removeChild(ta);
  return ok;
}

function flash(button, glyph) {
  const original = button.innerHTML;
  button.innerHTML = '<span class="flash-glyph" aria-hidden="true">' + glyph + '</span>';
  button.disabled = true;
  setTimeout(() => {
    button.innerHTML = original;
    button.disabled = false;
  }, 1100);
}

function showStats(foot, stats) {
  if (!stats) {
    return;
  }
  const parts = [];
  if (typeof stats.generated === 'number') {
    parts.push('生成 ' + stats.generated + ' tokens');
  }
  if (typeof stats.decodeTokPerSec === 'number' && stats.decodeTokPerSec > 0) {
    parts.push(Number(stats.decodeTokPerSec).toFixed(1) + ' tok/s');
  }
  if (typeof stats.promptTokens === 'number') {
    parts.push('提示 ' + stats.promptTokens + ' tokens');
  }
  if (typeof stats.prefillSec === 'number' && stats.prefillSec > 0) {
    parts.push('预填 ' + Number(stats.prefillSec).toFixed(2) + ' s');
  }
  if (stats.aborted === true) {
    parts.push('已中断');
  }
  if (!parts.length) {
    return;
  }
  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  meta.textContent = parts.join(' · ');
  foot.insertBefore(meta, foot.firstChild);
}

function updateStatsChips(stats) {
  if (!stats) {
    return;
  }
  if (typeof stats.decodeTokPerSec === 'number') {
    el.chipTps.hidden = false;
    el.chipTps.textContent = Number(stats.decodeTokPerSec).toFixed(1) + ' tok/s';
  }
  if (typeof stats.promptTokens === 'number') {
    el.chipPrompt.hidden = false;
    el.chipPrompt.textContent = '提示 ' + stats.promptTokens + ' tokens';
  }
}

/* ------------------------------------------------------------------ */
/* 滚动                                                                */
/* ------------------------------------------------------------------ */

function maybeScroll() {
  if (!state.stick) {
    return;
  }
  el.log.scrollTop = el.log.scrollHeight;
}

function onLogScroll() {
  const gap = el.log.scrollHeight - el.log.scrollTop - el.log.clientHeight;
  const nearBottom = gap < NEAR_BOTTOM_PX;
  state.stick = nearBottom;
  el.jump.hidden = nearBottom;
}

function jumpToBottom() {
  state.stick = true;
  el.jump.hidden = true;
  el.log.scrollTop = el.log.scrollHeight;
}

/* ------------------------------------------------------------------ */
/* 输入区                                                              */
/* ------------------------------------------------------------------ */

function autosize() {
  el.input.style.height = 'auto';
  const height = Math.min(el.input.scrollHeight, 200);
  el.input.style.height = height + 'px';
}

function updateCharCount() {
  const len = el.input.value.length;
  el.charCount.textContent = len ? len + ' 字' : '';
}

function setBusy(busy) {
  state.busy = busy;
  el.send.hidden = busy;
  el.stop.hidden = !busy;
  el.input.setAttribute('aria-busy', busy ? 'true' : 'false');
  el.log.setAttribute('aria-busy', busy ? 'true' : 'false');
  el.composerHint.textContent = busy
    ? '正在生成…（可点击「停止」中断）'
    : 'Enter 发送 · Shift+Enter 换行';
}

/* ------------------------------------------------------------------ */
/* 生成                                                                */
/* ------------------------------------------------------------------ */

function sendMessage() {
  if (state.busy) {
    return;
  }
  if (!state.ready) {
    showBanner('init', '模型尚未就绪，请等待加载完成后再发送。', null, 'warn');
    return;
  }
  const text = el.input.value.trim();
  if (!text) {
    el.input.focus();
    return;
  }

  hideBanner('chat');
  const historyLen = state.messages.length;
  state.messages.push({ role: 'user', content: text });

  const userMsg = appendMessage('user', text);
  const assistant = appendMessage('assistant', '');
  assistant.el.classList.add('streaming');

  el.input.value = '';
  autosize();
  updateCharCount();
  state.stick = true;
  jumpToBottom();

  const turnId = ++state.turnSeq;
  const turn = {
    turnId,
    acc: '',
    raf: 0,
    content: assistant.content,
    el: assistant.el,
    foot: assistant.foot,
    lastTurn: {
      turnId,
      historyLen,
      text,
      userEl: userMsg.el,
      assistantEl: assistant.el,
    },
  };
  state.streaming = turn;
  state.lastTurn = null;
  setBusy(true);

  state.worker.postMessage({
    type: 'generate',
    messages: buildMessages(),
    context: '',
    params: buildParams(),
  });
}

function finalizeTurn(kind, stats, errorMessage) {
  const turn = state.streaming;
  if (!turn) {
    return;
  }
  state.streaming = null;
  if (turn.stopTimer) {
    clearTimeout(turn.stopTimer);
    turn.stopTimer = 0;
  }
  if (turn.raf) {
    cancelAnimationFrame(turn.raf);
    turn.raf = 0;
  }
  turn.content.textContent = turn.acc;
  turn.el.classList.remove('streaming');

  if (kind === 'stopped') {
    turn.el.classList.add('stopped');
  } else if (kind === 'error') {
    turn.el.classList.add('error');
  }

  if (turn.acc) {
    state.messages.push({ role: 'assistant', content: turn.acc });
  } else if (kind === 'stopped') {
    // 预填充阶段就被停止：保留气泡并给出可读提示，而不是让它凭空消失。
    turn.content.textContent = '（已停止，尚未生成内容）';
  } else if (kind !== 'done') {
    turn.el.remove();
  }

  if (kind === 'done') {
    showStats(turn.foot, stats);
    updateStatsChips(stats);
  } else if (kind === 'stopped' && stats && stats.generated > 0) {
    showStats(turn.foot, stats);
  }

  state.lastTurn = turn.lastTurn;

  if (kind === 'error') {
    showBanner(
      'chat',
      '生成失败：' + (errorMessage || '未知错误'),
      { label: '重试这一轮', action: retryLastTurn },
    );
  }

  setBusy(false);
  state.stick = true;
  maybeScroll();
}

function stopGenerating() {
  const turn = state.streaming;
  if (!turn || turn.stopping) {
    return;
  }
  turn.stopping = true;
  el.composerHint.textContent = '正在停止…';
  try {
    state.worker.postMessage({ type: 'abort' });
  } catch (error) {
    /* 已结束 */
  }
  // 运行时正常会在下一个 token 边界回 done(aborted=true)；1.5s 兜底。
  turn.stopTimer = window.setTimeout(() => {
    if (state.streaming === turn) {
      finalizeTurn('stopped', null, '');
    }
  }, 1500);
}

function retryLastTurn() {
  const turn = state.lastTurn;
  if (!turn || state.busy) {
    return;
  }
  // 回滚这一轮：历史与 DOM 都恢复到发送前
  state.messages.length = Math.min(state.messages.length, turn.historyLen);
  if (turn.assistantEl && turn.assistantEl.parentNode) {
    turn.assistantEl.remove();
  }
  if (turn.userEl && turn.userEl.parentNode) {
    turn.userEl.remove();
  }
  el.input.value = turn.text;
  autosize();
  updateCharCount();
  hideBanner('chat');
  sendMessage();
}

/* ------------------------------------------------------------------ */
/* 清空会话                                                            */
/* ------------------------------------------------------------------ */

function clearConversation() {
  if (state.streaming) {
    try {
      state.worker.postMessage({ type: 'abort' });
    } catch (error) {
      /* 已结束 */
    }
  }
  state.streaming = null;
  state.turnSeq++;
  state.messages = [];
  state.lastTurn = null;
  state.stick = true;

  const nodes = el.log.querySelectorAll('.msg');
  for (const node of nodes) {
    node.remove();
  }
  el.empty.hidden = false;
  el.jump.hidden = true;
  hideBanner('chat');
  setBusy(false);
  el.input.focus();
}

/* ------------------------------------------------------------------ */
/* 初始化                                                              */
/* ------------------------------------------------------------------ */

function bindSettings() {
  const settings = el.settings;
  if (!settings) {
    return;
  }
  // 点击面板外部 / 按 Esc 关闭设置
  document.addEventListener('click', (event) => {
    if (settings.open && !settings.contains(event.target)) {
      settings.open = false;
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && settings.open) {
      settings.open = false;
      const trigger = settings.querySelector('summary');
      if (trigger) {
        trigger.focus();
      }
    }
  });
  if (el.settingsClose) {
    el.settingsClose.addEventListener('click', () => {
      settings.open = false;
      const trigger = settings.querySelector('summary');
      if (trigger) {
        trigger.focus();
      }
    });
  }

  // 示例提示：点击填入输入框（不自动发送）
  const suggestions = document.querySelectorAll('[data-prompt]');
  for (const button of suggestions) {
    button.addEventListener('click', () => {
      el.input.value = button.dataset.prompt || '';
      autosize();
      updateCharCount();
      el.input.focus();
    });
  }
}

function bind() {
  bindSettings();

  el.input.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') {
      return;
    }
    if (event.shiftKey) {
      return; // Shift+Enter 换行
    }
    if (event.isComposing || state.composing || event.keyCode === 229) {
      return; // 输入法组字中
    }
    event.preventDefault();
    sendMessage();
  });

  el.input.addEventListener('compositionstart', () => {
    state.composing = true;
  });
  el.input.addEventListener('compositionend', () => {
    state.composing = false;
  });
  el.input.addEventListener('input', () => {
    autosize();
    updateCharCount();
  });

  el.send.addEventListener('click', sendMessage);
  el.stop.addEventListener('click', stopGenerating);
  el.clear.addEventListener('click', clearConversation);
  el.reload.addEventListener('click', reloadModel);
  el.bannerClose.addEventListener('click', () => hideBanner());

  el.tempRange.addEventListener('input', onParamInput);
  el.toppRange.addEventListener('input', onParamInput);
  el.maxtokInput.addEventListener('input', onParamInput);
  el.maxtokInput.addEventListener('change', onParamInput);
  el.ctxInput.addEventListener('input', onParamInput);
  el.ctxInput.addEventListener('change', onParamInput);
  el.systemInput.addEventListener('input', onSystemInput);
  el.paramsReset.addEventListener('click', resetParams);

  el.log.addEventListener('scroll', onLogScroll, { passive: true });
  el.jump.addEventListener('click', jumpToBottom);
  window.addEventListener('resize', () => maybeScroll());
}

function init() {
  el.app = $('app');
  el.log = $('log');
  el.empty = $('empty-state');
  el.input = $('input');
  el.send = $('send');
  el.stop = $('stop');
  el.clear = $('clear');
  el.jump = $('jump-bottom');
  el.banner = $('banner');
  el.bannerText = $('banner-text');
  el.bannerAction = $('banner-action');
  el.bannerClose = $('banner-close');
  el.statusDot = $('status-dot');
  el.statusText = $('status-text');
  el.chipBackend = $('chip-backend');
  el.chipTps = $('chip-tps');
  el.chipPrompt = $('chip-prompt');
  el.progress = $('progress');
  el.progressFill = $('progress-fill');
  el.reload = $('reload');
  el.settings = $('settings');
  el.settingsClose = $('settings-close');
  el.modelinfo = $('modelinfo');
  el.infoModel = $('info-model');
  el.infoBpp = $('info-bpp');
  el.infoBytes = $('info-bytes');
  el.infoVocab = $('info-vocab');
  el.infoBackend = $('info-backend');
  el.tempRange = $('temp-range');
  el.tempVal = $('temp-val');
  el.toppRange = $('topp-range');
  el.toppVal = $('topp-val');
  el.maxtokInput = $('maxtok-input');
  el.maxtokVal = $('maxtok-val');
  el.ctxInput = $('ctx-input');
  el.ctxVal = $('ctx-val');
  el.systemInput = $('system-input');
  el.paramsReset = $('params-reset');
  el.paramsSummary = $('params-summary');
  el.paramsStatus = $('params-status');
  el.charCount = $('char-count');
  el.composerHint = $('composer-hint');

  if (!el.log || !el.input || !el.send) {
    return; // 非对话页面
  }

  const query = new URLSearchParams(window.location.search);
  state.isMock = query.get('mock') === '1';

  const manifestParam = query.get('model');
  const rawManifest = manifestParam || DEFAULT_MANIFEST;
  try {
    // 发送绝对 URL：Worker 内的 fetch 以 worker 脚本为基准，相对路径会指错目录。
    state.manifestUrl = new URL(rawManifest, document.baseURI).href;
  } catch (error) {
    state.manifestUrl = rawManifest;
  }

  state.params = readParams();
  state.systemPrompt = readSystemPrompt();
  applyParamsToUI();
  autosize();
  updateCharCount();

  bind();
  createWorker();

  // 调试/验收用的只读句柄（E2E 可据此判断页面状态）。
  window.__MYLM__ = {
    version: '0.1.0',
    isMock: state.isMock,
    get ready() { return state.ready; },
    get info() { return state.info; },
    get messages() { return state.messages.slice(); },
    get busy() { return state.busy; },
    get params() { return Object.assign({}, state.params); },
    get manifestUrl() { return state.manifestUrl; },
  };
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
