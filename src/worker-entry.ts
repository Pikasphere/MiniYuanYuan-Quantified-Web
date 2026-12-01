// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
/// <reference lib="webworker" />
/*
 * MiniYuanYuan Web —— 真实推理 Worker 入口（esbuild 打包成 web/dist/worker.js）。
 *
 * 页面侧创建方式（app.js）：
 *   new Worker(new URL('./dist/worker.js', import.meta.url), { type: 'module' })
 *
 * 本文件只负责「启动协议」，推理本身在 src/runtime/（uranus 交付）：
 *   - src/runtime/worker.ts 实现了 docs/web_format.md §7 的消息协议；
 *   - 它在 Worker 环境下被 import 时会自行注册 message 监听
 *     （见该文件末尾的 `"onmessage" in globalThis` 守卫），因此这里 import 即生效；
 *   - 若运行时改成导出 startWorker(scope) / start(scope) / default(scope)，
 *     本文件会自动探测并调用，无需改 UI。
 *
 * 模型地址由页面通过 init.manifestUrl 传入（默认
 * ./model/30.34m_moe_modeb_2.5bpp/manifest.json，可用 ?model= 覆盖），
 * 页面会解析成绝对 URL，避免 Worker 内相对路径指错目录。
 *
 * 若 src/runtime/worker.ts 尚未交付，scripts/build.sh 会用 src/worker-no-runtime.ts
 * 生成占位 worker.js（真实模式给出可读错误，?mock=1 仍可演示）。
 */

import * as runtimeWorker from './runtime/worker';

type WorkerScope = DedicatedWorkerGlobalScope;

const scope = self as unknown as WorkerScope;

function resolveStart(moduleNamespace: unknown): ((scope: WorkerScope) => unknown) | undefined {
  if (!moduleNamespace) {
    return undefined;
  }
  const candidates = moduleNamespace as Record<string, unknown>;
  const names = ['startWorker', 'startWorkerRuntime', 'startProtocol', 'start', 'boot'];
  for (const name of names) {
    const candidate = candidates[name];
    if (typeof candidate === 'function') {
      return candidate as (scope: WorkerScope) => unknown;
    }
  }
  const fallback = candidates.default;
  if (typeof fallback === 'function') {
    return fallback as (scope: WorkerScope) => unknown;
  }
  return undefined;
}

function installErrorHooks(): void {
  scope.addEventListener('error', (event) => {
    const error = (event as ErrorEvent).error as Error | undefined;
    scope.postMessage({
      type: 'error',
      message: `Worker 未捕获异常：${error && error.message ? error.message : '未知错误'}`,
    });
  });
  scope.addEventListener('unhandledrejection', (event) => {
    const reason = (event as PromiseRejectionEvent).reason;
    scope.postMessage({
      type: 'error',
      message: `Worker 未处理的 Promise 拒绝：${reason instanceof Error ? reason.message : String(reason)}`,
    });
  });
}

installErrorHooks();

const runtime = runtimeWorker as Record<string, unknown>;
const start = resolveStart(runtime);
const runtimeInstallsItself = typeof runtime.installWorkerHandler === 'function' && 'onmessage' in globalThis;

if (runtimeInstallsItself) {
  // src/runtime/worker.ts 在 import 时已经自行安装 message 监听。
  // 这里不能再调用 installWorkerHandler，否则每条消息会被处理两次（token 重复）。
} else if (start) {
  try {
    start(scope);
  } catch (error) {
    scope.postMessage({
      type: 'error',
      message: `运行时启动失败：${error instanceof Error ? error.message : String(error)}`,
    });
  }
} else {
  // 没有显式启动函数：runtime 可能在 import 时自行注册了 onmessage。
  queueMicrotask(() => {
    if (typeof scope.onmessage !== 'function') {
      scope.postMessage({
        type: 'error',
        message:
          'src/runtime/worker.ts 既没有导出 startWorker()/start()，也没有自行注册 onmessage；' +
          '请按 docs/web_format.md §7 的协议对接（见 src/worker-entry.ts 顶部注释）。',
      });
    }
  });
}

export {};
