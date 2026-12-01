// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiniLM-JS Team
/// <reference lib="webworker" />
/*
 * 占位 Worker：src/runtime/worker.ts 尚未交付时，scripts/build.sh 用本文件生成
 * web/dist/worker.js，保证构建始终成功。
 *
 * 真实模式会立刻给出可读错误（而不是白屏）；?mock=1 使用 worker-mock.js，不受影响。
 */

self.onmessage = (event: MessageEvent<{ type?: string }>): void => {
  if (event.data && event.data.type === 'init') {
    self.postMessage({
      type: 'error',
      message:
        '真实推理运行时尚未就绪：src/runtime/worker.ts 未交付（由 uranus 负责）。' +
        '可以先用 ?mock=1 演示界面，或等待 runtime 交付后重新运行 scripts/build.sh。',
    });
  }
};

export {};
