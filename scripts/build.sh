#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team

# 打包前端 Worker（esbuild，仅打包，不引入框架）。
#
# 产物：
#   web/dist/worker.js      真实 Worker：src/worker-entry.ts（import runtime/worker.ts）
#   web/dist/worker-mock.js ?mock=1 的假引擎：src/worker-mock.ts
#
# 用法：
#   ./scripts/build.sh            # 开发构建（不压缩，便于看报错）
#   MINIFY=1 ./scripts/build.sh   # 压缩产物
#
# 依赖：node_modules/.bin/esbuild（npm install 安装 devDependency）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ESBUILD="$ROOT/node_modules/.bin/esbuild"
if [ ! -x "$ESBUILD" ]; then
  if command -v esbuild >/dev/null 2>&1; then
    ESBUILD="$(command -v esbuild)"
  else
    echo "错误：找不到 esbuild。请先在工程根目录执行：npm install" >&2
    echo "（esbuild 只在 devDependencies 里，仅用于打包，运行时零依赖。）" >&2
    exit 1
  fi
fi

mkdir -p web/dist

COMMON=(
  --bundle
  --format=esm
  --target=es2020
  --log-level=warning
  --charset=utf8
)

# Apache-2.0 SPDX banner for the build artifacts (web/dist/*.js are not
# committed; they are generated from the Apache-2.0 sources below). Keep this
# in sync with tests/test_license_boundary.py.
SPDX_BANNER=$'// SPDX-License-Identifier: Apache-2.0\n// Copyright 2026 MiniLM-JS Team\n// Modified by MiniLM-JS Team, 2026-12-01 — esbuild bundle of the Apache-2.0 sources in src/** (see LICENSE and NOTICE).'
COMMON+=(--banner:js="$SPDX_BANNER")

if [ "${MINIFY:-0}" = "1" ]; then
  COMMON+=(--minify)
fi

# 1) mock worker：始终构建，?mock=1 无模型可演示。
"$ESBUILD" src/worker-mock.ts "${COMMON[@]}" --outfile=web/dist/worker-mock.js

# 2) 真实 worker + E2E 主线程入口：runtime 由 uranus 交付；
#    未交付时构建占位 worker（给出可读错误），E2E 入口跳过。
if [ -f src/runtime/worker.ts ]; then
  "$ESBUILD" src/worker-entry.ts "${COMMON[@]}" --outfile=web/dist/worker.js
  "$ESBUILD" src/e2e-main.ts "${COMMON[@]}" --outfile=web/dist/e2e-main.js
  echo "已打包真实 Worker：src/worker-entry.ts -> web/dist/worker.js"
  echo "已打包 E2E 入口：src/e2e-main.ts -> web/dist/e2e-main.js"
else
  "$ESBUILD" src/worker-no-runtime.ts "${COMMON[@]}" --outfile=web/dist/worker.js
  echo "提示：src/runtime/worker.ts 尚未交付，web/dist/worker.js 为占位版本（真实模式会报可读错误）。" >&2
  echo "      E2E 入口跳过；界面演示请打开 http://127.0.0.1:8010/?mock=1" >&2
fi

echo
echo "构建完成（MINIFY=${MINIFY:-0}）："
ls -l web/dist/*.js | awk '{printf "  %-8s %s\n", $5, $9}'
