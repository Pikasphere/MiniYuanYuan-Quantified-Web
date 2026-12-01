#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team

# 纯静态托管：python3 -m http.server，无后端、无 COOP/COEP 要求。
#
# 页面与模型必须同源且路径如 ./model/...，所以这里把 web/、tests/、model/
# 组装进一个临时目录（model/ 用软链，不复制 15.7 MB 权重），再托管该目录：
#
#   /                 -> web/index.html
#   /styles.css       -> web/styles.css
#   /app.js           -> web/app.js
#   /dist/worker*.js  -> web/dist/
#   /tests/e2e.html   -> tests/e2e.html
#   /model/...        -> model/（存在时）
#
# 用法：
#   ./scripts/serve.sh              # http://127.0.0.1:8010/
#   PORT=8080 ./scripts/serve.sh
#   SKIP_BUILD=1 ./scripts/serve.sh # 不重新构建，直接托管现有 web/dist
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT="${PORT:-8010}"
HOST="${HOST:-127.0.0.1}"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  "$ROOT/scripts/build.sh"
fi

if [ ! -f web/dist/worker.js ] || [ ! -f web/dist/worker-mock.js ]; then
  echo "错误：web/dist 缺少构建产物，请先运行 ./scripts/build.sh" >&2
  exit 1
fi

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/miniyuanyuan-web.XXXXXX")"
cp -R "$ROOT/web/." "$STAGE/"
mkdir -p "$STAGE/tests"
cp -R "$ROOT/tests/." "$STAGE/tests/" 2>/dev/null || true

if [ -d "$ROOT/model" ]; then
  ln -s "$ROOT/model" "$STAGE/model"
  echo "模型目录：$ROOT/model（软链到 $STAGE/model）"
else
  echo "提示：$ROOT/model 不存在 —— 真实模式会 404，请用 ?mock=1 演示，或先运行导出器。" >&2
fi

echo
echo "静态站点：http://$HOST:$PORT/"
echo "离线演示：http://$HOST:$PORT/?mock=1"
echo "E2E 页面：http://$HOST:$PORT/tests/e2e.html"
echo "（Ctrl-C 停止；临时目录 $STAGE）"
echo

exec python3 -m http.server "$PORT" --bind "$HOST" --directory "$STAGE"
