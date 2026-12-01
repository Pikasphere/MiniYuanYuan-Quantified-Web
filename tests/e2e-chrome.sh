#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team

# 纯前端 30.34m 的 Chrome headless E2E。
#
# 步骤：
#   1. 构建 web/dist（缺失时）；
#   2. 用 python3 -m http.server 托管一个临时 stage（web/ + tests/e2e.html + model/ 软链）；
#   3. google-chrome --headless=new 打开 CDP；
#   4. CDP 轮询 title / DOM，断言 tests/e2e.html 到达 E2E-DONE、8 个贪心 token 与
#      ref/parity.json 首条一致；再打开 index.html 断言 __MYLM__.ready 且无 console 错误。
#
# 为什么不用 --dump-dom：Chrome 的 virtual-time 不等待 Worker 的 fetch(weights.bin)，
# 页面 load 后 0.3s 就 dump（实测只到 download 0%）。CDP 轮询才能真正等到完成；
# Chrome 仍以 --headless=new 启动，思路等价于 dump-dom。
#
# 用法：
#   ./tests/e2e-chrome.sh
#   PORT=8014 CDP_PORT=9224 ./tests/e2e-chrome.sh
#   BENCH=1 ./tests/e2e-chrome.sh          # 额外跑 100+ token Chrome 性能基准
#   MODE=index ./tests/e2e-chrome.sh       # 只验页面 ready
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT="${PORT:-8011}"
CDP_PORT="${CDP_PORT:-9223}"
MODE="${MODE:-all}"
BENCH="${BENCH:-0}"
TIMEOUT="${TIMEOUT:-180000}"
CHROME="${CHROME:-google-chrome}"
PYTHON="${PYTHON:-python3}"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  ./scripts/build.sh >/dev/null
fi
if [ ! -f web/dist/worker.js ] || [ ! -f web/dist/worker-mock.js ]; then
  echo "web/dist 缺少构建产物；请先运行 ./scripts/build.sh" >&2
  exit 1
fi

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/mylm-e2e.XXXXXX")"
PROFILE="$(mktemp -d "${TMPDIR:-/tmp}/mylm-chrome.XXXXXX")"
SERVER_PID=""
CHROME_PID=""

cleanup() {
  if [ "${KEEP:-0}" = "1" ]; then
    echo "KEEP=1：保留 Chrome(pid=$CHROME_PID) 与 server(pid=$SERVER_PID)，stage=$STAGE profile=$PROFILE" >&2
    return
  fi
  if [ -n "$CHROME_PID" ] && kill -0 "$CHROME_PID" 2>/dev/null; then
    kill "$CHROME_PID" 2>/dev/null || true
    sleep 0.2
    kill -9 "$CHROME_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$STAGE" "$PROFILE"
}
trap cleanup EXIT INT TERM

cp -R web/. "$STAGE/"
mkdir -p "$STAGE/tests"
cp tests/e2e.html "$STAGE/tests/e2e.html"
if [ -d model ]; then
  ln -s "$ROOT/model" "$STAGE/model"
fi

"$PYTHON" -m http.server "$PORT" --bind 127.0.0.1 --directory "$STAGE" >"$STAGE/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 50); do
  if curl -sf "http://127.0.0.1:$PORT/tests/e2e.html" >/dev/null; then break; fi
  sleep 0.1
done
if ! curl -sf "http://127.0.0.1:$PORT/tests/e2e.html" >/dev/null; then
  echo "静态服务未就绪（端口 $PORT）；server.log:" >&2
  cat "$STAGE/server.log" >&2 || true
  exit 1
fi

CHROME_EXTRA=()
if [ -n "${HOST_RULES:-}" ]; then
  CHROME_EXTRA+=("--host-resolver-rules=$HOST_RULES")
fi
"$CHROME" --headless=new --disable-gpu --no-sandbox --disable-dev-shm-usage \
  "${CHROME_EXTRA[@]}" \
  --remote-debugging-port="$CDP_PORT" --user-data-dir="$PROFILE" \
  about:blank >"$STAGE/chrome.log" 2>&1 &
CHROME_PID=$!
for _ in $(seq 1 100); do
  if curl -sf "http://127.0.0.1:$CDP_PORT/json/version" >/dev/null; then break; fi
  sleep 0.1
done
if ! curl -sf "http://127.0.0.1:$CDP_PORT/json/version" >/dev/null; then
  echo "Chrome CDP 未就绪（端口 $CDP_PORT）；chrome.log:" >&2
  cat "$STAGE/chrome.log" >&2 || true
  exit 1
fi

STATUS=0
if [ "$MODE" = "all" ] || [ "$MODE" = "e2e" ]; then
  echo "===== E2E: tests/e2e.html（真实模型，贪心 8 token） ====="
  node tests/e2e-cdp.mjs --port "$CDP_PORT" --mode e2e \
    --url "http://127.0.0.1:$PORT/tests/e2e.html" --timeout "$TIMEOUT" || STATUS=1
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "index" ]; then
  echo "===== E2E: index.html ready ====="
  node tests/e2e-cdp.mjs --port "$CDP_PORT" --mode index \
    --url "http://127.0.0.1:$PORT/" --timeout "$TIMEOUT" || STATUS=1
fi

if [ "$BENCH" = "1" ]; then
  BENCH_TEXT="${BENCH_TEXT:-$(printf '你好%.0s' $(seq 1 48))}"
  BENCH_URL="http://127.0.0.1:$PORT/tests/e2e.html?prompt=$("$PYTHON" -c 'import sys,urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$BENCH_TEXT")&max_tokens=${BENCH_TOKENS:-32}"
  echo "===== Chrome 性能：约 100 token 预填 + 32 token 解码 ====="
  node tests/e2e-cdp.mjs --port "$CDP_PORT" --mode bench \
    --url "$BENCH_URL" --timeout "$TIMEOUT" || STATUS=1
fi

exit "$STATUS"
