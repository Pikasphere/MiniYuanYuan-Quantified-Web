#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team

# 纯前端合规静态检查：页面 / worker / runtime 不得引用后端 API 或 CDN。
#
# 只检查“会被浏览器加载”的脚本、样式、iframe、fetch URL；index.html 里指向
# CC 许可与上游仓库的 <a href> 只是署名链接，不是资源加载，允许存在。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
FAIL=0

check() {
  local label="$1" pattern="$2" path="$3"
  local hits
  hits="$(grep -RInE "$pattern" $path 2>/dev/null || true)"
  if [ -n "$hits" ]; then
    echo "FAIL [$label]"
    echo "$hits" | head -20
    FAIL=1
  else
    echo "PASS [$label]"
  fi
}

# 页面不能从外域加载脚本/样式/iframe。
check "no external script/link/src" \
  '<(script|link|iframe)[^>]+(src|href)=["'\''](https?:)?//' \
  "web/index.html"

# 业务代码不能请求后端 API。
check "no backend API path" \
  '(/api/|/v1/chat|chat/completions|localhost:[0-9]+|127\.0\.0\.1:[0-9]+)' \
  "web/app.js src/runtime src/worker-entry.ts src/worker-mock.ts"

# fetch 不能直接写死外域 URL；只允许相对 manifest/weights/tokenizer。
check "no absolute external fetch" \
  'fetch\([[:space:]]*["'\'']https?://' \
  "web/app.js src/runtime src/worker-entry.ts src/worker-mock.ts"

# 不能出现 CDN 依赖。
check "no CDN dependency" \
  '(cdn\.|unpkg\.com|jsdelivr\.net|cdnjs\.cloudflare\.com)' \
  "web/index.html web/app.js src/runtime src/worker-entry.ts src/worker-mock.ts"

# 资源路径要求：默认 manifest 必须是相对路径，worker 只用 runtime 的相对 fetch。
if grep -qE 'DEFAULT_MANIFEST[[:space:]]*=[[:space:]]*["'\'']\./' web/app.js; then
  echo "PASS [default manifest relative]"
else
  echo "FAIL [default manifest relative]"
  grep -n 'DEFAULT_MANIFEST' web/app.js || true
  FAIL=1
fi

if [ "$FAIL" -ne 0 ]; then
  echo "前端合规检查：FAIL"
  exit 1
fi
echo "前端合规检查：PASS（无后端 API / CDN / 外域资源；仅同源 manifest/weights/tokenizer）"
