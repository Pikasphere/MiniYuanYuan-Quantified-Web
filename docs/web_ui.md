# Web 对话页（纯静态）使用说明

工程根目录：`Projects/MiniLM-JS/MiniYuanYuan-Web/`。页面零后端、零框架、零 CDN：
模型下载、反量化、前向与生成全部在浏览器 Worker 内完成，页面只请求同源静态资源。

## 快速开始

```bash
cd Projects/MiniLM-JS/MiniYuanYuan-Web
npm install          # 只装 devDependency：esbuild（仅打包用）
./scripts/build.sh   # -> web/dist/worker.js、worker-mock.js、e2e-main.js
./scripts/serve.sh   # http://127.0.0.1:8010/
```

- `http://127.0.0.1:8010/` 真实模型（需要 `model/30.34m_moe_modeb_2.5bpp/`，由
  `tools/export_web_model.py` 生成）。
- `http://127.0.0.1:8010/?mock=1` 内置假引擎：不下载模型，逐字回显，用于无模型演示。
- `?model=./model/其它包/manifest.json` 覆盖模型地址。

`serve.sh` 会把 `web/`、`tests/`、`model/` 组装进一个临时目录再
`python3 -m http.server 8010`（`model/` 用软链，不复制 15.7 MB 权重）。
没有 COOP/COEP 需求，也不需要任何后端进程。

## 界面结构（2026-12-01 视觉重做）

方向：克制、干净、有层次；不堆渐变、不用汉字当图标。

- **顶栏**：内联 SVG 轨道标识（`currentColor`，22px）+ 文字 wordmark「MiniYuanYuan」+ 模型规格；
  中间是状态胶囊（加载/就绪、tok/s、提示 token 数）；右侧是「设置」与「重新加载」图标按钮。
  favicon 换成同一几何图形的 data-URI SVG，不再含汉字。
- **设置面板**：模型信息（模型/量化/体积/词表/后端）与采样参数收进 `<details>` 次级面板，
  桌面为右上浮层、≤640px 为全屏 sheet，默认收起，不占首屏；Esc / 点击外部 / 关闭按钮均可关闭。
- **空状态**：品牌 hero（标识 + 标题 + 一句话 + 3 个可点击示例提示）；点击示例只填入输入框并聚焦，
  不自动发送。
- **对话流**：单列、内容列 `max-width: 920px` 居中；助手消息是无边框正文 + 状态点，用户消息是
  低饱和色块；句末显示 token 统计与复制按钮；对话区独立滚动，输入区吸底。
- **输入区**：圆角输入框 + 圆形发送/停止按钮；下方一行轻量提示与「清空会话」；
  许可行缩成页脚 10.5px 小字，口径不变。
- **视觉体系**：深色三级层次（`--bg` / `--panel` / `--panel-2`）、8pt 间距、12–25px 字号阶梯、
  8–18px 圆角、低饱和 teal 强调色；hover/active/focus-visible/流式光标/骨架 shimmer 均为
  ≤200ms 过渡，并遵循 `prefers-reduced-motion`。
- **移动端**：390×844 与 375px 无横向溢出，输入框在安全区内吸底，设置面板改为全屏；
  字体只用系统字体栈，不引外部字体/CDN。

截图（Chrome headless，mock 模式，1280×900 与 390×844@2x）：

![桌面空状态](screenshots/desktop-empty.png)

![桌面对话](screenshots/desktop-chat.png)

![桌面设置面板](screenshots/desktop-settings.png)

![移动端空状态](screenshots/mobile-empty.png)

## 页面功能

- 流式对话：Worker `postMessage` 协议（`docs/web_format.md` §7），逐 token 渲染 + 细竖线光标。
- 状态栏：`下载模型 x/15.7 MB → 反量化 x/120 → 就绪`，完成后显示 `tok/s` 与提示 token 数。
- 模型信息：model_key、bpp、体积、词表大小、后端；加载中显示骨架微光。
- 参数面板：temperature / top_p / max_tokens / 上下文长度（携带最近 N 轮）/ 系统提示；
  localStorage 持久化，可重置默认。
- 停止生成（`abort`，保留已生成部分；预填充阶段停止会显示「已停止，尚未生成内容」）、
  清空会话、复制回复、错误横幅 + 重试这一轮、自动滚动、IME 组字保护、移动端布局。
- 许可行：代码 Apache-2.0、模型 CC BY-NC 4.0、上游 Deng（https://github.com/deng-cn/MiniYuanYuan）、
  仅限非商业用途、经 GSQ-RCO 量化修改。

## 构建产物

| 文件 | 默认 | `MINIFY=1` |
|---|---|---|
| `web/dist/worker.js` | 61.0 KB | 32.0 KB |
| `web/dist/worker-mock.js` | 4.4 KB | 2.4 KB |
| `web/dist/e2e-main.js` | 56.7 KB | 29.6 KB |

构建产物头部由 `scripts/build.sh` 通过 esbuild `--banner:js` 注入
`SPDX-License-Identifier: Apache-2.0` 与版权行（构建产物不入库）。

`worker.js` 是 `src/worker-entry.ts` 打包的 ESM（target es2020），import
`src/runtime/worker.ts` 并启动 §7 协议；`worker-mock.js` 是 `?mock=1` 的假引擎。

## E2E（真实模型，Chrome headless）

`tests/e2e.html` 加载真实模型，跑 1 条提示、贪心 8 token，结果写入 `<pre id="out">`，
成功时 `document.title = "E2E-DONE"`，失败时 `"E2E-FAIL"`。

```bash
# serve.sh 已同时托管 tests/ 与 model/
google-chrome --headless=new --disable-gpu --no-sandbox \
  --virtual-time-budget=180000 --dump-dom \
  http://127.0.0.1:8010/tests/e2e.html
```

实现上 `e2e-main.js` 在**主线程同步**完成整条链路（同步 XHR 取 manifest/weights/
tokenizer → 同步反量化 → `generate(..., {yieldToEventLoop:false})` 同步贪心生成），
所以不受虚拟时间竞速影响：预算 5000 与 180000 各跑 3 次都是 `E2E-DONE`。
不要改回 Worker 或异步 fetch——虚拟时间不会等待它们，dump 会提前。

输出格式（逐行 `key: value`，便于 grep）：

```
status: done
model: 30.34m_moe
bpp: 2.425724637681159
bytes: 15562080
backend: cpu
prompt: 你好
max_tokens: 8
load_sec: 0.34
generated: 8
ids: 341,12,606,341,12,312,565,402
text: 好，你好，有空就
stats: {"promptTokens":6,"generated":8,"decodeTokPerSec":23.76,"prefillSec":0.218,"totalSec":0.555,"aborted":false}
elapsed_sec: 0.90
```

- 可用 `?prompt=...&max_tokens=...&model=...` 覆盖。
- 断言建议看 `status: done`、`generated: 8`、`ids`、`text`；`stats` 里的时间在虚拟时间
  下可能失真（本次实测是真实值），性能验收请走 CDP/普通 Chrome。
- 失败时 `document.title = "E2E-FAIL"`，`<pre>` 里是 `status: error` + `message`。

## 与 §7 协议的适配点

- `manifestUrl` 由页面解析成**绝对 URL** 再发给 Worker（Worker 内 `fetch` 以 worker
  脚本为基准，相对路径会指到 `/dist/model/...`）。默认值仍是相对路径
  `./model/30.34m_moe_modeb_2.5bpp/manifest.json`。
- `src/runtime/worker.ts` 在 Worker 环境被 import 时通过 `installWorkerHandler` 自行注册
  `message` 监听；`src/worker-entry.ts` 检测到这一点后不再重复安装，避免每个 token 发两次。
- runtime 的 `done.stats` 在协议字段之外多返回 `totalSec/aborted/loadSec`；页面直接使用。
- `abort` 后 runtime 会回一条 `done`（`stats.aborted=true`），页面据此把气泡标记为「已停止」；
  另有 1.5 s 兜底。
- `init` 只支持 `dtype: "f32"`（CPU 路径）；页面固定发送 `f32`。
- 运行时首条 `progress` 的 `download.total` 是层数（占位），页面忽略 `total < 1024` 的下载事件。
- `generate` 的预填阶段会发 `{phase:"prefill", loaded, total}`（`loaded/total`=已预填/总提示 token 数），
  页面状态栏显示“预填提示 x / y（z%）”，完成后显示“预填完成（N token），开始生成…”。

## 验证记录（2026-12-01，Chrome 157 headless + CDP）

- mock：加载序列 `下载→反量化→就绪`、两轮对话、停止（保留部分）、清空、参数持久化、
  375px 无横向溢出、console/page error 为空、网络请求全部同源且无 `/api`。
- 重做后 mock 交互回归：示例提示填入输入框、设置面板展开/Esc 关闭、temperature 修改与刷新持久化、
  发送→流式→停止→清空、390×844 与 375px 无横向溢出、输入框在视口内、设置面板全屏不溢出、
  console 与网络检查全过。
- 真实模型：`ready` ≈0.2 s（本机 localhost），生成 20–25 tok/s，状态文案 `就绪 · cpu`；
  停止与「尚未生成内容」提示正常。
- 加载失败：`?model=` 指向不存在文件 → 红色横幅（含 HTTP 404 原因）、发送按钮禁用。
- `tests/e2e.html`：`--virtual-time-budget=180000 --dump-dom` → `E2E-DONE`，8 token。
