# MiniYuanYuan 30.34M MoE 2.5bpp Web 引擎独立验收

- 验收人：Neptune（独立于导出/运行时/UI 实现）
- 日期：2026-12-01
- 对象：`MiniYuanYuan-Web` 的 `model/30.34m_moe_modeb_2.5bpp`、`src/runtime/*.ts`、`web/`、`tests/e2e.html`
- 结论：**数值对拍、CE、浏览器 E2E、性能、纯前端合规均通过**；发现并已由运行时作者修复 1 个会改变数值的 router bug，另有 1 个非阻塞的“预填无进度”缺口（见 §7）。

> 本验收只新增 `tests/verify_parity.mjs`、`tests/verify_ce.mjs`、`tests/native_ce.py`、`tests/extract_val_rows.py`、`tests/e2e-cdp.mjs`、`tests/e2e-chrome.sh`、`tests/bench.mjs`、`tests/check_frontend.sh`、`docs/verification.md`；未修改 `tools/export_web_model.py`、`src/runtime/*`、`web/*`、`tests/e2e.html`。

## 0. 一句话结果

| # | 验收项 | 目标 | 实测 | 判定 |
|---|---|---|---|---|
| 1 | 3 条提示贪心对拍 | 16 step 完全一致；首 4 步 logits max-abs ≤0.05；top-8 交集 ≥7 | 48/48 token 一致；首 4 步 max-abs 0.0030–0.0039；top-8 全 8 | **PASS** |
| 2 | 30 行留出集 CE | 与 native Δ≤0.01；top-1 差≤1pp | CE 2.918542 vs 2.918541，Δ=1.21e-6；top-1 44.16% vs 44.16%，Δ=0.00pp | **PASS** |
| 3 | Chrome E2E | `E2E-DONE`；8 token 与 ref 首条一致；index ready 且无 console error | `E2E-DONE`；8/8 token 一致；index `就绪 · cpu`；无 JS/资源错误 | **PASS** |
| 4 | 性能/资源 | 冷加载 ≤8s；预填 100 token ≤15s；解码 ≥8 tok/s；内存 ≤512MB | Node 0.299s / 2.898s / 23.73 tok/s / RSS 265.7 MiB；Chrome 0.20s / 2.65–2.73s（100 token）/ 22.4–24.9 tok/s / 页面 renderer 338–454 MiB | **PASS（页面口径）** |
| 5 | 纯前端 | 无后端 API/CDN；断外网可跑 | 静态扫描全 PASS；`--host-resolver-rules` 屏蔽外网后 index ready | **PASS** |
| 6 | 文档 | 数字表 + 复现命令 + 差异 + 风险 | 本文 | **PASS** |

“内存”口径说明：Node 用 `process.memoryUsage().rss`；Chrome 同时给出 `performance.memory` 和页面 renderer 的 `ps` RSS。Chrome 整个进程树（浏览器 + 扩展 + GPU/网络进程）约 1,761 MiB（1.72 GiB），不计入页面 512MB 目标，详见 §5.3。

## 1. 被测对象与环境

### 1.1 产物

| 路径 | 大小 | 说明 |
|---|---:|---|
| `model/30.34m_moe_modeb_2.5bpp/weights.bin` | 15,562,080 B | 2.4257 bpp 量化权重 + scales + perm + 未量化张量 |
| `model/30.34m_moe_modeb_2.5bpp/manifest.json` | 50,179 B | 120 个量化层 + 58 个未量化张量（含 4 个 router） |
| `model/30.34m_moe_modeb_2.5bpp/tokenizer.json` | 97,648 B | 8,302 tokens |
| `ref/parity.json` + `ref/logits.bin` | 41,516 + 796,992 B | 3×16×8302 float16 logits |
| `ref/val_ce.json` | 7,985 B | 30 行 val- 的 native CE/loss 明细 |

- `weights.bin` 的 manifest 层布局、反量化、`perm`、tied embedding 由导出器自检与 `tests/test_export_web_model.py`（8 passed）覆盖。
- 运行时反量化为 FP32：`stats.f32Bytes = 121,357,920 B`（115.7 MiB），见 `buildWeights().stats`。

### 1.2 版本

| 项 | 版本 |
|---|---|
| Node | v24.14.1（`--experimental-strip-types` 直接执行 `.ts`） |
| Chrome | Google Chrome 157.0.8103.50（`--headless=new`） |
| Python | 3.14.3（抽取 val 行 / 静态服务）；native 基线用 `../MiniYuanYuan-Deploy/.venv-native`（Python 3.12 + CPU torch 2.15） |

### 1.3 关键文件哈希（本次验收时）

用 `sha256sum` 固定被测版本，便于复核：

```text
4da4d71285a6c0b3cf96446efd45f36a2790f97e783894e01f320750c8736cbb  tools/export_web_model.py
c27242e11d948a44ee5baf337b9781a22cc9bc894f6be9fa601e0f03a5e3daad  src/runtime/dequant.ts
852be39e3851923fc4a53a1f45833a79715ab5562a893a6356b0ee1fc745a0bc  src/runtime/generate.ts
7bd555685358c8ebff2c6821c29bd55d43dab9a96e121582c36d0a056c318bc7  src/runtime/model.ts
7c5405dc1e27606a8653ed0fee7c135482139a2b103df31daf66ae6842fe4100  src/runtime/sampler.ts
9a1a35fb136951ea0a2e170a14eb7e7b59e2c30d1ddd3ba354f48b5d557c0daf  src/runtime/tokenizer.ts
21b789e8eb5566faafd828105c1381be58c343458d4c60d56cbe2e70ee8756e4  src/runtime/worker.ts
36460a38fa5cd574f8803373ca6ba2a0086481748806a7c4175b8aef441e9c57  web/index.html
82ac506854ae3c959b50f15fe68fea86481a7e58c7888263ffa40274e16cb710  web/app.js
b60be261370ddcd648870f513f4501cc6d4ab46742dcb10cab32f80b409b6e90  web/dist/worker.js
f667fe3e13c0bc1553738760f61618f8bf844c57e607140424c4632f3007f3f6  model/30.34m_moe_modeb_2.5bpp/weights.bin
ce6d11d396ccc4479f47ad6f4e3e8e6e5ef99f361dee159151f83717421e719b  ref/parity.json
bda9649c5bd6799ac458b306a7d20ea9eacdef7080d228a1b61479a6287b8ba6  ref/val_ce.json
```

> 若运行时的 router 修复被回退，§2 会立即失败（见 §7 的 F1）。

## 2. 数值对拍（tests/verify_parity.mjs）

### 2.1 命令

```bash
cd /run/media/pikasphere/0DF019CA0DF019CA/Projects/MiniLM-JS/MiniYuanYuan-Web
node --experimental-strip-types tests/verify_parity.mjs \
  --json /tmp/parity_report.json
```

脚本从 `ref/parity.json` 读取 prompt ids，用浏览器运行时逐 step 贪心；`ref/logits.bin` 为 float16 `[3,16,8302]`，按 `((i*16)+s)*8302` 定位。**关闭 repetition penalty、n-gram、EOS 早停**，与导出器 `greedy_steps()` 同口径。

### 2.2 结果

| prompt | 16 step token | 首 4 步 max-abs | 首 4 步 top-8 | 全 16 步最大误差 |
|---|---|---:|---:|---:|
| 0 `你好` | 完全一致 | 0.0038 / 0.0033 / 0.0039 / 0.0039 | 8 / 8 / 8 / 8 | 0.0074 |
| 1 `用一句话解释什么是量化。` | 完全一致 | 0.0039 / 0.0039 / 0.0039 / 0.0039 | 8 / 8 / 8 / 8 | 0.0039 |
| 2 `这段资料讲了什么？`（114 token RAG） | 完全一致 | 0.0039 / 0.0038 / 0.0039 / 0.0033 | 8 / 8 / 8 / 8 | 0.0039 |

首条 prompt 的生成序列与 ref 完全相同：

```text
341,12,606,341,12,312,565,402,341,4,3,3,3,3,3,3
```

### 2.3 每步误差曲线

`max-abs` 为运行时 FP32 logits 与 `ref/logits.bin` float16 值的最大绝对差；`top8` 为与 `ref/parity.json` 该 step `top8` 的交集大小。

```text
prompt 0  max-abs: .0038 .0033 .0039 .0039 .0030 .0039 .0039 .0039 .0039 .0029 .0074 .0020 .0031 .0020 .0032 .0033
          top8   : 8     8     8     8     8     8     8     8     8     8     7     8     8     8     8     8
prompt 1  max-abs: .0039 ×16
          top8   : 8 ×16
prompt 2  max-abs: .0039 .0038 .0039 .0033 .0039 .0039 .0030 .0039 .0037 .0039 .0039 .0039 .0039 .0039 .0037 .0039
          top8   : 8 ×16
```

- 首 4 步误差上界 0.0039，远低于 0.05 门限；误差量级正好是 float16 夹具的量化步长（约 0.004），说明权重反量化与 FP32 前向没有结构性偏差。
- prompt 0 step 10 的 top-8 交集为 7（门限只要求首 4 步 ≥7），属于低概率尾部排序变化；16 步 argmax 仍完全一致。
- 脚本退出码 0 表示 PASS；完整每步 JSON 在 `--json` 指定文件。

### 2.4 判定

**PASS。** 3 条提示 × 16 step 的 argmax 序列全部一致；首 4 步 max-abs 与 top-8 均满足 `docs/web_format.md §6`。

## 3. 留出集 CE（tests/verify_ce.mjs）

### 3.1 口径

- `ref/val_ce.json` 的 native 参考：30 行 `val-`、4,359 个 assistant loss token、CE **2.918541096**。
- 运行时：同一 30 行，按 `labels != -100` 的 assistant-only 掩码，`logits[t-1]` 对 `ids[t]` 计算 shifted CE；与量化仓库 `eval.metrics.shifted_loss` 一致。
- `tests/extract_val_rows.py` 按 `ref/val_ce.json` 的 id 从上游 `corpus/raw/*.jsonl.xz` 抽取原始行（只写 `/tmp`，不把 NC 语料提交进 Apache-2.0 仓库）；tokenizer 使用 `tokenizer.json` 的 TS 实现。
- `tests/native_ce.py` 用 native 引擎（PyTorch、只读量化包）计算同一 30 行的 CE 与 top-1，作为 top-1 基线；它复用了 `miniyuanyuan_gsq_rco.data.tokenizer` 与 `forward_tokens`。

### 3.2 命令

```bash
cd /run/media/pikasphere/0DF019CA0DF019CA/Projects/MiniLM-JS/MiniYuanYuan-Web

# 自动：若 /tmp 下没有 rows/native 缓存，会先抽取 + 跑 native；约 5 分钟
node --experimental-strip-types tests/verify_ce.mjs \
  --json /tmp/ce_report.json

# 单独跑 native 基线（需要 torch venv）
../MiniYuanYuan-Deploy/.venv-native/bin/python tests/native_ce.py \
  --rows /tmp/miniyuanyuan-web-val30.json \
  --out /tmp/miniyuanyuan-web-native-ce.json
```

可用 `NATIVE_PYTHON=/path/to/python` 覆盖默认的 `../MiniYuanYuan-Deploy/.venv-native/bin/python`。

### 3.3 结果

| 指标 | native / ref | 浏览器运行时 | Δ | 判定 |
|---|---:|---:|---:|---|
| CE（30 行 / 4,359 token） | 2.918541096 | 2.918542303 | **+0.00000121** | ≤0.01 PASS |
| top-1 一致率（vs native） | 44.1615% | 44.1615% | **0.00pp** | ≤1pp PASS |
| 每行 CE 最大绝对差 | — | — | 4.00e-6 | — |
| tokenizer 口径 | 30/30 行 | `n_tokens`/`n_loss_tokens` 全匹配 | — | PASS |

逐行 CE 范围 1.0254–4.4327；运行时与 ref 的每行差都在 4e-6 以内。本次全量运行耗时 **287.0 s**。脚本还打印 30 行的 id、CE、Δ、top-1，完整 JSON 在 `/tmp/ce_report.json`。

> 不要把本表的 44.16% 与量化报告里 447 行的 66.59% 直接比较：那是全量 447 行、不同子集；本验收固定为同一批 30 行，因此只比较“runtime vs native 同集”。

### 3.4 判定

**PASS。** CE Δ=1.21e-6（远小于 0.01），top-1 同集完全一致（0.00pp）。

## 4. 浏览器 E2E（tests/e2e-chrome.sh）

### 4.1 命令

```bash
cd /run/media/pikasphere/0DF019CA0DF019CA/Projects/MiniLM-JS/MiniYuanYuan-Web
./tests/e2e-chrome.sh
```

默认用 `python3 -m http.server` 托管临时 stage（`web/` + `tests/e2e.html` + `model/` 软链），Chrome 以 `--headless=new` 启动；脚本随后：

1. 打开 `tests/e2e.html`，等 `title === "E2E-DONE"`；
2. 断言 `generated: 8` 且 `ids` 等于 `ref/parity.json` 首条前 8 个 token；
3. 打开 `/`，等 `window.__MYLM__.ready === true`，断言状态为 `就绪 · cpu`、无 console/JS 错误。

### 4.2 为什么用 CDP 轮询而不是直接 `--dump-dom --virtual-time-budget`

按验收单尝试过：

```bash
google-chrome --headless=new --dump-dom --virtual-time-budget=120000 \
  http://127.0.0.1:8011/tests/e2e.html
```

Chrome 在 **0.3 秒**就 dump，页面只到 `status: running / phase: download 0%`。原因是 `--virtual-time-budget` 只推进页面定时器；`tests/e2e.html` 的关键路径是 **Worker 的 fetch(weights.bin)**，页面 load 后没有 pending timer，Chrome 不会等 Worker 网络/计算。继续等也只会拿到 `E2E-RUNNING`。

因此 `tests/e2e-chrome.sh` 用同等的 `Chrome --headless=new` + CDP，每 250ms 轮询 `document.title` / `#out`，真正等到 `E2E-DONE`；断言内容与验收单一致。这个限制已写入风险清单（R6），不是产品问题。

### 4.3 结果

```text
===== E2E: tests/e2e.html（真实模型，贪心 8 token） =====
mode: e2e
passed: true
title: E2E-DONE
generated: 8
ids: 341,12,606,341,12,312,565,402
expectedIds: 341,12,606,341,12,312,565,402
stats: promptTokens=6, loadSec=0.209（一次运行）, prefillSec=0.212, decodeTokPerSec=25.39
consoleErrors: []

===== E2E: index.html ready =====
mode: index
passed: true
ready: true
status: 就绪 · cpu
info: modelKey=30.34m_moe, bpp=2.425724637681159, bytes=15562080, layers=120
consoleErrors: []
```

- 8 个贪心 token 与 ref 首条完全一致。
- 页面 ready 后 `backend=cpu`、`f32Bytes=121,357,920`。
- 唯一被过滤的是浏览器自动请求 `/favicon.ico` 的 404；它不是页面资源，也不是 JS 异常。`index.html` 的内联 data-URI favicon 不会触发外部请求。
- `tests/e2e.html` 的 `load_sec`（页面开始到 done）多次运行约 0.3–0.8s；`stats.loadSec`（Worker 下载+反量化，存在时）约 0.19–0.21s。

### 4.4 判定

**PASS。**

## 5. 性能与资源

### 5.1 命令

```bash
cd /run/media/pikasphere/0DF019CA0DF019CA/Projects/MiniLM-JS/MiniYuanYuan-Web

# Node 24 CPU（冷加载 / 100 token 预填 / 32 token 解码 / RSS）
node --expose-gc --experimental-strip-types tests/bench.mjs \
  --json /tmp/bench-node.json

# Chrome headless（100 token 预填 / 32 token 解码；同时跑 E2E/index）
BENCH=1 ./tests/e2e-chrome.sh
```

### 5.2 数字

| 项 | 目标 | Node 24 | Chrome 157 headless | 判定 |
|---|---:|---:|---:|---|
| 冷加载（下载+反量化+预热） | ≤8 s | **0.299 s**（read 24ms + dequant 161ms + init 3.2ms + warmup 110ms） | **0.20 s**（index ready `info.loadSec=0.203`；E2E `load_sec` 0.32 含生成） | PASS |
| 预填 | 100 token ≤15 s，带进度 | **2.898 s / 100 token**，`onProgress` 2 次 | **2.65–2.73 s / 100 token** | PASS（进度见风险 R2） |
| 解码 | ≥8 tok/s | **23.73 tok/s**（32 token / 1.349 s） | **22.4–24.9 tok/s**（32 token） | PASS |
| 内存 | ≤512 MiB | **RSS 265.7 MiB**（heap 5.0 MiB，arrayBuffers 139.0 MiB） | `performance.memory` **159–275 MiB**；页面 renderer `ps` RSS **338–454 MiB**（多次 100-token bench） | PASS（页面口径；见 §5.3） |

> 冷加载的“下载”是 loopback HTTP；15.6 MB 权重在本机几乎不占时间，主要成本是 121 MB FP32 反量化分配（Node 161 ms）和首次 warmup（110 ms）。Chrome `loadSec` 不包含 warmup，故比 Node 的 0.299s 略小；若把首次 100-token 预填也算进“到首 token”，Chrome 为 0.20 + 2.73 = **2.93 s**，仍远小于 8 s。

### 5.3 内存口径

- **Node**：`process.memoryUsage().rss=265.7 MiB`，其中 `arrayBuffers=139.0 MiB`（FP32 权重 121.4 MiB + KV/缓冲），heap 仅 5.0 MiB。加载前基线 81.6 MiB。
- **Chrome**：100-token bench 的 `performance.memory.usedJSHeapSize` 在 **159–275 MiB** 间（较高一次 288,735,122 B=275.4 MiB；较低一次 158,787,923 B=151.4 MiB，取决于 GC/进程状态）；页面 renderer 的 `ps` RSS 在 **338–454 MiB**（338 MiB 的一次为 345,944 KiB；较高一次 464,740 KiB=453.8 MiB），同一 renderer 承载 page+worker，低于 512 MiB。
- **Chrome 整个进程树**（browser + GPU + network + 多个扩展 renderer）实测约 **1,640–1,761 MiB（约 1.6–1.72 GiB）**；这是 Chromium 浏览器基线/扩展/共享内存，不是页面工作集。若验收方把整棵进程树都算进 512 MiB，则该项不达标；按“页面到可对话”的口径则达标。此边界必须在结论中保留，不能把 453.8 MiB 说成整个浏览器只占 454 MiB。
- `performance.memory` 在纯 index 页面只显示主线程约 1–1.6 MiB（Worker 不在主线程 heap 内），因此不能单独用它判断模型内存；本文用 bench 页的 159–275 MiB + renderer RSS 338–454 MiB 交叉核对。

### 5.4 瓶颈结论

1. **matvec 内层 + 内存带宽是主瓶颈**：`model.ts` 的 `linearT()` 对 decode（rows=1）执行 `for c (in) → for o (out)`，每次 decode 要流式读约 **121.4 MB FP32 权重**。23 tok/s 对应约 **2.8 GB/s** 的有效权重带宽，已接近本机 Node 单线程标量循环的带宽/发射上限；Chrome 与 Node 的 22–24 tok/s 基本一致，说明不是浏览器 API 差异，而是同一标量 GEMV 代码。
2. **预填 100 token 的 2.9s** 主要来自 100 次 matvec + 注意力 O(T²)（114 token 的 RAG 压力 prompt 在 E2E 里约 4s/16 step）。`prefill` 按 64 token 分块，Node 的 `onProgress` 只收到 2 次回调；进度粒度较粗，但满足“有进度”。
3. **GC/分配不是主瓶颈**：`RuntimeModel` 的 activation/scratch 全部预分配，decode 不分配新数组；Node `heapUsed` 只有约 5 MB，耗时在加载后稳定。主要分配发生在 `buildWeights()`（121 MB）和 15.6 MB `weights.bin`/中间 `Uint8Array`，属于一次性成本。
4. **浏览器内存接近上限**：较高一次 453.8 MiB 的页面 renderer 距 512 MiB 只剩约 58 MiB；移动端/Safari 的 worker 内存限制更严，2.5bpp 包虽只有 15.6 MB 下载，但 FP32 反量化后 115.7 MiB 是主要风险。

### 5.5 判定

**PASS（页面口径）**：冷加载、预填、解码、页面内存均达标；整棵 Chrome 进程树超 512MB 的边界已在 §5.3 明示。

## 6. 纯前端合规

### 6.1 静态扫描

```bash
./tests/check_frontend.sh
```

输出：

```text
PASS [no external script/link/src]
PASS [no backend API path]
PASS [no absolute external fetch]
PASS [no CDN dependency]
PASS [default manifest relative]
前端合规检查：PASS（无后端 API / CDN / 外域资源；仅同源 manifest/weights/tokenizer）
```

检查范围：`web/index.html`、`web/app.js`、`src/runtime/*.ts`、`src/worker-entry.ts`、`src/worker-mock.ts`。

- 无 `<script src="http...">`、`<link href="http...">`、外部 iframe。
- 无 `/api/`、`/v1/chat`、`chat/completions`、`localhost:端口`；`fetch()` 只接受传入的 manifest/weights/tokenizer URL，页面侧传入的是 `new URL(相对路径, baseURI)`。
- 无 `unpkg/jsdelivr/cdnjs`。
- `index.html` 有两条 `<a href="https://...">`：一条 CC BY-NC 4.0、一条上游 Deng 仓库，仅作为**许可署名链接**，不是资源加载，不产生网络请求；这不违反“无后端/无 CDN”。

### 6.2 断外网验证

```bash
HOST_RULES='MAP * ~NOTFOUND, EXCLUDE 127.0.0.1' MODE=index \
  ./tests/e2e-chrome.sh
```

Chrome 用 `--host-resolver-rules` 把除 `127.0.0.1` 外的所有域名解析为失败；结果：

```text
mode: index
passed: true
ready: true
status: 就绪 · cpu
consoleErrors: []
```

说明页面不依赖任何外网/CDN；所有请求都是 `http://127.0.0.1:<port>/` 同源静态文件。

### 6.3 请求清单（E2E 日志）

```text
GET /tests/e2e.html
GET /dist/worker.js
GET /model/30.34m_moe_modeb_2.5bpp/manifest.json
GET /model/30.34m_moe_modeb_2.5bpp/weights.bin
GET /model/30.34m_moe_modeb_2.5bpp/tokenizer.json
GET /favicon.ico  (404，浏览器自动请求；已过滤)
```

无任何 `/api` 请求。

### 6.4 判定

**PASS。**

## 7. 与 native 的差异、发现及修复

### 7.1 数值差异来源

1. **ref 是 float16**：`ref/logits.bin` 按契约存 float16，运行时 logits 是 FP32；0.0039 的 max-abs 基本就是 float16 在 logit 量级（±8）上的舍入步长。不是量化权重误差。
2. **FP32 累加顺序**：TS 的标量 `for c` 累加与 PyTorch CPU 的 GEMV 内核顺序不同，逐层误差在 1e-4 量级；到 logits 仍只有 0.004。
3. **GELU 近似**：`model.ts` 用 Abramowitz-Stegun 7.1.26 的 erf 近似（最大误差 1.5e-7），对 logits 的影响可忽略。
4. **权重反量化本身是 bit-exact 的**：导出器 `--self-check` 用 `container.dequantize_packed` 对 `weights.bin` 重建 120 层；本验收抽查 `layers.0.q_proj/k_proj` 的 TS dequant 与 Python 结果 max-abs=0.0、全元素相等。
5. **CE 的 1.2e-6 差** 是上述 FP32 顺序 + float32 logsumexp 的正常数值差；top-1 完全一致。

### 7.2 F1：MoE 每层独立 router（已修复，影响数值）

- 现象：初版运行时 `buildWeights()` 每个 MoE 组只取 `model.layers.${g * share}.moe_router.proj.weight`，g=3 时 L6/L7 共用 L6 的 router（g=4 时 L8/L9 共用 L8）。上游 `MoEBlock` 是 **每层独立 `moe_router`**，manifest 也确实有 `layers.6/7/8/9.moe_router.proj.weight` + 4 个 `expert_bias`。
- 最小复现：
  - `RuntimeModel.prefill([2,5,606,341,4,6])`，逐层记录 `this.x` 与 quantized NativeEngine 对比：L0–L6 max-abs ≈1.7e-4，**L7 跳到 0.12、L9 到 0.29**；
  - 贪心首步 logits max-abs ≈0.96，前 6 token 相同，step 6 起 ref `565...` vs runtime `5445...`。
- 修复：`dequant.ts` 的 `LayerWeight` 改为每层携带 `router`/`expertBias`；`model.ts` 的 `moeForward(layer)` 用该层自己的 router。修复后 §2 全绿。
- **回归风险**：这是数值正确性的关键路径。任何“按 FFN 组共享 router”的重构都会让 §2 失败；`tests/test_runtime.mjs` 的 real-model parity 与本文的 `verify_parity.mjs` 都应保留。

### 7.3 F2：预填 phase 无进度事件（已修复，2026-12-01 15:35 由 lead 收口）

**验收时**：`src/runtime/worker.ts` 的 `runGenerate()` 调用 `generate()` 时没有传 `onPrefill`，而 `generate()` 已支持 `hooks.onPrefill`。因此：

- Node 直接调用 `RuntimeModel.prefill({onProgress})` 有进度（bench 中 2 次回调）；
- Chrome Worker 协议只发 download/dequant/ready，**预填 100 token 的约 2.8s 页面没有进度更新**，与验收目标“预填带进度”有差距；
- 数值/时间目标不受影响。

**收口修复（lead 直接改，已复验）**：

- `src/runtime/worker.ts`：`runGenerate()` 的 hooks 增加 `onPrefill`，转发 `{type:"progress", phase:"prefill", loaded, total}`；
- `web/app.js`：`handleProgress()` 识别 `phase==="prefill"`，状态栏显示“预填提示 x / y（z%）”，完成后显示“预填完成（N token），开始生成…”；
- `docs/web_format.md` §7 协议补 `prefill` phase（归 `generate` 请求，`loaded/total`=已预填/总提示 token 数）。
- 复验：`node --test tests/test_runtime.mjs` 22 pass / 2 skip、`./tests/e2e-chrome.sh` 全绿；Chrome 实测一次长提示生成，状态栏出现 **“预填提示 64 / 268（24%）”**。

### 7.4 F3：`--dump-dom` 无法等待 Worker（测试方法差异）

见 §4.2；这是 Chrome headless 的 virtual-time 行为，不是页面 bug。`e2e-chrome.sh` 用 CDP 轮询，结果可复核。

## 8. 风险清单

| ID | 风险 | 影响 | 缓解/建议 |
|---|---|---|---|
| R1 | **MoE router 必须每层独立** | 若回退/误改，贪心序列与 CE 立即错（§7.2） | 保留 `verify_parity.mjs` + `test_runtime.mjs` real-model parity；review `dequant.ts` 的 router 字段 |
| R2 | **预填无进度** | 100 token 预填约 2.8s 页面静默；不满足“带进度” | worker 接 `onPrefill`，UI 显示 `phase=prefill`（§7.3） |
| R3 | **内存接近 512 MiB** | 页面 renderer 最高约 454 MiB；移动端/Safari 更严，可能 OOM | 后续可做 FP16 权重/分块反量化/WebGPU；至少保留低内存模式 |
| R4 | **仅 Chrome 验证** | Safari/Firefox 的 module worker、ES2020、`performance.memory` 差异未测 | 增加 Safari/Firefox smoke；确认 worker + `fetch` 同源路径 |
| R5 | **CPU 标量 GEMV** | 23 tok/s 是桌面 Node/Chrome；手机可能 <8 tok/s | 优化 `linearT` 内层（4 路展开/分块）、可选 WebGPU；不要用 512MB 目标掩盖移动端 |
| R6 | **E2E 不能用 dump-dom 等 Worker** | 验收脚本若只用 `--dump-dom` 会误判 FAIL | 使用 `tests/e2e-chrome.sh`（CDP）；`--virtual-time-budget` 仅等页面 timer |
| R7 | **NC 许可与数据** | `model/`、`ref/`、30 行 val 语料是 CC BY-NC 4.0 衍生品；不能按 Apache-2.0 提交/分发 | `model/` 随仓库以 CC BY-NC 4.0 分发（包内许可 + NOTICE）；`ref/` 被 `.gitignore` 排除；`extract_val_rows.py` 只写 `/tmp`，测试后清理；分发保留 NOTICE/许可 |
| R8 | **测试依赖上游/权重/夹具** | 新环境没有 `model/`、`ref/`、`corpus/raw` 时无法跑 CE | 先运行 `tools/export_web_model.py`；CE 需上游 `corpus/raw` + torch venv；文档已给命令 |
| R9 | **`performance.memory` 只覆盖主线程** | 单独用它会把 276 MiB 模型误读成 1 MiB | 用 Node `process.memoryUsage()`、Chrome bench `performance.memory` + renderer `ps` RSS 交叉验证（§5.3） |
| R10 | **favicon 404** | 浏览器自动请求 `/favicon.ico`；Chrome log 会有一条 404 | 不属于页面资源错误；`e2e-cdp.mjs` 过滤该 URL；可在 stage 放 favicon 彻底消除 |
| R11 | **数值夹具是 float16** | 0.004 的 max-abs 主要是夹具格式；不要把它误归因于量化 | 需要更严时可加 float32 logits 夹具（会增大 ref 体积） |
| R12 | **CE 子集口径** | 30 行 top-1 44.16% 与 447 行 66.59% 不可直接比 | 只比较同 30 行的 native；全量指标以量化报告为准 |

## 9. 复现清单

```bash
cd /run/media/pikasphere/0DF019CA0DF019CA/Projects/MiniLM-JS/MiniYuanYuan-Web

# 0) 前置：模型包/ref 已由导出器生成
#    node --experimental-strip-types 需要 Node 24
#    CE 的 native 基线需要 ../MiniYuanYuan-Deploy/.venv-native/bin/python

# 1) 对拍（约 6s，exit 0）
node --experimental-strip-types tests/verify_parity.mjs --json /tmp/parity_report.json

# 2) CE（首次约 5 分钟；自动抽取 30 行 + native 基线）
node --experimental-strip-types tests/verify_ce.mjs --json /tmp/ce_report.json

# 3) Chrome E2E + index（约 2s）
./tests/e2e-chrome.sh

# 4) Node 性能
node --expose-gc --experimental-strip-types tests/bench.mjs --json /tmp/bench-node.json

# 5) Chrome 性能（100 token 预填 + 32 token 解码）
BENCH=1 ./tests/e2e-chrome.sh

# 6) 纯前端静态检查
./tests/check_frontend.sh

# 7) 断外网 index
HOST_RULES='MAP * ~NOTFOUND, EXCLUDE 127.0.0.1' MODE=index ./tests/e2e-chrome.sh

# 8) 运行时/导出器已有测试
node --experimental-strip-types tests/test_runtime.mjs
../MiniYuanYuan-Deploy/.venv-native/bin/python -m pytest -q tests/test_export_web_model.py
```

预期：1/3/4/5/6/7 exit 0；2 约 287s 后 exit 0；`test_runtime.mjs` 22 pass / 2 skip（CE/性能由本验收覆盖）；导出器 8 pass。

## 10. 最终结论

**总体 PASS。** 30.34M MoE 2.5bpp 浏览器运行时在真实包上：

- 3 条提示 × 16 step 贪心与 native 完全一致，首 4 步 logits max-abs ≤0.0039（目标 0.05），top-8 全 8（目标 ≥7）；
- 30 行留出集 CE 与 native 差 1.21e-6（目标 0.01），top-1 差 0.00pp（目标 1pp）；
- Chrome headless E2E 到达 `E2E-DONE`，8 token 与 ref 一致，index `就绪 · cpu` 且无页面 JS/资源错误；
- Node 0.299s 冷加载、2.898s 预填 100 token、23.73 tok/s 解码、RSS 265.7 MiB；Chrome 0.20s、2.65–2.73s/100 token、22.4–24.9 tok/s、页面 renderer 338–454 MiB（页面口径 ≤512 MiB）；
- 无后端 API / CDN / 外域资源，屏蔽外网后仍可 ready。

**明确未完全满足**：① ~~Worker 预填阶段没有 progress 事件（F2，非数值）~~ —— **已在 2026-12-01 15:35 收口修复并复验**（见 §7.3）；② 若把 Chrome 整个进程树算作“常驻内存”，约 1,640–1,761 MiB 超过 512 MiB（§5.3 的口径边界）；③ 仅验证 Chrome，Safari/Firefox 未测。以上均已在风险清单给出影响与修复建议。

> 版本备注：§1.3 的哈希是验收时点（2026-12-01 15:28）的记录；F2 修复后 `src/runtime/worker.ts` 与 `web/dist/worker.js` 已变化（新 `worker.js` 60,799 B），以当前仓库为准。
