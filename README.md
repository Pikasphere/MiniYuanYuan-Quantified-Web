# MiniYuanYuan-Web · 30M 2.5bpp 纯前端推理引擎

在浏览器里直接跑 **MiniYuanYuan 30.34M MoE 的 GSQ-RCO Mode-B 2.5bpp 量化包**
（2.426 bpp，weights.bin 15.56 MB），零后端、零 WASM 依赖：下载 → 反量化 → 前向 →
流式生成，全部在页面本地完成。模型下载、反量化、前向计算都在 Web Worker 内，
页面只做 UI 与消息传递。

状态：**已完成并通过独立验收**（2026-12-01）。规格见
[`docs/web_format.md`](docs/web_format.md)，选型见 [`docs/engine_survey.md`](docs/engine_survey.md)，
独立验收报告（对拍/CE/E2E/性能/风险）见 [`docs/verification.md`](docs/verification.md)。

## 验收结果（摘要）

| 项 | 目标 | 实测 |
|---|---|---|
| 3 条提示贪心对拍（16 step） | token 完全一致，首 4 步 logits max-abs ≤ 0.05 | 48/48 token 一致，logits max-abs 0.0030–0.0039，top-8 全 8 |
| 30 行留出集 CE | 与 native Δ ≤ 0.01 | 2.918542 vs 2.918541（Δ=1.2e-6），top-1 同集一致 |
| Chrome headless E2E | `E2E-DONE`，8 token 与 ref 一致，无 console 错误 | 8/8 一致；index `就绪 · cpu`，console 干净 |
| 冷加载 | ≤ 8 s | Node 0.30 s / Chrome 0.20 s |
| 预填 100 token（带进度） | ≤ 15 s | Node 2.90 s / Chrome 2.65–2.73 s，UI 显示 `预填提示 x / y` |
| 解码 | ≥ 8 tok/s | Node 23.7 tok/s / Chrome 22.4–24.9 tok/s |
| 内存 | 页面工作集 ≤ 512 MiB | Node RSS 265.7 MiB；Chrome 页面 renderer 338–454 MiB（整棵进程树另计，见验收 §5.3） |
| 纯前端合规 | 无后端 API / CDN，断外网可跑 | 静态扫描全 PASS；屏蔽外网后仍 ready |

## 为什么不是 transformers.js / WebLLM

它们要求 ONNX / MLC-TVM 编译产物，装不下自定义的 `BiCrossGateFFN` 共享 FFN +
MoE 架构和自研 INT2/3/4 packed 格式。本引擎直接按上游 PyTorch 前向重写，
保留 2.5bpp 原样下载，是这几条路线里体积与精度代价最小的。

## 目录

```
tools/export_web_model.py     # 量化包 -> 浏览器包（manifest.json + weights.bin + tokenizer.json）+ ref/ 夹具
model/30.34m_moe_modeb_2.5bpp # 导出产物（CC BY-NC 4.0，随仓库分发，可直接跑）
src/runtime/                  # TS 运行时：dequant / tokenizer / model / sampler / generate / worker
src/worker-entry.ts           # 真实推理 Worker 入口（esbuild 打包为 web/dist/worker.js）
web/                          # 纯静态页面（index.html + app.js + styles.css）
scripts/                      # build.sh（esbuild 打包）、serve.sh（静态托管）
tests/                        # Node 单测 + 对拍/CE/bench + 浏览器 E2E（CDP）
docs/                         # web_format / engine_survey / export / web_ui / verification
```

## 快速开始

需要：Node ≥ 24（运行 `.ts` 走原生类型剥离）、Python 3（静态托管）；Chrome 仅 E2E 需要。
模型包 `model/30.34m_moe_modeb_2.5bpp/`（15.7 MB，CC BY-NC 4.0）已随仓库提供，clone 后无需重新导出即可实际推理。

```bash
# 1) 安装打包依赖（只装 esbuild，运行时零依赖）
npm install

# 2) 打包 Worker（web/dist/worker.js、worker-mock.js、e2e-main.js）
./scripts/build.sh          # MINIFY=1 ./scripts/build.sh 可压缩

# 3) 静态托管（web + tests + model 软链，无 COOP/COEP）
./scripts/serve.sh          # http://127.0.0.1:8010/
```

可选：从量化产物重新导出模型包（需要 MiniYuanYuan-GSQ-RCO 与上游权重，只读）：

```bash
../MiniYuanYuan-Deploy/.venv-native/bin/python tools/export_web_model.py
# 默认读 ../MiniYuanYuan-GSQ-RCO/weights/packed/30.34m_moe_modeb_2.5bpp，覆盖 model/ 并生成 ref/
```

没有模型文件时：打开 `http://127.0.0.1:8010/?mock=1`，用内置逐字回显假引擎演示 UI。

## 测试与验收

```bash
node --test tests/test_runtime.mjs                 # 24 项：反量化/分词/前向/采样/协议
node --experimental-strip-types tests/verify_parity.mjs   # 贪心对拍（约 6 s）
node --experimental-strip-types tests/verify_ce.mjs       # 30 行 CE 对拍（约 5 min，需 native venv）
./tests/e2e-chrome.sh                              # Chrome headless E2E（E2E 页 + index ready）
node --expose-gc --experimental-strip-types tests/bench.mjs  # Node 性能
BENCH=1 ./tests/e2e-chrome.sh                      # Chrome 性能基准
./tests/check_frontend.sh                          # 纯前端静态检查（无外域/无后端 API）
```

> E2E 用 CDP 轮询 `document.title`，**不要**用 `--dump-dom --virtual-time-budget`：
> 虚拟时间不等待 Worker 的 fetch(weights.bin)，会提前 dump 到 `E2E-RUNNING`。

## 已知限制

- 只在 Chrome 157 验证；Safari / Firefox 未测（module worker、`performance.memory` 有差异）。
- 预填 100 token 约 2.7 s（CPU 标量 GEMV，受内存带宽限制）；页面显示分块进度。
- 反量化后 FP32 权重 115.7 MiB，Chrome 页面 renderer 最高约 454 MiB；移动端内存限制更严。
- 只有 CPU 后端；WebGPU/FP16 权重与更快的 matvec 是后续优化方向。

## 许可

* 工程代码（`src/`、`tools/`、`scripts/`、`tests/`、`web/`、`docs/`）：
  **Apache License 2.0**（见 [LICENSE](LICENSE)），与上游 GSQ、RCO、GSQ-RCO
  同许可；第三方署名与修改声明见 [NOTICE](NOTICE)，目录映射与 Apache §4
  义务见 [LICENSING.md](LICENSING.md)。
* `model/`、`ref/` 下的权重、词表与评测夹具是 MiniYuanYuan（CC BY-NC 4.0）
  的量化衍生品：**仅限非商业使用**，署名与修改声明见导出包内
  `LICENSE-CC-BY-NC-4.0.txt` 与 `NOTICE.md`。本仓库随代码附带了
  `model/30.34m_moe_modeb_2.5bpp/`（15.7 MB，CC BY-NC 4.0）以便 clone 后直接
  运行；`ref/` 评测夹具不入库。不得按 Apache-2.0 授权再分发，也不得把整个
  仓库（含 `model/`）当作单一 Apache-2.0 作品发布。
* 构建期唯一依赖 esbuild（MIT，devDependency，仅用于打包，不随运行时分发）。
