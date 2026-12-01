# 浏览器端引擎选型（2026-12-01）

结论先行：**没有现成引擎能直接吃我们的 2.5bpp 包**。要么换成标准架构 + 标准
量化格式（体积/精度双输），要么把前向与反量化自己写一遍。我们选后者：
**自研精简 TS 引擎（改写自 `MiniYuanYuan-Deploy` 的 native 引擎前向），
CPU 优先、Worker 隔离、保留 2.5bpp 原样下载**。

## 候选与判定

| 候选 | 能不能跑我们的模型 | 关键阻塞 | 判定 |
|---|---|---|---|
| `transformers.js`（HuggingFace） | 不能直接跑 | 模型必须是 ONNX（且需符合 HF 的输入/输出命名约定）；自定义架构要导出 ONNX 并写新 pipeline；2/3-bit packed + perm 不在 ONNX 标准算子内 | 只借鉴 Worker/生成循环结构 |
| `WebLLM`（MLC） | 不能直接跑 | 模型需先用 MLC/TVM 编译出 `model_lib`（WebGPU kernel + wasm），自定义架构 = 写 TVM codegen | 只借鉴 Worker/WebGPU 调度 |
| `wllama`（llama.cpp WASM） | 不能直接跑 | GGUF 只认 llama.cpp 内建架构；要支持 BiCrossGateFFN+MoE 得改 C++ 再编 wasm | 否 |
| `onnxruntime-web` | 理论上可，但代价大 | 2/3-bit + act-order perm 需在 ONNX 图里用 Gather/LUT 拼出来；每 token 反量化 27M 权重，或者导出 60 MB fp16 ONNX | 否（体积/复杂度） |
| `gopherllm-wasm`（纯 Go WASM + WebGPU Q4_K/Q6_K matvec） | 否 | 量化格式与架构都是 llama.cpp 系 | 参考其"标量 kernel + 可选 WebGPU"的分层 |

参考：[transformers.js 自定义 pipeline 的条件](https://huggingface.co/datasets/John6666/forum1/blob/main/transformer_js_custom_pipeline_1.md) ·
[WebLLM 需要 MLC 编译的模型库](https://llm.mlc.ac.cn/docs/deploy/webllm.html) ·
[ONNX Runtime Web 自定义 op 讨论](https://github.com/microsoft/onnxruntime/discussions/22991) ·
[gopherllm-wasm](https://pkg.go.dev/github.com/SimonWaldherr/GopherLLM/cmd/gopherllm-wasm)

## 为什么自研反而最短

* 架构只有 6 种算子：RMSNorm、RoPE、GQA 注意力、BiCrossGateFFN、MoE 路由、
  tied LM head —— 全部是 30 行以内的张量运算，`moxing/model_moe.py` 就是规格。
* 权重已经是 2.426 bpp（15.7 MB），浏览器端一次性反量化成 float32（约 120 MB）
  比"导出 60 MB fp16 ONNX"更省下载；30M 参数在 JS 里做 GEMV 完全够用。
* 自定义 tokenizer 是 4 字符最长匹配（8,302 词），无 BPE 依赖，纯 JS 200 行。
* CPU 路径在所有浏览器可用（含 Safari/Firefox），WebGPU 作为可选加速，
  不阻塞首版交付。

## 首版路线

1. `tools/export_web_model.py`：读 30.34m 2.5bpp 包 + 上游 expert_bias，
   产出 `manifest.json`/`weights.bin`/`tokenizer.json`/对拍夹具（格式见
   `docs/web_format.md`）。
2. `src/runtime/`：TS 实现 loader（fetch + 反量化）、tokenizer、forward、
   KV cache、采样、生成循环；Node 24 直接跑 `.ts` 做单测。
3. `web/`：纯静态页面 + Web Worker；`scripts/build.sh` 用 esbuild 打包；
   `python3 -m http.server` 即可托管，无后端。
4. 可选 `src/runtime/webgpu.ts`：把 GEMV 换 WGSL kernel（float16 storage），
   仅在 `navigator.gpu` 可用且开关打开时启用。

## 借鉴清单（改写为主）

* Web Worker + postMessage 流式协议：WebLLM/wllama 的通用做法；
* 生成循环（KV cache、温度/top-p/重复惩罚、增量解码）：直接改 `native_engine.py`；
* 零构建 Web UI 风格（SSE 之外的纯前端版）：复用 `MiniYuanYuan-Deploy/web/`；
* 反量化/位布局：直接照 `packing/bitpack.py` 规格重写，不引依赖。
