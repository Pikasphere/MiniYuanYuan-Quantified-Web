# 导出器与浏览器模型包（30.34m MoE · 2.5bpp）

`tools/export_web_model.py` 把量化仓库的 packed 产物转换成浏览器可直接 `fetch`
的模型包，并顺手生成 Node/浏览器对拍夹具。格式契约见
[`web_format.md`](web_format.md)；本文只讲用法、字节账、许可与运行时要点。

本仓库随代码分发 `model/30.34m_moe_modeb_2.5bpp/`（15.7 MB，**CC BY-NC 4.0**），
clone 后无需重新导出即可运行；它是上游 MiniYuanYuan 权重的量化衍生品，仅限
非商业使用，包内 `LICENSE-CC-BY-NC-4.0.txt` 与 `NOTICE.md` 必须随包保留。
`ref/` 对拍夹具不入库（`.gitignore` 排除），需要时本地生成。

## 1. 输入与产出

| 输入（只读） | 说明 |
|---|---|
| `../MiniYuanYuan-GSQ-RCO/weights/packed/30.34m_moe_modeb_2.5bpp/` | `meta.json` + `model_quantized.pt`（120 层 INT2/3/4 packed + 54 个未量化张量） |
| `../MiniYuanYuan/weights/m12l_d384_moe_ep3_fp16.pt` | `cfg`、`moe_router.expert_bias`（4 个，量化包未存） |
| `../MiniYuanYuan/corpus/vocab_v2.json` | 8,302 词表 + specials + `max_token_chars=4` |
| `../MiniYuanYuan/corpus/raw/*.jsonl.xz` | 留出 `val-` 行（仅用于 `ref/val_ce.json`） |
| `../MiniYuanYuan-GSQ-RCO/src/` | 只读 import `container` / `adapters` / `data` / `eval`，不复制代码 |

| 产出（默认路径） | 大小 | 说明 |
|---|---:|---|
| `model/30.34m_moe_modeb_2.5bpp/manifest.json` | 50,179 B | 元数据 + 字节索引（120 layers / 58 tensors / tied） |
| `model/.../weights.bin` | 15,562,080 B | 全部张量/码流，4 字节对齐、小端 |
| `model/.../tokenizer.json` | 97,648 B | 8,302 tokens + specials + ws_map |
| `model/.../LICENSE-CC-BY-NC-4.0.txt` | 2,496 B | 上游 LICENSE 原文 |
| `model/.../NOTICE.md` | 937 B | 署名 + 修改声明 |
| `ref/parity.json` | 41,516 B | 3 条提示 × 16 步的 prompt ids / argmax / top-8 |
| `ref/logits.bin` | 796,992 B | float16 `[3,16,8302]` 逐步完整 logits |
| `ref/val_ce.json` | 7,985 B | 30 行 `assistant`-only CE |

模型目录合计 **15,713,340 B ≈ 15.71 MB**（十进制），与运行时 `info.bytes`
的 15.7 MB 口径一致；`weights.bin` 内部无对齐填充（所有 blob 天然 4 字节对齐）。

## 2. 用法

```bash
cd /run/media/pikasphere/0DF019CA0DF019CA/Projects/MiniLM-JS/MiniYuanYuan-Web
PY=../MiniYuanYuan-Deploy/.venv-native/bin/python   # 复用部署仓库的 CPU torch venv

# 全量导出（模型包 + ref 夹具 + 自检）
$PY tools/export_web_model.py

# 只导模型包（runtime 可以先开工）
$PY tools/export_web_model.py --skip-ref

# 只做自检 / 换线程数（默认 1 线程，保证 CE 与 logits 逐位可复现）
$PY tools/export_web_model.py --no-self-check --threads 4
```

可选参数：`--package`、`--upstream`、`--out`、`--ref`、`--val-rows`（默认 30）、
`--steps`（默认 16）、`--skip-ref`、`--no-self-check`、`--threads`。
依赖只有 torch + numpy（`--help` 不需要 torch）。

导出器启动即做一次库存校验：`120 层 + 58 张量 + 1 个 tied = 179`，
必须与上游 `state_dict` 的 179 个键完全一致，否则直接失败。

## 3. 字节账与布局

`weights.bin` 的顺序固定为：**先 120 个量化层（按 name 排序），再 58 个未量化
张量（按 name 排序）**；每个 blob 起始偏移 4 字节对齐（不足补 `0x00`）。字段：

```
layers[i]  : packed[offset,nbytes]  scales[scales_offset,scales_nbytes]  perm[perm_offset,perm_nbytes]|null
tensors[j] : dtype(float16|float32) shape offset nbytes
```

| 区块 | 字节 | 占比 | 说明 |
|---|---:|---:|---|
| packed 码流（120 层） | 8,226,816 | 52.9% | INT2: 88 层 / INT3: 7 层 / INT4: 25 层，G64 |
| scales（float16） | 847,872 | 5.4% | `[rows, cols/64]`，act-order 层按 `W[:,perm]` 列序 |
| perm（int32） | 53,760 | 0.35% | 25 层 × `cols`，见 §4 |
| 未量化张量 | 6,433,632 | 41.3% | embed 6,375,936 + 12 层 Norm/Router + 4 个 expert_bias(96 B) |
| **合计** | **15,562,080** | 100% | 无 padding |

参数量口径：量化层 27,131,904 参数（2.4257 bpp，含 scales 口径 2.6757 bpp），
加 embed `8302×384`，模型唯一参数 30,339,456。

**反量化后内存**（运行时建议口径）：

| 项 | 大小 |
|---|---:|
| 量化层反量化为 float32 | 103.5 MiB |
| embed / lm_head（tie，单份）float32 | 12.2 MiB |
| Norm + Router + expert_bias | < 0.1 MiB |
| 权重合计 | ≈ 116 MiB |
| 单次 prefill 的 logits `[1088, 8302]` float32 | ≈ 34.5 MiB |

浏览器预算 512 MB 内可放下「权重 f32 + KV cache + 一块 logits 缓冲」。

**未量化张量清单**：`tensors` 共 58 条 = 54 个存储张量（embed、12×4 个 Norm、
4×`moe_router.proj`、final norm）+ 4 个 `moe_router.expert_bias`。契约里的
“55 个 unquantized”是 `container` 恢复 tied 之后的口径（含 `lm_head.weight`），
按“tied 只存一份”的规则它不重复进 `weights.bin`，由 `manifest.tied` 指回
`model.embed_tokens.weight`；因此 120 + 58 + 1 = 179，与上游 state_dict 一一对应。

## 4. 运行时必须知道的三件事

1. **25 个 act-order 层就是全部 4-bit 层**（`bits==4` 与 `perm!=null` 集合完全
   相同，25/120）。反量化这些层时 qcodes 保持原列序、scales 按 `W[:,perm]`
   分组：必须先求逆置换 `inv[perm[j]]=j`，再取 `scale[r, inv[c]//64]`；
   perm 只有 53,760 B（0.35%），但漏掉它这 25 层会整层错乱。
2. **scales 是 float16**（不是 bf16/f32），布局 `[rows, cols/64]`；2/3-bit
   层没有 perm，直接 `scale[r, c//64]`。
3. **`tied`**：`lm_head.weight` 不单独存，指向 `model.embed_tokens.weight`；
   LM head 就是 `hidden @ embedᵀ`（float16 权重，前向里转 float32 累加）。

其余：所有多字节数据小端；`layers[].offset` 以字节计；`tensors[].dtype` 只有
`float16`（embed/Norm）与 `float32`（router proj / expert_bias）；`config` 是上游
`checkpoint["cfg"]` 原样（含 `attn_backend`、`grad_checkpoint` 等运行时无关键）。

## 5. ref/ 夹具

### parity（贪心对拍）

3 条提示：`你好`、`用一句话解释什么是量化。`、约 112 字资料 +
`这段资料讲了什么？`。生成方式与部署 native 引擎同源（同一份反量化权重、同一
`forward_tokens`），但**关闭** repetition penalty（1.0）与 n-gram 封禁（0），
`temperature=0` 纯 argmax，且**固定跑满 16 步**、不因 `<eos>/<sep>` 早停——
浏览器对拍时也要关闭早停，才能逐 token 完全一致。

`ref/logits.bin` 为 float16 `[3,16,8302]`，元素偏移
`((prompt*16)+step)*8302`；float16 的 argmax 与夹具 `tokens` 一致，top-8 直接
取自同一步的 float32 logits（保留 5 位小数）。

### val_ce（留出集 CE）

沿用 native 引擎口径：`corpus/raw/*.jsonl.xz` 里 `id` 以 `val-` 开头的行，
按分片名排序、每片取 2 条、共 30 行；`max_len=1088`；只对 `assistant` 段
（`labels != -100`）按一位偏移（`logits[:-1]` vs `labels[1:]`）计 token 级 CE。
本次唯一种子是数据选择顺序（无随机），`batch_size=1`、单线程，因此可逐位复算。

| 指标 | 值 |
|---|---:|
| 行数 | 30 |
| loss tokens | 4,359 |
| loss_sum | 12,721.920639038086 |
| **CE** | **2.918541** |
| PPL | 18.5143 |

（30 行是前 15 个分片各 2 条，分片按文件名排序，因此偏向历史/人物类
低资源分片，数值高于全量 22 分片×24 条的 2.1238，属预期。）

## 6. 自检与测试

导出器末尾默认执行 `weights.bin` 级重建自检（`--no-self-check` 可跳过）：

```
layers: 120    tensors: 58    perm_layers: 25
bit_exact_mismatches: 0
val_ce_recomputed: 2.918541096361112   val_ce_fixture: 2.918541096361112
val_ce_max_row_delta: 0.0
parity_token_mismatches: 0
```

即：从 `weights.bin` 重新反量化 120 层与 `container.dequantize_packed` **逐元素
bit-exact**（含 25 个 perm 层），并用重建模型复算 30 行 CE 与 16 步贪心，Δ 全为 0。

pytest（需要先导出；产物缺失时整组 skip 而非失败）：

```bash
$PY -m pytest -q tests/test_export_web_model.py     # 8 passed
```

覆盖：manifest 区间自洽（对齐/重叠/填充/nbytes/唯一性）、179 键覆盖、120 层
bit-exact、tokenizer 与上游一致、val_ce Δ=0、parity 自洽与重建模型复现。

## 7. 许可

* 导出器、测试、文档：**Apache License 2.0**（与上游 GSQ、RCO、GSQ-RCO 同许可）。
* `model/`、`ref/` 是 MiniYuanYuan（Deng，CC BY-NC 4.0）的量化衍生品：
  **仅限非商业使用**；`NOTICE.md` 记录原作者、上游链接、量化方法与修改声明，
  `LICENSE-CC-BY-NC-4.0.txt` 为上游许可原文。不得把它按 Apache-2.0 授权再分发，
  也不得与 Apache-2.0 代码打成一个包按 Apache-2.0 发布。
