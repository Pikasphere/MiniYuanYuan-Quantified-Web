# MiniYuanYuan Web 模型包格式（miniyuanyuan-web/1）

本文件是 **导出器（Python）** 与 **浏览器运行时（TS）** 之间的唯一契约。两边实现
都必须以本文件为准；任何字段改动先改这里，再同步导出器、运行时与夹具。

适用范围：`MiniYuanYuan-GSQ-RCO/weights/packed/30.34m_moe_modeb_2.5bpp`
（GSQ-RCO Mode-B 2.5bpp，2.426 bpp，G64，INT2/3/4 混合，含共用 FFN 与 MoE 专家）。
架构定义以上游 `moxing/model_moe.py` + `model_p4.py` + `model_arena.py` 为准。

## 1. 目录结构

```
model/30.34m_moe_modeb_2.5bpp/
├── manifest.json      # 全部元数据 + 字节索引（UTF-8）
├── weights.bin        # 全部张量按 manifest 偏移拼接的小端二进制
├── tokenizer.json     # 词表（8302 tokens + specials + 空白映射）
├── LICENSE-CC-BY-NC-4.0.txt
└── NOTICE.md
```

`weights.bin` 中每个张量的 `offset` 必须 4 字节对齐（不足补 0），便于 JS 端用
`Float32Array` / `Uint16Array` 直接视图。

## 2. manifest.json

```jsonc
{
  "format": "miniyuanyuan-web/1",
  "model_key": "30.34m_moe",
  "created_at": "2026-12-01T...Z",
  "quant": {
    "method": "OBQ+RCO+GSQ Mode-B 2.5bpp G64",
    "bpp": 2.425724637681159,
    "group_size": 64,
    "bits_histogram": {"2": 88, "4": 25, "3": 7},
    "num_layers": 120
  },
  "config": {                       // 上游 checkpoint["cfg"] 原样
    "arch_type": "std_gqa_bicross_moe", "vocab_size": 8302, "hidden_size": 384,
    "num_hidden_layers": 12, "num_attention_heads": 12, "num_key_value_heads": 2,
    "head_dim": 32, "intermediate_size": 1152, "ffn_share_group": 2,
    "moe_groups": [3, 4], "num_experts": 6, "moe_top_k": 2,
    "moe_intermediate_size": 384, "max_position_embeddings": 1088,
    "rope_theta": 1000000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": true,
    "qbilinear_act1": "gelu", "qbilinear_act2": "silu", "eos_token_id": 3
  },
  "layers": [
    {
      "name": "model.layers.0.self_attn.q_proj",
      "bits": 4, "group_size": 64, "shape": [384, 384],
      "offset": 0, "nbytes": 73728,                     // packed uint8 [rows, packed_row_bytes]
      "scales_offset": 73728, "scales_nbytes": 4608,    // float16 [rows, cols/group_size]
      "perm_offset": 78416, "perm_nbytes": 1536         // int32 [cols]；null 表示无 act-order
    }
  ],
  "tensors": [
    {"name": "model.embed_tokens.weight", "dtype": "float16", "shape": [8302, 384],
     "offset": 0, "nbytes": 6375936},
    {"name": "model.layers.0.input_layernorm.weight", "dtype": "float16", "shape": [384], ...},
    {"name": "model.layers.6.moe_router.proj.weight", "dtype": "float32", "shape": [6, 384], ...},
    {"name": "model.layers.6.moe_router.expert_bias", "dtype": "float32", "shape": [6], ...}
  ],
  "tied": {"lm_head.weight": "model.embed_tokens.weight"},
  "license": {
    "name": "CC BY-NC 4.0", "spdx": "CC-BY-NC-4.0",
    "url": "https://creativecommons.org/licenses/by-nc/4.0/",
    "attribution": "Deng (https://github.com/deng-cn/MiniYuanYuan)",
    "commercial_use": false,
    "modification": "经 GSQ-RCO 量化修改"
  }
}
```

字段约定：

* `layers` 与 `tensors` 两个列表都按 `name` 唯一，覆盖模型**全部**权重；
  量化包 `layers` 里的 120 个线性层 + `unquantized` 55 个张量 +
  上游 checkpoint 的 4 个 `moe_router.expert_bias`（float32，量化包未存，
  必须从上游 `weights/m12l_d384_moe_ep3_fp16.pt` 的 `model.` 前缀状态字典补齐）。
* `tied` 中的目标名只出现一次（`tensors` 里不重复存 `lm_head.weight`）。
* `perm` 为 null 时 `perm_offset`/`perm_nbytes` 也写 null。
* 所有多字节整数/浮点一律小端。

## 3. 量化码反量化（与 `packing/bitpack.py` 严格一致）

**布局**（`bits` → 每字节码数/存储组）：

| bits | 每存储组 | 语义 |
|---|---|---|
| 4 | 2 码/字节 | `u = b & 0x0F`, `u2 = (b >> 4) & 0x0F`；`q = u - 8`，`w = q * scale` |
| 2 | 4 码/字节 | `u_i = (b >> (2*i)) & 0x03`；`q = u - 2` |
| 3 | 8 码/3 字节 | `v = b0 \| b1<<8 \| b2<<16`；`u_i = (v >> (3*i)) & 0x07`；`q = u - 4` |
| ternary | 5 码/字节 | `v = b`，`u_i = (v // 3^i) % 3`；`q = u - 1` |

**行宽**：`packed_row_bytes = ceil(cols / codes_per_group) * bytes_per_group`；
行尾用中性码 `q=0`（即 `u=offset`）补齐，反量化时按 `cols` 截断丢弃。
`offset = bits==2 ? 2 : bits==4 ? 8 : bits==3 ? 4 : 1`（ternary）。

**scale**：`scales` 为 float16 `[rows, cols/group_size]`，`cols % group_size == 0`
（本包恒为 64）。无 perm 时 `w[r,c] = q[r,c] * scales[r, c // g]`。

**perm（act-order）**：qcodes 保持原始列序，scales 按 `W[:, perm]` 的列序分组。
反量化时先求逆置换 `inv[perm[j]] = j`，再 `scale_col[c] = scales[r, inv[c] // g]`。

伪代码：

```ts
function dequantRow(bytes: Uint8Array, bits: number, cols: number): Int8Array // 见上表
for (r of rows) for (c of cols) {
  s = perm ? scales[r][inv[c] / g] : scales[r][c / g];
  w[r][c] = qcodes[r][c] * s;
}
```

导出器必须提供 **`weights.bin` 级**的重建自检：从 weights.bin 重新反量化 120
个线性层，与 `container.dequantize_packed` 的结果逐元素相等（bit-exact），并
用重建权重跑一遍原生引擎留出集 CE，确认 Δ 为 0。

## 4. tokenizer.json

```jsonc
{
  "tokens": ["<pad>", "<unk>", "<bos>", ...],     // 8302 个，顺序即 id
  "specials": {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "<sep>": 4,
               "<user>": 5, "<assistant>": 6, "<system>": 7, "<mask>": 8,
               "<num>": 9, "<space>": 10, "<newline>": 11},
  "max_token_chars": 4,
  "ws_map": {" ": 10, "\n": 11, "\t": 10}
}
```

编码规则（与 `data/tokenizer.py` 一致）：

1. 文本中若出现 `specials` 的字面量（按长度降序的 alternation），先切出特殊
   token 再对普通片段做最长匹配；
2. 普通片段：`" "`→`<space>`(10)、`"\n"`→`<newline>`(11)、`"\t"`→`<space>`；
3. 其余按 `max_token_chars=4` 的最长匹配贪心；未命中记 `<unk>`(1) 并前进 1 字符；
4. 提示模板：`[bos] ([user]+encode(context)+[sep]) user+encode(question)+[sep]+[assistant]`；
5. 解码：token 拼接，`<space>`→空格、`<newline>`→换行；`skip_special_tokens`
   时丢弃全部 specials 的 id。

## 5. 前向语义（30.34m_moe，必须逐项对齐）

常量：`d=384, L=12, H=12, KV=2, hd=32, inter=1152, share=2, moe_groups=[3,4],
E=6, top_k=2, moe_inter=384, vocab=8302, max_pos=1088, θ=1e6, eps=1e-6`。
FFN 组 `g = floor(i / 2)`；`g ∈ {3,4}` 为 MoE 组，其余为稠密组。

RMSNorm：`y = x / sqrt(mean(x^2) + eps) * weight`。

RoPE（`apply_rope`）：`freq[j] = pos * θ^(-2j/hd)`，j=0..15；`cos/sin` 各重复两
次拼成长度 32；`out = [x1*c - x2*s, x2*c + x1*s]`（x1/x2 为前半/后半）。

每层：

```
x = h + Attn(RMSNorm(h, ln1))
h = x + FFN(RMSNorm(x, ln2))
```

Attn：`q = RMSNorm(q_proj(x) view [T,H,hd], q_norm)`，
`k = RMSNorm(k_proj(x) view [T,KV,hd], k_norm)`，`v = v_proj(x) view [T,KV,hd]`；
q、k 过 RoPE；GQA：每个 kv 头重复 `H/KV=6` 次；`scores = q·kᵀ / sqrt(hd)`，因果
mask，softmax，`o = attn·v` 拼头后过 `o_proj`。

FFN（稠密 / shared / 每个 routed 专家同一公式，只是 `inter` 不同）：

```
q1, q2 = chunk(q_proj(x), 2)          // 各 d 维
gate = gate_proj(cat(gelu(q1*x), silu(q2*x)))   // 2d -> inter
y = down_proj(gate * up_proj(x))
```

MoE（仅 `g ∈ {3,4}`）：`scores = sigmoid(router_proj(x))`；
`sel = scores + expert_bias`；取 `sel` 的 top-2 → `idx`，权重
`w = scores[idx] / (sum + 1e-6)`；`out = shared(x) + Σ w_j * experts[idx_j](x)`。

LM Head：`h = RMSNorm(h, final_norm)`；`logits = h @ embed_tokensᵀ`（tie）。

KV cache：按层缓存**已过 RoPE 的 k**与 v，形状 `[KV, t, hd]`；解码单 token 时
位置 `pos=t`，k 位置由缓存长度决定。

## 6. 参考夹具（parity）

导出器同时产出 `ref/logits.bin` + `ref/parity.json`：

* 提示 1：`你好`；提示 2：`用一句话解释什么是量化。`；
  提示 3：`<一段约 120 字的资料>` + `这段资料讲了什么？`（RAG 压力）；
* 每条贪心生成 16 token，保存：prompt ids、逐步 argmax id、每步完整 logits
  （float16，[16, 8302]）、以及 logits 的 top-8（便于定位）；
* 生成方式必须与部署 `native` 引擎同源：`NativeEngine`（torch CPU）贪心、
  关闭 repetition penalty 与 n-gram 封禁，仅用于对拍。

浏览器运行时的验收：3 条提示的贪心 16 step token 序列与夹具**完全一致**；
首 4 步 logits 最大绝对误差 ≤ 0.05（float32 累积误差），top-8 交集 ≥ 7。

## 7. Worker 协议（UI 与运行时之间）

主线程 → worker：

```jsonc
{"type": "init", "manifestUrl": "./model/30.34m_moe_modeb_2.5bpp/manifest.json", "dtype": "f32"}
{"type": "generate", "messages": [{"role":"user","content":"你好"}], "context": "", "params": {"maxTokens": 128, "temperature": 0.7, "topP": 0.9, "repetitionPenalty": 1.08, "noRepeatNgram": 4}}
{"type": "abort"}
```

worker → 主线程：

```jsonc
{"type": "ready", "info": {"modelKey": "30.34m_moe", "bpp": 2.4257, "bytes": 15716393, "tokens": 8302, "backend": "cpu"}}
{"type": "progress", "phase": "download|dequant|prefill|ready", "loaded": 0, "total": 1}
{"type": "token", "text": "你", "id": 512}
{"type": "done", "stats": {"promptTokens": 8, "generated": 64, "decodeTokPerSec": 12.3, "prefillSec": 0.8, "loadSec": 2.1}}
{"type": "error", "message": "..."}
```

> `download` / `dequant` 进度属于 `init`；`prefill` 进度属于 `generate` 的预填阶段（`loaded`/`total` = 已预填/总提示 token 数，按预填分块发送），UI 可用它显示预填百分比。

## 8. 性能与正确性目标（验收）

| 项 | 目标 |
|---|---|
| 冷加载（下载 15.7 MB + 反量化 + 预热） | ≤ 8 s（本机 Chrome，磁盘缓存） |
| 解码 | ≥ 8 tok/s（Node 24 CPU / Chrome CPU，8 线程内） |
| 预填充 100 token | ≤ 15 s，带进度 |
| 贪心对拍 | 3 条提示 16 step 完全一致 |
| 留出集 CE（30 条） | 与 native 引擎差 ≤ 0.01 |
| 资源 | 打开页面到可对话，主线程不卡顿（全部计算在 worker）；内存 ≤ 512 MB |
| 纯前端 | 只 fetch 同源的 manifest/weights/tokenizer，无任何后端 API |
