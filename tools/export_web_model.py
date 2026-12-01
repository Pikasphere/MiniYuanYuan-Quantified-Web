#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team
# Modified by MiniLM-JS Team, 2026-12-01 — browser/TypeScript rewrite of the GSQ-RCO packed inference path (see NOTICE).
"""把 MiniYuanYuan GSQ-RCO packed 量化包导出成浏览器可直接 fetch 的模型包。

格式契约见 ``docs/web_format.md``（``miniyuanyuan-web/1``）。本脚本只读：

* 量化仓库 ``../MiniYuanYuan-GSQ-RCO/weights/packed/<tag>/``（``meta.json`` +
  ``model_quantized.pt``，通过 ``src/`` 的 ``container`` 只读加载）；
* 上游 ``../MiniYuanYuan/``（``weights/m12l_d384_moe_ep3_fp16.pt`` 的 ``cfg`` 与
  ``moe_router.expert_bias``、``corpus/vocab_v2.json``、留出 ``val-`` 语料、模型定义）。

产物（默认仓库内；``model/`` 随仓库以 CC BY-NC 4.0 分发，``ref/`` 被
``.gitignore`` 排除）：

    model/<tag>/manifest.json
    model/<tag>/weights.bin
    model/<tag>/tokenizer.json
    model/<tag>/LICENSE-CC-BY-NC-4.0.txt
    model/<tag>/NOTICE.md
    ref/parity.json + ref/logits.bin
    ref/val_ce.json

用法::

    .venv-native/bin/python tools/export_web_model.py \
        --package ../MiniYuanYuan-GSQ-RCO/weights/packed/30.34m_moe_modeb_2.5bpp \
        --upstream ../MiniYuanYuan \
        --out model/30.34m_moe_modeb_2.5bpp

常用开关：``--skip-ref`` 只导模型包；``--no-self-check`` 跳过 weights.bin 级
重建自检；``--val-rows 30`` 改留出集行数；``--threads 1`` 固定 CPU 线程数
（默认 1，保证 CE / logits 逐位可复现）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = REPO_ROOT.parent / "MiniYuanYuan-GSQ-RCO" / "weights" / "packed" / "30.34m_moe_modeb_2.5bpp"
DEFAULT_UPSTREAM = REPO_ROOT.parent / "MiniYuanYuan"
DEFAULT_OUT = REPO_ROOT / "model" / "30.34m_moe_modeb_2.5bpp"
DEFAULT_REF = REPO_ROOT / "ref"

FORMAT = "miniyuanyuan-web/1"
PARITY_FORMAT = "miniyuanyuan-web/parity/1"
VAL_CE_FORMAT = "miniyuanyuan-web/val_ce/1"

WEIGHTS_FILENAME = "weights.bin"
MANIFEST_FILENAME = "manifest.json"
TOKENIZER_FILENAME = "tokenizer.json"
LICENSE_FILENAME = "LICENSE-CC-BY-NC-4.0.txt"
NOTICE_FILENAME = "NOTICE.md"

UPSTREAM_WEIGHTS = Path("weights") / "m12l_d384_moe_ep3_fp16.pt"
VOCAB_RELPATH = Path("corpus") / "vocab_v2.json"

# 三条对拍提示：单轮短问、单轮知识问、RAG 压力（约 120 字资料 + 提问）。
PARITY_CONTEXT = (
    "云杉坪位于海拔两千四百米的缓坡上，四周是成片的针叶林。每年十一月，林间地面会积起"
    "一层湿润的苔藓，护林员老周每天清晨都会沿着木栈道巡查，记录气温、湿度和鹿群的脚印。"
    "他说，霜降之后栈道容易结冰，游客最好穿防滑鞋，午后两点前下山。"
)
PARITY_PROMPTS: Tuple[Dict[str, Optional[str]], ...] = (
    {"question": "你好", "context": None},
    {"question": "用一句话解释什么是量化。", "context": None},
    {"question": "这段资料讲了什么？", "context": PARITY_CONTEXT},
)

DTYPE_INFO = {"float16": 2, "float32": 4, "int32": 4, "uint8": 1}


# ======================================================================
# 基础工具
# ======================================================================
def log(message: str) -> None:
    print(message, flush=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _import_quant_src(package_dir: Path) -> Path:
    """定位量化仓库 ``src/``（只读 import），返回其路径。"""
    candidates: List[Path] = []
    for parent in package_dir.resolve().parents:
        candidates.append(parent / "src")
    candidates.append(REPO_ROOT.parent / "MiniYuanYuan-GSQ-RCO" / "src")
    for candidate in candidates:
        if (candidate / "miniyuanyuan_gsq_rco" / "__init__.py").is_file():
            return candidate.resolve()
    raise SystemExit("找不到量化仓库 src/（miniyuanyuan_gsq_rco）")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _pad4(size: int) -> int:
    return (int(size) + 3) & ~3


class BinaryWriter:
    """顺序写 ``weights.bin``，每个 blob 起始偏移 4 字节对齐。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = path.open("wb")

    def tell(self) -> int:
        return self.fh.tell()

    def add(self, data: bytes) -> Tuple[int, int]:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("blob 必须是 bytes")
        offset = self.fh.tell()
        if offset % 4:
            pad = 4 - offset % 4
            self.fh.write(b"\x00" * pad)
            offset += pad
        self.fh.write(data)
        return offset, len(data)

    def finish(self) -> int:
        self.fh.close()
        return self.path.stat().st_size

    def close(self) -> None:
        if not self.fh.closed:
            self.fh.close()


# ======================================================================
# 导出：manifest.json + weights.bin + tokenizer.json + 许可文件
# ======================================================================
def _tensor_bytes(tensor, dtype: str) -> bytes:
    """把 tensor 转为目标 dtype 的连续小端字节。"""
    import torch  # noqa: PLC0415 - 延迟导入，--help 不需要 torch

    torch_dtype = {
        "float16": torch.float16,
        "float32": torch.float32,
        "int32": torch.int32,
        "uint8": torch.uint8,
    }[dtype]
    out = tensor.detach().to(dtype=torch_dtype).contiguous().cpu()
    return out.numpy().tobytes()


def _layer_payload(layer: Dict[str, Any], bits: int, group_size: int, shape: Sequence[int]):
    """按契约切出 ``(packed_bytes, scales_bytes, perm_bytes_or_None)``。"""
    import torch  # noqa: PLC0415

    rows, cols = int(shape[0]), int(shape[1])
    codes, bpg = _codes_per_group(bits), _bytes_per_group(bits)
    row_bytes = (cols + codes - 1) // codes * bpg
    packed = layer["packed"].detach().to(torch.uint8).cpu().contiguous()
    scales = layer["scales"].detach().to(torch.float16).cpu().contiguous()
    if tuple(packed.shape) != (rows, row_bytes):
        raise ValueError(f"packed 形状应为 ({rows}, {row_bytes})，实际 {tuple(packed.shape)}")
    if tuple(scales.shape) != (rows, cols // group_size):
        raise ValueError(f"scales 形状应为 ({rows}, {cols // group_size})")
    perm = layer.get("perm")
    if perm is not None and int(perm.numel()) != cols:
        raise ValueError(f"perm 长度应为 {cols}")
    return (
        _tensor_bytes(packed, "uint8"),
        _tensor_bytes(scales, "float16"),
        None if perm is None else _tensor_bytes(perm, "int32"),
    )


_LAYOUT = {2: (4, 1), 3: (8, 3), 4: (2, 1), "ternary": (5, 1)}


def _codes_per_group(bits) -> int:
    return _LAYOUT[bits][0]


def _bytes_per_group(bits) -> int:
    return _LAYOUT[bits][1]


def _router_layers(cfg: Dict[str, Any]) -> List[int]:
    share = int(cfg.get("ffn_share_group") or 1)
    moe_groups = {int(g) for g in (cfg.get("moe_groups") or [])}
    layers = int(cfg["num_hidden_layers"])
    return [i for i in range(layers) if (i // share if share > 1 else i) in moe_groups]


def _load_inputs(package_dir: Path, upstream_dir: Path):
    import torch  # noqa: PLC0415

    src = _import_quant_src(package_dir)
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    from miniyuanyuan_gsq_rco.adapters.miniyuanyuan import resolve_model_key  # noqa: PLC0415
    from miniyuanyuan_gsq_rco.packing.container import load_quantized_package  # noqa: PLC0415

    package = load_quantized_package(package_dir)
    meta = package["meta"]
    model_key = resolve_model_key(str(meta.get("model_key") or ""))
    ckpt_path = upstream_dir / UPSTREAM_WEIGHTS
    if not ckpt_path.is_file():
        raise SystemExit(f"缺少上游 checkpoint：{ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("cfg") or {})
    state = ckpt.get("model") or {}
    if not cfg or not state:
        raise SystemExit(f"上游 checkpoint 缺 cfg/model：{ckpt_path}")
    return package, meta, cfg, state, model_key


def _build_tokenizer_json(upstream_dir: Path) -> Dict[str, Any]:
    vocab_path = upstream_dir / VOCAB_RELPATH
    if not vocab_path.is_file():
        raise SystemExit(f"缺少上游词表：{vocab_path}")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    tokens = list(vocab["tokens"])
    specials = dict(vocab["specials"])
    if len(tokens) != int(vocab.get("total") or len(tokens)):
        raise SystemExit("词表 total 与 tokens 数量不一致")
    max_chars = int(vocab.get("max_token_chars") or 4)
    ws_map = {" ": int(specials["<space>"]), "\n": int(specials["<newline>"]), "\t": int(specials["<space>"])}
    return {
        "tokens": tokens,
        "specials": specials,
        "max_token_chars": max_chars,
        "ws_map": ws_map,
    }


def export_model_package(
    package_dir: Path,
    upstream_dir: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """生成模型包四件套，返回写出的 manifest。"""
    import torch  # noqa: PLC0415

    package, meta, cfg, state, model_key = _load_inputs(package_dir, upstream_dir)
    layers = package["layers"]
    unquantized = package["unquantized"]
    tied = dict(package["tied_weights"])

    layer_names = sorted(layers)
    if len(layer_names) != 120:
        log(f"  警告：量化层数 {len(layer_names)}（预期 120）")

    # 上游 checkpoint 与量化包的交叉校验：每个量化层都要能在 state_dict 找到同名 weight。
    for name in layer_names:
        key = f"{name}.weight"
        if key not in state:
            raise SystemExit(f"上游 checkpoint 缺少 {key}")
        shape = tuple(int(x) for x in layers[name]["shape"])
        if tuple(state[key].shape) != shape:
            raise SystemExit(f"{name} 形状不一致：包 {shape} vs 上游 {tuple(state[key].shape)}")

    # expert_bias：量化包不存，按契约从上游补齐（float32 存储）。
    bias_names = [f"model.layers.{i}.moe_router.expert_bias" for i in _router_layers(cfg)]
    expert_bias: Dict[str, Any] = {}
    for name in bias_names:
        if name not in state:
            raise SystemExit(f"上游 checkpoint 缺少 {name}")
        expert_bias[name] = state[name].detach().to(torch.float32).reshape(-1)

    # 去重 tied：存储侧只保留目标，alias 通过 manifest.tied 指回。
    stored_tensors = {name: tensor for name, tensor in unquantized.items() if name not in tied}
    removed = sorted(set(unquantized) - set(stored_tensors))
    if removed != sorted(tied):
        raise SystemExit(f"unquantized 去重异常：removed={removed} tied={sorted(tied)}")

    # 全量权重清单（与上游 state_dict 一一对应）。
    expected_state_keys = {f"{name}.weight" for name in layer_names} | set(stored_tensors) | set(expert_bias) | set(tied)
    if set(state) != expected_state_keys:
        missing = sorted(set(state) - expected_state_keys)
        extra = sorted(expected_state_keys - set(state))
        raise SystemExit(f"权重清单与上游 state_dict 不匹配：missing={missing[:6]} extra={extra[:6]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / WEIGHTS_FILENAME
    writer = BinaryWriter(weights_path)
    try:
        layer_entries: List[Dict[str, Any]] = []
        for name in layer_names:
            layer = layers[name]
            rows, cols = (int(x) for x in layer["shape"])
            bits = layer["bits"]
            group_size = int(layer["group_size"])
            packed_bytes, scales_bytes, perm_bytes = _layer_payload(layer, bits, group_size, (rows, cols))
            offset, nbytes = writer.add(packed_bytes)
            scales_offset, scales_nbytes = writer.add(scales_bytes)
            entry: Dict[str, Any] = {
                "name": name,
                "bits": bits,
                "group_size": group_size,
                "shape": [rows, cols],
                "offset": offset,
                "nbytes": nbytes,
                "scales_offset": scales_offset,
                "scales_nbytes": scales_nbytes,
                "perm_offset": None,
                "perm_nbytes": None,
            }
            if perm_bytes is not None:
                perm_offset, perm_nbytes = writer.add(perm_bytes)
                entry["perm_offset"] = perm_offset
                entry["perm_nbytes"] = perm_nbytes
            layer_entries.append(entry)

        tensor_entries: List[Dict[str, Any]] = []
        for name in sorted(set(stored_tensors) | set(expert_bias)):
            tensor = expert_bias[name] if name in expert_bias else stored_tensors[name]
            if name in expert_bias or tensor.dtype == torch.float32:
                dtype = "float32"
            elif tensor.dtype == torch.float16:
                dtype = "float16"
            else:
                raise SystemExit(f"不支持的未量化 dtype：{name} {tensor.dtype}")
            raw = _tensor_bytes(tensor, dtype)
            shape = [int(x) for x in tensor.shape]
            offset, nbytes = writer.add(raw)
            tensor_entries.append(
                {"name": name, "dtype": dtype, "shape": shape, "offset": offset, "nbytes": nbytes}
            )
    finally:
        total_bytes = writer.finish()
        writer.close()

    bits_histogram = {}
    for layer in layers.values():
        key = str(int(layer["bits"]))
        bits_histogram[key] = bits_histogram.get(key, 0) + 1
    bits_histogram = {key: bits_histogram[key] for key in sorted(bits_histogram, key=int)}
    group_sizes = sorted({int(layer["group_size"]) for layer in layers.values()})
    if len(group_sizes) != 1:
        raise SystemExit(f"当前格式假设统一 group_size，实际 {group_sizes}")

    license_block = {
        "name": str(meta["license"]["name"]),
        "spdx": str(meta["license"]["spdx"]),
        "url": str(meta["license"]["url"]),
        "attribution": str(meta["license"]["attribution"]),
        "commercial_use": bool(meta["license"]["commercial_use"]),
        "modification": "经 GSQ-RCO 量化修改",
    }
    manifest = {
        "format": FORMAT,
        "model_key": model_key,
        "created_at": utc_now(),
        "quant": {
            "method": str(meta["method"]),
            "bpp": float(meta["bpp"]),
            "group_size": group_sizes[0],
            "bits_histogram": bits_histogram,
            "num_layers": len(layer_entries),
        },
        "config": cfg,
        "layers": layer_entries,
        "tensors": tensor_entries,
        "tied": tied,
        "license": license_block,
    }
    _write_json(out_dir / MANIFEST_FILENAME, manifest)

    tokenizer = _build_tokenizer_json(upstream_dir)
    _write_json(out_dir / TOKENIZER_FILENAME, tokenizer)

    # 许可文件：上游 LICENSE 原文 + 衍生说明放 NOTICE.md。
    upstream_license = upstream_dir / "LICENSE"
    license_path = out_dir / LICENSE_FILENAME
    if upstream_license.is_file():
        shutil.copyfile(upstream_license, license_path)
    else:
        quant_license = REPO_ROOT.parent / "MiniYuanYuan-GSQ-RCO" / "LICENSES" / "CC-BY-NC-4.0.txt"
        shutil.copyfile(quant_license, license_path)
    (out_dir / NOTICE_FILENAME).write_text(_notice_text(package_dir, meta, model_key, total_bytes), encoding="utf-8")

    log(
        f"  模型包 -> {out_dir}（weights.bin {total_bytes:,} B，"
        f"{len(layer_entries)} layers / {len(tensor_entries)} tensors / tied={tied}）"
    )
    return manifest


def _notice_text(package_dir: Path, meta: Dict[str, Any], model_key: str, total_bytes: int) -> str:
    license_info = meta.get("license") or {}
    return f"""# NOTICE — MiniYuanYuan Web 模型包（{model_key}）

本目录下的 `manifest.json`、`weights.bin`、`tokenizer.json` 是上游
**MiniYuanYuan** 的量化衍生品，仅限**非商业使用**。

- 原作者 / 原仓库：{license_info.get('attribution', 'Deng (https://github.com/deng-cn/MiniYuanYuan)')}
- 上游许可：CC BY-NC 4.0（见 `LICENSE-CC-BY-NC-4.0.txt`）
- 量化来源：`{package_dir}`（{meta.get('method', 'GSQ-RCO')}，{meta.get('bpp', 0):.4f} bpp）
- 修改声明：{meta.get('modification', {}).get('statement', '经 GSQ-RCO 量化修改')}
  （{meta.get('modification', {}).get('method', '')}，生成于 {meta.get('generated_at', '')}）
- 导出时间：{utc_now()}
- 导出器：`MiniYuanYuan-Web/tools/export_web_model.py`（Apache-2.0）
- 体积：weights.bin {total_bytes:,} 字节

本包随 MiniYuanYuan-Web 一同分发时必须保留本声明与 CC BY-NC 4.0 条款，
不得按 Apache-2.0 授权再分发，不得用于商业用途。
"""


# ======================================================================
# 读回 weights.bin（供自检与测试复用）
# ======================================================================
def read_manifest(model_dir: Path) -> Dict[str, Any]:
    return json.loads((model_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))


def _slice(blob: bytes, offset: int, nbytes: int) -> bytes:
    if offset < 0 or nbytes < 0 or offset + nbytes > len(blob):
        raise ValueError(f"字节区间越界：offset={offset} nbytes={nbytes} file={len(blob)}")
    return blob[offset : offset + nbytes]


def load_weights_blob(model_dir: Path) -> bytes:
    return (model_dir / WEIGHTS_FILENAME).read_bytes()


def layer_from_manifest(manifest: Dict[str, Any], entry: Dict[str, Any], blob: bytes):
    """从 weights.bin 切片还原一个量化层（packed uint8 / scales float16 / perm int32）。"""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    rows, cols = int(entry["shape"][0]), int(entry["shape"][1])
    bits = entry["bits"]
    codes = _codes_per_group(bits)
    bpg = _bytes_per_group(bits)
    row_bytes = (cols + codes - 1) // codes * bpg
    packed = torch.from_numpy(
        np.frombuffer(_slice(blob, entry["offset"], entry["nbytes"]), dtype=np.uint8).copy()
    ).reshape(rows, row_bytes)
    scales = torch.from_numpy(
        np.frombuffer(_slice(blob, entry["scales_offset"], entry["scales_nbytes"]), dtype=np.float16).copy()
    ).reshape(rows, cols // int(entry["group_size"]))
    perm = None
    if entry.get("perm_nbytes"):
        perm = torch.from_numpy(
            np.frombuffer(_slice(blob, entry["perm_offset"], entry["perm_nbytes"]), dtype=np.int32).copy()
        ).to(torch.int64)
    return {"packed": packed, "scales": scales, "bits": bits, "group_size": int(entry["group_size"]),
            "shape": (rows, cols), "perm": perm}


def tensor_from_manifest(entry: Dict[str, Any], blob: bytes):
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    np_dtype = {"float16": np.float16, "float32": np.float32}[entry["dtype"]]
    torch_dtype = {"float16": torch.float16, "float32": torch.float32}[entry["dtype"]]
    count = 1
    for dim in entry["shape"]:
        count *= int(dim)
    raw = _slice(blob, entry["offset"], entry["nbytes"])
    flat = np.frombuffer(raw, dtype=np_dtype)
    if flat.size != count:
        raise ValueError(f"{entry['name']} 元素数 {flat.size} != shape {entry['shape']}")
    return torch.from_numpy(flat.copy()).to(torch_dtype).reshape(*[int(d) for d in entry["shape"]])


# ======================================================================
# 前向 / 采样 / CE（native 等价路径，纯 torch CPU）
# ======================================================================
def build_model_from_package(package_dir: Path, upstream_dir: Path, model_key: str):
    """native 引擎等价路径：加载上游 FP32 模型，反量化 packed 层并恢复未量化张量。"""
    import torch  # noqa: PLC0415

    from miniyuanyuan_gsq_rco.adapters.miniyuanyuan import load_model  # noqa: PLC0415
    from miniyuanyuan_gsq_rco.packing.container import dequantize_packed, load_quantized_package  # noqa: PLC0415

    adapter = load_model(model_key, str(upstream_dir), device="cpu")
    package = load_quantized_package(package_dir)
    model = adapter.model
    for name, layer in package["layers"].items():
        weight = dequantize_packed(
            layer["packed"], layer["scales"], layer["bits"], layer["group_size"],
            layer["shape"], perm=layer.get("perm"),
        )
        module = model.get_submodule(name)
        with torch.no_grad():
            module.weight.data.copy_(weight.to(module.weight.device, module.weight.dtype))
    model.load_state_dict(package["unquantized"], strict=False)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return adapter, package


def apply_manifest_state(adapter, manifest: Dict[str, Any], blob: bytes) -> None:
    """把 weights.bin 中的 120 层 + 58 个张量写回模型（运行时路径）。"""
    import torch  # noqa: PLC0415

    from miniyuanyuan_gsq_rco.packing.container import dequantize_packed  # noqa: PLC0415

    model = adapter.model
    for entry in manifest["layers"]:
        layer = layer_from_manifest(manifest, entry, blob)
        weight = dequantize_packed(
            layer["packed"], layer["scales"], layer["bits"], layer["group_size"],
            layer["shape"], perm=layer["perm"],
        )
        module = model.get_submodule(entry["name"])
        with torch.no_grad():
            module.weight.data.copy_(weight.to(module.weight.device, module.weight.dtype))
    state = {entry["name"]: tensor_from_manifest(entry, blob) for entry in manifest["tensors"]}
    model.load_state_dict(state, strict=False)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def forward_logits(adapter, ids: Sequence[int]):
    import torch  # noqa: PLC0415

    tensor = torch.tensor([list(ids)], dtype=torch.long)
    out = adapter.forward_tokens(tensor)
    return out["logits"][0].float()


def greedy_steps(adapter, prompt_ids: Sequence[int], steps: int):
    """严格贪心（无 repetition penalty、无 n-gram 封禁、不因 EOS 提前停止）。"""
    import torch  # noqa: PLC0415

    ids = list(prompt_ids)
    tokens: List[int] = []
    rows: List[Any] = []
    for _ in range(int(steps)):
        logits = forward_logits(adapter, ids)
        last = logits[-1]
        token = int(torch.argmax(last))
        rows.append(last.detach().to(torch.float16))
        tokens.append(token)
        ids.append(token)
    return tokens, rows


def compute_val_ce(adapter, samples: Sequence[Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """逐行 assistant-only CE（与 native 引擎同口径：logits[:-1] 对 labels[1:]）。"""
    from miniyuanyuan_gsq_rco.eval.metrics import shifted_loss  # noqa: PLC0415

    rows: List[Dict[str, Any]] = []
    total_loss = 0.0
    total_tokens = 0
    for sample in samples:
        logits = forward_logits(adapter, sample.ids)[None, :, :]
        import torch  # noqa: PLC0415

        labels = torch.tensor([list(sample.labels)], dtype=torch.long)
        loss_sum, tokens = shifted_loss(logits, labels)
        total_loss += loss_sum
        total_tokens += tokens
        rows.append(
            {
                "shard": str(getattr(sample, "shard", "unknown")),
                "id": str(getattr(sample, "id", "")),
                "n_tokens": int(sample.n_tokens),
                "n_loss_tokens": int(tokens),
                "loss_sum": loss_sum,
                "ce": (loss_sum / tokens) if tokens else 0.0,
            }
        )
    global_block = {
        "rows": len(rows),
        "tokens": total_tokens,
        "loss_sum": total_loss,
        "ce": (total_loss / total_tokens) if total_tokens else float("nan"),
    }
    return rows, global_block


# ======================================================================
# ref/ 夹具
# ======================================================================
def export_parity(adapter, tokenizer, ref_dir: Path, steps: int = 16) -> Dict[str, Any]:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    prompts: List[Dict[str, Any]] = []
    logits_list: List[Any] = []
    for index, item in enumerate(PARITY_PROMPTS):
        question = str(item["question"])
        context = item.get("context")
        prompt_ids = tokenizer.encode_prompt(question, context=context)
        tokens, rows = greedy_steps(adapter, prompt_ids, steps)
        logits_list.append(torch.stack(rows).to(torch.float16))
        step_entries = []
        for step, (token, row) in enumerate(zip(tokens, rows)):
            top = torch.topk(row, k=8)
            step_entries.append(
                {
                    "step": step,
                    "token": int(token),
                    "top8": [
                        {"id": int(idx), "logit": round(float(value), 5)}
                        for value, idx in zip(top.values.tolist(), top.indices.tolist())
                    ],
                }
            )
        prompts.append(
            {
                "index": index,
                "question": question,
                "context": context,
                "prompt_ids": [int(x) for x in prompt_ids],
                "tokens": [int(x) for x in tokens],
                "decoded": tokenizer.decode(tokens, skip_special_tokens=True),
                "steps": step_entries,
            }
        )

    stacked = torch.stack([matrix.to(torch.float32) for matrix in logits_list])
    logits_path = ref_dir / "logits.bin"
    ref_dir.mkdir(parents=True, exist_ok=True)
    with logits_path.open("wb") as handle:
        handle.write(stacked.to(torch.float16).contiguous().numpy().tobytes())

    parity = {
        "format": PARITY_FORMAT,
        "created_at": utc_now(),
        "decode": {
            "mode": "greedy",
            "max_steps": int(steps),
            "temperature": 0.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
            "stop_ids": [],
            "note": "固定生成 16 步，不因 <eos>/<sep> 提前停止；对拍时同样关闭早停。",
        },
        "logits": {
            "file": "logits.bin",
            "dtype": "float16",
            "shape": [len(prompts), int(steps), int(tokenizer.vocab_size)],
            "bytes": int(logits_path.stat().st_size),
            "layout": "prompt-major, row-major [prompt, step, vocab], little-endian",
            "element_offset": "prompt i step s 的起点 = ((i * max_steps) + s) * vocab_size",
        },
        "tokenizer": {"vocab_size": int(tokenizer.vocab_size)},
        "prompts": prompts,
    }
    _write_json(ref_dir / "parity.json", parity)
    log(f"  parity -> {ref_dir / 'parity.json'}（logits {logits_path.stat().st_size:,} B）")
    return parity


def load_validation_rows(upstream_dir: Path, tokenizer, rows: int) -> List[Any]:
    from miniyuanyuan_gsq_rco.data.validation import load_validation_set  # noqa: PLC0415

    per_shard = max(1, min(2, (int(rows) + 21) // 22))
    while True:
        data = load_validation_set(
            str(upstream_dir), max_per_shard=per_shard, tokenizer=tokenizer, verbose=False
        )
        if len(data.samples) >= int(rows) or per_shard >= 24:
            return list(data.samples)[: int(rows)]
        per_shard += 1


def export_val_ce(adapter, upstream_dir: Path, tokenizer, ref_dir: Path, rows: int = 30) -> Dict[str, Any]:
    samples = load_validation_rows(upstream_dir, tokenizer, rows)
    if len(samples) < int(rows):
        log(f"  警告：留出集只有 {len(samples)} 行（目标 {rows}）")
    row_stats, global_block = compute_val_ce(adapter, samples)
    payload = {
        "format": VAL_CE_FORMAT,
        "created_at": utc_now(),
        "decode": {
            "max_len": 1088,
            "mask": "assistant-only: labels != -100，按一位偏移 logits[:-1] vs labels[1:]",
            "batch_size": 1,
            "selection": "corpus/raw/*.jsonl.xz 中 id.startswith('val-')，按分片名排序每片 2 条，取前 30 行",
        },
        "global": {
            "rows": global_block["rows"],
            "tokens": global_block["tokens"],
            "loss_sum": global_block["loss_sum"],
            "ce": global_block["ce"],
            "ppl": float(__import__("math").exp(min(global_block["ce"], 80.0))),
        },
        "rows": row_stats,
    }
    _write_json(ref_dir / "val_ce.json", payload)
    log(
        f"  val_ce -> {ref_dir / 'val_ce.json'}（{global_block['rows']} 行 / "
        f"{global_block['tokens']} loss tokens / CE {global_block['ce']:.6f}）"
    )
    return payload


# ======================================================================
# 自检：weights.bin 级重建
# ======================================================================
def self_check(
    package_dir: Path,
    upstream_dir: Path,
    model_dir: Path,
    *,
    steps: int = 16,
    ref_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    import torch  # noqa: PLC0415

    from miniyuanyuan_gsq_rco.adapters.miniyuanyuan import load_model  # noqa: PLC0415
    from miniyuanyuan_gsq_rco.packing.container import dequantize_packed, load_quantized_package  # noqa: PLC0415

    manifest = read_manifest(model_dir)
    blob = load_weights_blob(model_dir)
    package = load_quantized_package(package_dir)
    adapter = load_model(manifest["model_key"], str(upstream_dir), device="cpu")

    mismatched = 0
    perm_layers = 0
    for entry in manifest["layers"]:
        name = entry["name"]
        packed_layer = layer_from_manifest(manifest, entry, blob)
        if packed_layer["perm"] is not None:
            perm_layers += 1
        restored = dequantize_packed(
            packed_layer["packed"], packed_layer["scales"], packed_layer["bits"],
            packed_layer["group_size"], packed_layer["shape"], perm=packed_layer["perm"],
        )
        reference = dequantize_packed(
            package["layers"][name]["packed"], package["layers"][name]["scales"],
            package["layers"][name]["bits"], package["layers"][name]["group_size"],
            package["layers"][name]["shape"], perm=package["layers"][name].get("perm"),
        )
        if not torch.equal(restored, reference):
            mismatched += 1
    apply_manifest_state(adapter, manifest, blob)

    result: Dict[str, Any] = {
        "layers": len(manifest["layers"]),
        "tensors": len(manifest["tensors"]),
        "perm_layers": perm_layers,
        "bit_exact_mismatches": mismatched,
        "weights_bytes": len(blob),
    }

    # 留出集 CE 复算
    if ref_dir is not None and (ref_dir / "val_ce.json").is_file():
        tokenizer = _load_tokenizer(upstream_dir)
        fixture = json.loads((ref_dir / "val_ce.json").read_text(encoding="utf-8"))
        samples = load_validation_rows(upstream_dir, tokenizer, len(fixture["rows"]))
        rows, global_block = compute_val_ce(adapter, samples)
        max_delta = 0.0
        for got, expected in zip(rows, fixture["rows"]):
            max_delta = max(max_delta, abs(got["ce"] - expected["ce"]))
        result["val_ce_recomputed"] = global_block["ce"]
        result["val_ce_fixture"] = fixture["global"]["ce"]
        result["val_ce_max_row_delta"] = max_delta

        # 贪心 16 步复算（与夹具逐 token 比对）
        parity = json.loads((ref_dir / "parity.json").read_text(encoding="utf-8"))
        token_mismatch = 0
        for prompt in parity["prompts"]:
            tokens, _ = greedy_steps(adapter, prompt["prompt_ids"], parity["decode"]["max_steps"])
            if tokens != prompt["tokens"]:
                token_mismatch += 1
        result["parity_token_mismatches"] = token_mismatch

    return result


def _load_tokenizer(upstream_dir: Path):
    from miniyuanyuan_gsq_rco.data.tokenizer import load_tokenizer  # noqa: PLC0415

    return load_tokenizer(str(upstream_dir))


# ======================================================================
# CLI
# ======================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="导出 MiniYuanYuan 浏览器模型包与对拍夹具")
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE), help="packed 量化包目录")
    parser.add_argument("--upstream", default=str(DEFAULT_UPSTREAM), help="上游 MiniYuanYuan 只读目录")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="模型包输出目录")
    parser.add_argument("--ref", default=str(DEFAULT_REF), help="ref/ 夹具输出目录")
    parser.add_argument("--skip-ref", action="store_true", help="只导出模型包，不生成 ref/ 夹具")
    parser.add_argument("--no-self-check", action="store_true", help="跳过 weights.bin 重建自检")
    parser.add_argument("--val-rows", type=int, default=30, help="留出集行数（默认 30）")
    parser.add_argument("--steps", type=int, default=16, help="对拍贪心步数（默认 16）")
    parser.add_argument("--threads", type=int, default=1, help="torch CPU 线程数（默认 1，保证可复现）")
    args = parser.parse_args(argv)

    import torch  # noqa: PLC0415

    if args.threads > 0:
        torch.set_num_threads(min(int(args.threads), os.cpu_count() or int(args.threads)))
    torch.manual_seed(0)

    package_dir = Path(args.package).expanduser().resolve()
    upstream_dir = Path(args.upstream).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    ref_dir = Path(args.ref).expanduser().resolve()

    started = time.time()
    log(f"导出：{package_dir.name} -> {out_dir}")
    manifest = export_model_package(package_dir, upstream_dir, out_dir)
    tokenizer = _load_tokenizer(upstream_dir)

    adapter = None
    if not args.skip_ref:
        log(f"生成夹具 -> {ref_dir}")
        adapter, _package = build_model_from_package(package_dir, upstream_dir, manifest["model_key"])
        export_parity(adapter, tokenizer, ref_dir, steps=int(args.steps))
        export_val_ce(adapter, upstream_dir, tokenizer, ref_dir, rows=int(args.val_rows))

    if not args.no_self_check:
        log("自检：从 weights.bin 重建 120 层并复算夹具")
        ref_for_check = None if args.skip_ref else ref_dir
        result = self_check(package_dir, upstream_dir, out_dir, steps=int(args.steps), ref_dir=ref_for_check)
        for key, value in result.items():
            log(f"  {key}: {value}")
        if result["bit_exact_mismatches"]:
            raise SystemExit(f"自检失败：{result['bit_exact_mismatches']} 层与 container.dequantize_packed 不一致")
        if result.get("parity_token_mismatches"):
            raise SystemExit("自检失败：贪心 16 步与夹具不一致")
        if result.get("val_ce_max_row_delta", 0.0) > 0.0:
            raise SystemExit("自检失败：留出集 CE 与夹具不一致")

    log(f"完成，用时 {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
