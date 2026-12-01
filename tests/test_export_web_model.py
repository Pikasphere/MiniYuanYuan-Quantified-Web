# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team
"""浏览器模型包导出器的验收测试。

测试对象是 ``tools/export_web_model.py`` 的**产物**（不在仓库里，需先运行导出器）：

    .venv-native/bin/python tools/export_web_model.py

覆盖：

1. ``manifest.json`` 字节区间自洽（4 字节对齐、无重叠、nbytes 与 shape/bits 相符、
   120 层 / 58 张量 / tied 去重 / 与上游 state_dict 179 键一一对应）；
2. ``weights.bin`` 级反量化 120 层与 ``container.dequantize_packed`` **逐元素
   bit-exact**（含 25 个 act-order/perm 层）；
3. ``tokenizer.json`` 与上游 ``corpus/vocab_v2.json`` 完全一致；
4. ``ref/val_ce.json`` 的 30 行 assistant-only CE 与“从 weights.bin 重建权重”的
   模型复算结果 Δ=0；
5. ``ref/parity.json`` + ``ref/logits.bin`` 自洽（f16 logits 的 argmax/top-8 与
   夹具逐步记录一致），且用重建模型重跑 16 步贪心逐 token 相同。

产物或上游只读目录缺失时整组 skip（不失败）。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "model" / "30.34m_moe_modeb_2.5bpp"
REF_DIR = REPO_ROOT / "ref"
UPSTREAM_DIR = REPO_ROOT.parent / "MiniYuanYuan"
PACKAGE_DIR = REPO_ROOT.parent / "MiniYuanYuan-GSQ-RCO" / "weights" / "packed" / "30.34m_moe_modeb_2.5bpp"
QUANT_SRC = REPO_ROOT.parent / "MiniYuanYuan-GSQ-RCO" / "src"

VOCAB_SIZE = 8302
MAX_STEPS = 16
LAYOUT = {2: (4, 1), 3: (8, 3), 4: (2, 1), "ternary": (5, 1)}
DTYPE_BYTES = {"float16": 2, "float32": 4, "int32": 4, "uint8": 1}

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "manifest.json").is_file() or not (REF_DIR / "parity.json").is_file(),
    reason="缺少导出产物：先运行 tools/export_web_model.py",
)


# ======================================================================
# 读取工具（独立于导出器实现，直接从字节流解析）
# ======================================================================
def _manifest() -> Dict[str, Any]:
    return json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))


def _blob() -> bytes:
    return (MODEL_DIR / "weights.bin").read_bytes()


def _slice(blob: bytes, offset: int, nbytes: int) -> bytes:
    assert 0 <= offset and nbytes >= 0 and offset + nbytes <= len(blob), (
        f"越界 offset={offset} nbytes={nbytes} file={len(blob)}"
    )
    return blob[offset : offset + nbytes]


def _f16(blob: bytes, offset: int, nbytes: int):
    import numpy as np

    return torch.from_numpy(np.frombuffer(_slice(blob, offset, nbytes), dtype=np.float16).copy())


def _f32(blob: bytes, offset: int, nbytes: int):
    import numpy as np

    return torch.from_numpy(np.frombuffer(_slice(blob, offset, nbytes), dtype=np.float32).copy())


def _u8(blob: bytes, offset: int, nbytes: int):
    import numpy as np

    return torch.from_numpy(np.frombuffer(_slice(blob, offset, nbytes), dtype=np.uint8).copy())


def _i32(blob: bytes, offset: int, nbytes: int):
    import numpy as np

    return torch.from_numpy(np.frombuffer(_slice(blob, offset, nbytes), dtype=np.int32).copy())


def _layer_from_bytes(manifest: Dict[str, Any], entry: Dict[str, Any], blob: bytes) -> Dict[str, Any]:
    rows, cols = int(entry["shape"][0]), int(entry["shape"][1])
    codes, bpg = LAYOUT[entry["bits"]]
    row_bytes = (cols + codes - 1) // codes * bpg
    packed = _u8(blob, entry["offset"], entry["nbytes"]).reshape(rows, row_bytes)
    scales = _f16(blob, entry["scales_offset"], entry["scales_nbytes"]).reshape(
        rows, cols // int(entry["group_size"])
    )
    perm = None
    if entry.get("perm_nbytes"):
        perm = _i32(blob, entry["perm_offset"], entry["perm_nbytes"]).to(torch.int64)
    return {"packed": packed, "scales": scales, "bits": entry["bits"],
            "group_size": int(entry["group_size"]), "shape": (rows, cols), "perm": perm}


def _tensor_from_bytes(entry: Dict[str, Any], blob: bytes):
    reader = _f16 if entry["dtype"] == "float16" else _f32
    flat = reader(blob, entry["offset"], entry["nbytes"])
    return flat.reshape(*[int(dim) for dim in entry["shape"]])


def _load_quant_api():
    if str(QUANT_SRC) not in sys.path:
        sys.path.insert(0, str(QUANT_SRC))
    from miniyuanyuan_gsq_rco.packing.container import dequantize_packed, load_quantized_package

    return dequantize_packed, load_quantized_package


@pytest.fixture(scope="module")
def manifest() -> Dict[str, Any]:
    return _manifest()


@pytest.fixture(scope="module")
def blob() -> bytes:
    return _blob()


@pytest.fixture(scope="module")
def rebuilt_model(manifest: Dict[str, Any], blob: bytes):
    """按 manifest 从 weights.bin 重建模型（浏览器运行时的 Python 等价物）。"""
    if not UPSTREAM_DIR.is_dir():
        pytest.skip("缺少上游 MiniYuanYuan 目录")
    if str(QUANT_SRC) not in sys.path:
        sys.path.insert(0, str(QUANT_SRC))
    from miniyuanyuan_gsq_rco.adapters.miniyuanyuan import load_model
    from miniyuanyuan_gsq_rco.packing.container import dequantize_packed

    torch.set_num_threads(1)
    adapter = load_model(manifest["model_key"], str(UPSTREAM_DIR), device="cpu")
    for entry in manifest["layers"]:
        layer = _layer_from_bytes(manifest, entry, blob)
        weight = dequantize_packed(
            layer["packed"], layer["scales"], layer["bits"], layer["group_size"],
            layer["shape"], perm=layer["perm"],
        )
        module = adapter.model.get_submodule(entry["name"])
        with torch.no_grad():
            module.weight.data.copy_(weight.to(module.weight.dtype))
    state = {entry["name"]: _tensor_from_bytes(entry, blob) for entry in manifest["tensors"]}
    adapter.model.load_state_dict(state, strict=False)
    adapter.model.eval()
    for parameter in adapter.model.parameters():
        parameter.requires_grad_(False)
    return adapter


# ======================================================================
# 1. manifest 自洽
# ======================================================================
def test_manifest_header(manifest: Dict[str, Any]) -> None:
    assert manifest["format"] == "miniyuanyuan-web/1"
    assert manifest["model_key"] == "30.34m_moe"
    assert manifest["created_at"].endswith("Z")
    quant = manifest["quant"]
    assert quant["group_size"] == 64
    assert quant["num_layers"] == 120
    assert quant["bpp"] == pytest.approx(2.425724637681159, abs=1e-9)
    assert quant["bits_histogram"] == {"2": 88, "3": 7, "4": 25}
    assert len(manifest["layers"]) == 120
    assert manifest["tied"] == {"lm_head.weight": "model.embed_tokens.weight"}
    license_block = manifest["license"]
    assert license_block["spdx"] == "CC-BY-NC-4.0"
    assert license_block["commercial_use"] is False
    assert "Deng" in license_block["attribution"]


def test_manifest_byte_ranges(manifest: Dict[str, Any], blob: bytes) -> None:
    entries: List[Tuple[str, int, int]] = []
    for entry in manifest["layers"]:
        rows, cols = (int(x) for x in entry["shape"])
        codes, bpg = LAYOUT[entry["bits"]]
        expected_packed = rows * ((cols + codes - 1) // codes * bpg)
        assert entry["nbytes"] == expected_packed, f"{entry['name']} packed nbytes"
        assert entry["scales_nbytes"] == rows * (cols // entry["group_size"]) * 2
        assert (entry.get("perm_nbytes") is None) == (entry.get("perm_offset") is None), entry["name"]
        if entry.get("perm_nbytes"):
            assert entry["perm_nbytes"] == cols * 4
        entries.append((entry["name"], entry["offset"], entry["nbytes"]))
        entries.append((entry["name"] + "#scales", entry["scales_offset"], entry["scales_nbytes"]))
        if entry.get("perm_nbytes"):
            entries.append((entry["name"] + "#perm", entry["perm_offset"], entry["perm_nbytes"]))

    for entry in manifest["tensors"]:
        count = math.prod(int(x) for x in entry["shape"])
        assert entry["nbytes"] == count * DTYPE_BYTES[entry["dtype"]], entry["name"]
        entries.append((entry["name"], entry["offset"], entry["nbytes"]))

    names = [name for name, _, _ in entries]
    assert len(names) == len(set(names)), "blob 名称重复"

    spanning = sorted(entries, key=lambda item: item[1])
    cursor = 0
    for name, offset, nbytes in spanning:
        assert offset % 4 == 0, f"{name} offset {offset} 未 4 字节对齐"
        assert offset >= cursor, f"{name} 与前一区间重叠"
        gap = blob[cursor:offset]
        assert set(gap) <= {0}, f"{name} 前的 {len(gap)} 字节对齐填充应为 0"
        cursor = offset + nbytes
    assert cursor == len(blob), f"weights.bin 尾部多余 {len(blob) - cursor} 字节"

    # 所有 layer 名唯一、tensor 名唯一
    layer_names = [entry["name"] for entry in manifest["layers"]]
    tensor_names = [entry["name"] for entry in manifest["tensors"]]
    assert len(layer_names) == len(set(layer_names))
    assert len(tensor_names) == len(set(tensor_names))
    assert not set(layer_names) & set(tensor_names)


def test_manifest_covers_upstream_state_dict(manifest: Dict[str, Any], blob: bytes) -> None:
    if not UPSTREAM_DIR.is_dir():
        pytest.skip("缺少上游 MiniYuanYuan 目录")
    ckpt = torch.load(
        UPSTREAM_DIR / "weights" / "m12l_d384_moe_ep3_fp16.pt", map_location="cpu", weights_only=False
    )
    state = ckpt["model"]
    assert manifest["config"] == ckpt["cfg"]

    covered = {f"{entry['name']}.weight" for entry in manifest["layers"]}
    covered |= {entry["name"] for entry in manifest["tensors"]}
    covered |= set(manifest["tied"])
    assert covered == set(state), (
        f"未覆盖 {sorted(set(state) - covered)[:5]} / 多余 {sorted(covered - set(state))[:5]}"
    )
    assert len(state) == 179
    assert len(manifest["layers"]) == 120
    assert len(manifest["tensors"]) == 58  # 54 个存储张量 + 4 个 expert_bias；lm_head 由 tied 指回

    # 未量化张量逐位等于上游（embed/norm fp16；router proj 与 expert_bias 以 fp32 存储）
    for entry in manifest["tensors"]:
        expected = state[entry["name"]]
        got = _tensor_from_bytes(entry, blob)
        # 路由器 proj 与 expert_bias 按量化计划保持 fp32，其余未量化张量按上游 fp16 存储
        want_dtype = "float32" if "moe_router" in entry["name"] else "float16"
        assert entry["dtype"] == want_dtype, entry["name"]
        assert torch.equal(got.to(torch.float32), expected.to(torch.float32)), entry["name"]


# ======================================================================
# 2. weights.bin 级反量化 bit-exact
# ======================================================================
def test_dequantize_120_layers_bit_exact(manifest: Dict[str, Any], blob: bytes) -> None:
    if not PACKAGE_DIR.is_dir():
        pytest.skip("缺少量化包 weights/packed/30.34m_moe_modeb_2.5bpp")
    dequantize_packed, load_quantized_package = _load_quant_api()
    package = load_quantized_package(PACKAGE_DIR)

    assert set(package["layers"]) == {entry["name"] for entry in manifest["layers"]}
    perm_layers = 0
    for entry in manifest["layers"]:
        name = entry["name"]
        layer = _layer_from_bytes(manifest, entry, blob)
        if layer["perm"] is not None:
            perm_layers += 1
        got = dequantize_packed(
            layer["packed"], layer["scales"], layer["bits"], layer["group_size"],
            layer["shape"], perm=layer["perm"],
        )
        source = package["layers"][name]
        expected = dequantize_packed(
            source["packed"], source["scales"], source["bits"], source["group_size"],
            source["shape"], perm=source.get("perm"),
        )
        assert torch.equal(got, expected), f"{name} 反量化不是 bit-exact"
        assert got.shape == tuple(int(x) for x in entry["shape"])
    assert perm_layers == 25, f"perm 层数量 {perm_layers}（预期 25）"


# ======================================================================
# 3. tokenizer.json 与上游一致
# ======================================================================
def test_tokenizer_matches_upstream(manifest: Dict[str, Any]) -> None:
    tokenizer = json.loads((MODEL_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    if not UPSTREAM_DIR.is_dir():
        pytest.skip("缺少上游 MiniYuanYuan 目录")
    vocab = json.loads((UPSTREAM_DIR / "corpus" / "vocab_v2.json").read_text(encoding="utf-8"))
    assert tokenizer["tokens"] == vocab["tokens"]
    assert tokenizer["specials"] == vocab["specials"]
    assert tokenizer["max_token_chars"] == vocab["max_token_chars"] == 4
    assert tokenizer["ws_map"] == {" ": 10, "\n": 11, "\t": 10}
    assert len(tokenizer["tokens"]) == VOCAB_SIZE == manifest["config"]["vocab_size"]


# ======================================================================
# 4. ref/val_ce.json：Δ=0
# ======================================================================
def _validation_samples(count: int):
    from miniyuanyuan_gsq_rco.data.validation import load_validation_set
    from miniyuanyuan_gsq_rco.data.tokenizer import load_tokenizer

    tokenizer = load_tokenizer(str(UPSTREAM_DIR))
    data = load_validation_set(str(UPSTREAM_DIR), max_per_shard=2, tokenizer=tokenizer, verbose=False)
    return list(data.samples)[:count]


def _ce_rows(adapter, samples) -> List[Dict[str, Any]]:
    from miniyuanyuan_gsq_rco.eval.metrics import shifted_loss

    rows = []
    for sample in samples:
        with torch.no_grad():
            logits = adapter.forward_tokens(torch.tensor([list(sample.ids)], dtype=torch.long))["logits"]
        labels = torch.tensor([list(sample.labels)], dtype=torch.long)
        loss_sum, tokens = shifted_loss(logits.float(), labels)
        rows.append(
            {"shard": sample.shard, "id": sample.id, "n_loss_tokens": int(tokens),
             "loss_sum": loss_sum, "ce": loss_sum / tokens if tokens else 0.0}
        )
    return rows


def test_val_ce_matches_rebuilt_model(rebuilt_model, manifest: Dict[str, Any]) -> None:
    if not UPSTREAM_DIR.is_dir():
        pytest.skip("缺少上游 MiniYuanYuan 目录")
    fixture = json.loads((REF_DIR / "val_ce.json").read_text(encoding="utf-8"))
    rows = fixture["rows"]
    assert len(rows) == 30
    assert fixture["global"]["rows"] == 30
    samples = _validation_samples(len(rows))
    if len(samples) < len(rows):
        pytest.skip("上游留出集行数不足 30")

    got = _ce_rows(rebuilt_model, samples)
    max_delta = 0.0
    for expected, actual in zip(rows, got):
        assert expected["id"] == actual["id"] and expected["shard"] == actual["shard"], "行选择顺序不一致"
        assert expected["n_loss_tokens"] == actual["n_loss_tokens"]
        max_delta = max(max_delta, abs(expected["ce"] - actual["ce"]))
    assert max_delta == 0.0, f"逐行 CE 最大偏差 {max_delta}"

    total_loss = sum(row["loss_sum"] for row in got)
    total_tokens = sum(row["n_loss_tokens"] for row in got)
    assert total_tokens == fixture["global"]["tokens"]
    assert abs(fixture["global"]["loss_sum"] - total_loss) == 0.0
    assert abs(fixture["global"]["ce"] - total_loss / total_tokens) == 0.0
    assert fixture["global"]["ppl"] == pytest.approx(math.exp(total_loss / total_tokens), rel=1e-12)


# ======================================================================
# 5. ref/parity：夹具自洽 + 重建模型复现
# ======================================================================
def test_parity_fixture_is_self_consistent(manifest: Dict[str, Any]) -> None:
    import numpy as np

    parity = json.loads((REF_DIR / "parity.json").read_text(encoding="utf-8"))
    logits_path = REF_DIR / parity["logits"]["file"]
    expected_bytes = len(parity["prompts"]) * MAX_STEPS * VOCAB_SIZE * 2
    assert logits_path.stat().st_size == expected_bytes == parity["logits"]["bytes"]
    matrix = torch.from_numpy(
        np.fromfile(logits_path, dtype=np.float16).copy()
    ).reshape(len(parity["prompts"]), MAX_STEPS, VOCAB_SIZE)

    for index, prompt in enumerate(parity["prompts"]):
        assert len(prompt["prompt_ids"]) >= 3
        assert len(prompt["tokens"]) == MAX_STEPS
        assert len(prompt["steps"]) == MAX_STEPS
        for step, record in enumerate(prompt["steps"]):
            row = matrix[index, step].float()
            assert record["step"] == step
            assert record["token"] == int(torch.argmax(row)), f"prompt{index} step{step} argmax"
            top = torch.topk(row, k=8)
            assert [item["id"] for item in record["top8"]] == top.indices.tolist()
            assert all(
                abs(item["logit"] - value) <= 1e-3
                for item, value in zip(record["top8"], top.values.tolist())
            )
        # prompt 末位应是 <assistant>（6），第 0 步是首个生成 token
        assert prompt["prompt_ids"][-1] == 6
        assert prompt["tokens"][0] == prompt["steps"][0]["token"]


def test_parity_reproducible_with_rebuilt_model(rebuilt_model, manifest: Dict[str, Any]) -> None:
    parity = json.loads((REF_DIR / "parity.json").read_text(encoding="utf-8"))
    steps = int(parity["decode"]["max_steps"])
    assert parity["decode"]["temperature"] == 0.0
    assert parity["decode"]["repetition_penalty"] == 1.0
    assert parity["decode"]["no_repeat_ngram_size"] == 0
    assert steps == MAX_STEPS

    for prompt in parity["prompts"]:
        ids = list(prompt["prompt_ids"])
        tokens: List[int] = []
        for _ in range(steps):
            with torch.no_grad():
                row = rebuilt_model.forward_tokens(torch.tensor([ids], dtype=torch.long))["logits"][0, -1].float()
            token = int(torch.argmax(row))
            tokens.append(token)
            ids.append(token)
        assert tokens == prompt["tokens"], f"prompt{prompt['index']} 贪心序列不一致"
