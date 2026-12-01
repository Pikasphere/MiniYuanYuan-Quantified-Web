#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team

"""用 PyTorch native 引擎（只读量化包）计算 30 条 val- 的 CE 与 top-1。

`tests/verify_ce.mjs` 在需要 native 基线时调用本脚本。必须用带 torch 的 Python
（推荐 `../MiniYuanYuan-Deploy/.venv-native/bin/python`）。输出写到 /tmp，不写
仓库。tokenizer 与 CE 口径直接复用 `miniyuanyuan_gsq_rco`，保证和量化仓库 eval
同口径：assistant-only labels、logits[:-1] 对 labels[1:]。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_ROOT = ROOT.parent / "MiniYuanYuan-Deploy"
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from app.engines.native_engine import NativeEngine  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="native CE/top-1 baseline for 30 val rows")
    parser.add_argument("--package", default=str(ROOT.parent / "MiniYuanYuan-GSQ-RCO" / "weights" / "packed" / "30.34m_moe_modeb_2.5bpp"))
    parser.add_argument("--upstream", default=str(ROOT.parent / "MiniYuanYuan"))
    parser.add_argument("--rows", default="/tmp/miniyuanyuan-web-val30.json")
    parser.add_argument("--out", default="/tmp/miniyuanyuan-web-native-ce.json")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or args.threads)))
    rows_payload = json.loads(Path(args.rows).read_text(encoding="utf-8"))
    rows = rows_payload.get("rows") or []

    engine = NativeEngine(
        package_dir=args.package,
        upstream_dir=args.upstream,
        repetition_penalty=1.0,
        no_repeat_ngram_size=999,
    )
    engine.load()
    tokenizer = engine._tokenizer
    adapter = engine._adapter
    adapter.model.eval()

    results = []
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    with torch.no_grad():
        for rec in rows:
            row = rec.get("row") or {}
            sample = tokenizer.encode_row(row, max_len=1088)
            ids = torch.tensor([list(sample.ids)], dtype=torch.long)
            out = adapter.forward_tokens(ids)
            logits = out["logits"][0].float()
            targets = torch.tensor(list(sample.labels[1:]), dtype=torch.long)
            logits = logits[:-1]
            mask = targets != -100
            if bool(mask.any()):
                selected = logits[mask]
                target = targets[mask]
                loss_sum = float(torch.nn.functional.cross_entropy(selected, target, reduction="sum"))
                tokens = int(mask.sum())
                correct = int((selected.argmax(dim=-1) == target).sum())
            else:
                loss_sum, tokens, correct = 0.0, 0, 0
            ce = loss_sum / tokens if tokens else 0.0
            total_loss += loss_sum
            total_tokens += tokens
            total_correct += correct
            results.append(
                {
                    "id": rec.get("id"),
                    "shard": rec.get("shard"),
                    "n_tokens": int(sample.n_tokens),
                    "n_loss_tokens": int(sample.n_loss_tokens),
                    "loss_sum": loss_sum,
                    "ce": ce,
                    "top1_correct": correct,
                    "top1_tokens": tokens,
                }
            )

    global_ce = total_loss / total_tokens if total_tokens else float("nan")
    payload = {
        "format": "miniyuanyuan-web/native_ce/1",
        "package": str(Path(args.package).resolve()),
        "rows": results,
        "global": {
            "rows": len(results),
            "tokens": total_tokens,
            "loss_sum": total_loss,
            "ce": global_ce,
            "ppl": math.exp(min(global_ce, 80.0)) if total_tokens else float("nan"),
            "top1_correct": total_correct,
            "top1_agreement": total_correct / total_tokens if total_tokens else 0.0,
        },
    }
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"native: {len(results)} rows / {total_tokens} tokens / CE {global_ce:.6f} / "
        f"top1 {payload['global']['top1_agreement']*100:.2f}% -> {out_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
