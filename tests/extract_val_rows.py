#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team

"""从上游 `corpus/raw/*.jsonl.xz` 中取出 `ref/val_ce.json` 引用的 30 条 val- 原始行。

只在标准库内运行（lzma/json/glob），不需要 torch，也不依赖量化仓库。
输出给 `tests/verify_ce.mjs` 使用，避免在 Apache-2.0 仓库里提交 NC 语料片段。

用法：
    python3 tests/extract_val_rows.py \
        --ref ref/val_ce.json \
        --upstream ../MiniYuanYuan \
        --out /tmp/miniyuanyuan-web-val30.json
"""

from __future__ import annotations

import argparse
import glob
import json
import lzma
import os
import sys
from pathlib import Path


def find_upstream(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not (path / "corpus" / "raw").is_dir():
            raise SystemExit(f"上游目录缺少 corpus/raw: {path}")
        return path
    env = os.environ.get("MINIYUANYUAN_UPSTREAM") or os.environ.get("MINIMLM_UPSTREAM")
    if env:
        path = Path(env).expanduser().resolve()
        if (path / "corpus" / "raw").is_dir():
            return path
    # 默认与本仓库同级
    candidates = [
        Path(__file__).resolve().parents[2] / "MiniYuanYuan",
        Path(__file__).resolve().parents[1] / ".." / "MiniYuanYuan",
    ]
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "corpus" / "raw").is_dir():
            return candidate
    raise SystemExit("找不到上游目录，请传 --upstream 或设置 MINIYUANYUAN_UPSTREAM")


def iter_rows(path: Path):
    opener = lzma.open if path.suffix == ".xz" else open
    mode = "rt" if path.suffix == ".xz" else "r"
    with opener(path, mode, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="提取 val_ce.json 引用的 30 条上游留出集原始行")
    parser.add_argument("--ref", default="ref/val_ce.json", help="ref/val_ce.json 路径")
    parser.add_argument("--upstream", default=None, help="上游 MiniYuanYuan 目录")
    parser.add_argument("--out", default="/tmp/miniyuanyuan-web-val30.json", help="输出 JSON")
    args = parser.parse_args(argv)

    ref_path = Path(args.ref).resolve()
    upstream = find_upstream(args.upstream)
    payload = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_rows = payload.get("rows") or []
    if not ref_rows:
        raise SystemExit(f"{ref_path} 没有 rows")

    wanted = {str(row["id"]): row for row in ref_rows if row.get("id")}
    shards = []
    for row in ref_rows:
        shard = str(row.get("shard") or "")
        if shard and shard not in shards:
            shards.append(shard)

    raw_dir = upstream / "corpus" / "raw"
    found: dict[str, dict] = {}
    for shard in shards:
        path = raw_dir / shard
        if not path.is_file():
            # 有些 ref 记录的分片名与实际文件名可能有细微差异，按 ID 再扫全目录。
            continue
        for row in iter_rows(path):
            row_id = str(row.get("id") or "")
            if row_id in wanted and row_id not in found:
                found[row_id] = {"id": row_id, "shard": shard, "row": row}
        if len(found) == len(wanted):
            break

    missing = [row_id for row_id in wanted if row_id not in found]
    if missing:
        # 回退：扫描目录内所有分片，按目标 ID 查找。
        for path in sorted(raw_dir.glob("*.jsonl*")):
            if path.name not in shards:
                for row in iter_rows(path):
                    row_id = str(row.get("id") or "")
                    if row_id in wanted and row_id not in found:
                        found[row_id] = {"id": row_id, "shard": path.name, "row": row}
                if len(found) == len(wanted):
                    break
        missing = [row_id for row_id in wanted if row_id not in found]
    if missing:
        raise SystemExit(f"缺少 {len(missing)} 条 val 行，例如：{missing[:3]}")

    ordered = [found[str(row["id"])] for row in ref_rows]
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "format": "miniyuanyuan-web/val_rows/1",
                "source_ref": str(ref_path),
                "upstream": str(upstream),
                "rows": ordered,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"已写 {len(ordered)} 行 -> {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
