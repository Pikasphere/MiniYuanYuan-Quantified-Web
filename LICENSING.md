# 双许可边界

本仓库与上游 **GSQ、RCO、GSQ-RCO** 保持同一口径：**工程代码 Apache License 2.0，
模型/权重/评测夹具 CC BY-NC 4.0**。代码与上游同许可，避免混合许可歧义；
`model/`、`ref/` 是 MiniYuanYuan（CC BY-NC 4.0）的量化衍生品，仅限非商业使用。

## 目录与许可

| 路径 | 许可 | 内容 |
|---|---|---|
| `src/`（含 `src/runtime/`） | **Apache License 2.0** | TS 运行时：反量化、分词、前向、采样、生成、Worker 协议 |
| `tools/` | **Apache License 2.0** | `export_web_model.py` 导出器 |
| `scripts/` | **Apache License 2.0** | `build.sh`（esbuild 打包）、`serve.sh`（静态托管） |
| `tests/` | **Apache License 2.0** | Node 单测、对拍/CE/bench、E2E 驱动、许可边界测试 |
| `web/`（`index.html`、`app.js`、`styles.css`；`web/dist/` 为构建产物） | **Apache License 2.0** | 纯静态对话页与 Worker 构建产物 |
| `docs/` | **Apache License 2.0** | 格式契约、选型、导出、UI、验收文档 |
| `README.md`、`LICENSING.md`、`NOTICE` | **Apache License 2.0** | 仓库说明与合规元数据 |
| `model/`、`ref/` | **CC BY-NC 4.0** | MiniYuanYuan 量化衍生权重/词表，以及对拍与 CE 夹具 |

许可文本：

- `LICENSE` — Apache License 2.0 全文（适用于上述代码与文档）
- `LICENSES/Apache-2.0.txt` — Apache-2.0 SPDX 参考副本（与 `LICENSE` 同文本）
- `LICENSES/CC-BY-NC-4.0.txt` — CC BY-NC 4.0 声明（适用于 `model/`、`ref/`）

## 为什么是 Apache-2.0

1. **与上游同许可**：GSQ（IST-DASLab）、RCO（Helcig/Alistarh）、GSQ-RCO 均为
   Apache-2.0；本仓库的 packed 位布局、反量化与 30.34m 前向语义派生自
   GSQ-RCO packed 推理路径，保持同一许可满足 Apache §4 并避免歧义。
2. **专利授权**：Apache §3 提供明示专利许可，对量化/推理实现有实际意义。
3. **修改透明**：Apache §4(b) 要求对修改过的文件给出显著声明；派生文件头带
   SPDX 标识、版权行与 `Modified by MiniLM-JS Team, 2026-12-01` 声明。

## Apache-2.0 §4 义务

1. **§4(a)** 再分发时须附 `LICENSE`（Apache-2.0 全文）副本。
2. **§4(b)** 被修改的文件须保留显著的修改声明（见各文件头与 `NOTICE`）。
3. **§4(c)** 须保留上游版权、许可与免责声明（见 `NOTICE` 各上游条目）。
4. **§4(d)** 如仓库含 `NOTICE` 文件，再分发时须一并提供。

## model/ 与 ref/ 的 NC 边界

- `model/`（`weights.bin`、`tokenizer.json`、`manifest.json`）与 `ref/`
  （`logits.bin`、`parity.json`、`val_ce.json`）是 MiniYuanYuan 的量化衍生品
  与评测夹具，受 **CC BY-NC 4.0** 约束：仅限非商业使用，须署名
  Deng（https://github.com/deng-cn/MiniYuanYuan）并说明修改。
- 本仓库将导出的 `model/30.34m_moe_modeb_2.5bpp/` 作为 **CC BY-NC 4.0 数据**
  随仓库一同分发，包内的 `LICENSE-CC-BY-NC-4.0.txt` 与 `NOTICE.md` 必须保留；
  该目录不属于 Apache-2.0 代码授权。`ref/` 评测夹具不入库，需要时用
  `tools/export_web_model.py` 本地生成。
- **不得**把 `model/`、`ref/` 按 Apache-2.0 授权，也不得把整个仓库（含
  `model/`）作为单一 Apache-2.0 作品再分发；再分发时必须保留
  `LICENSES/CC-BY-NC-4.0.txt` 与包内 `NOTICE.md`。商业使用需另行取得上游
  作者书面许可。
- `tests/test_license_boundary.py` 会校验 `model/` 的 NC 声明完整，并确认
  `ref/` 仍被 `.gitignore` 排除。

## 再分发要求

分发源码或构建产物时，一并提供 `LICENSE`、`NOTICE` 与 `LICENSES/` 目录
（含 CC-BY-NC 声明）；`web/dist/*.js` 由 `scripts/build.sh` 通过 esbuild
`--banner:js` 注入 Apache-2.0 SPDX 头。构建期唯一依赖 esbuild（MIT，
devDependency，仅用于打包，不随运行时分发）。

## 自动检查

`tests/test_license_boundary.py` 校验：

- `LICENSE`/`NOTICE`/`LICENSES/` 两文件存在、非空且保留关键文本；
- `src/tools/tests/scripts` 下每个代码文件以及 `web/app.js` 含
  `SPDX-License-Identifier: Apache-2.0` 与版权行；
- 全仓不再出现已退役许可的 SPDX 标识；
- `model/` 不属于 Apache-2.0 扫描区，且随仓库分发时仍带
  `LICENSE-CC-BY-NC-4.0.txt` 与 `NOTICE.md`；`ref/` 被 `.gitignore` 排除；
- `package.json` 的 `license` 为 `Apache-2.0`，`web/dist/*.js` 带 SPDX banner。
