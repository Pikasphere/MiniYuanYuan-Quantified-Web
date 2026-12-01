# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 MiniLM-JS Team
"""Dual-license boundary tests for MiniYuanYuan-Web.

The repository separates Apache-2.0 engineering code (``src/``, ``tools/``,
``tests/``, ``scripts/``, ``web/app.js`` and ``docs/``) from CC BY-NC 4.0
model/weight/reference assets (``model/``, ``ref/``).  These tests enforce that
separation:

* every shipped code file declares ``SPDX-License-Identifier: Apache-2.0`` and
  the project copyright line; parsed bundles in ``web/dist/`` carry the same
  banner because ``scripts/build.sh`` injects it with esbuild;
* no legacy SPDX identifier for the retired licence survives anywhere;
* ``LICENSE``/``NOTICE``/``LICENSES/`` exist, are non-empty and keep their
  identifying text (Apache-2.0 full text, CC BY-NC 4.0 notice);
* ``NOTICE`` credits every Apache-2.0 upstream and the NC model upstream, and
  records the modifications (Apache License 2.0 Section 4);
* ``model/`` ships with the repository as CC BY-NC 4.0 data and keeps its NC
  notices; ``ref/`` stays outside the Apache-2.0 tree and gitignored;
* ``package.json`` declares ``Apache-2.0`` and no binary weight/corpus asset
  leaks into an Apache-2.0 directory.

Run with ``pytest tests/test_license_boundary.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Directories that must remain Apache-2.0-licensed per LICENSING.md.
# `model/` and `ref/` are deliberately absent: they are CC BY-NC 4.0 assets.
APACHE_CODE_DIRS = ("src", "tools", "tests", "scripts")
APACHE_CODE_FILES = ("web/app.js",)

# Code-ish extensions that must carry an SPDX header.
CODE_SUFFIXES = frozenset({".ts", ".mjs", ".js", ".py", ".sh", ".html"})

IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "node_modules",
    }
)

SPDX_HEADER = "SPDX-License-Identifier: Apache-2.0"
COPYRIGHT_HEADER = "Copyright 2026 MiniLM-JS Team"
MODIFIED_HEADER = "Modified by MiniLM-JS Team"
MIT_SPDX = "SPDX-License-Identifier:" + " MIT"

# Every key compliance file must exist, be non-empty and keep its identifying
# text.  Markers are compared case-insensitively.
REQUIRED_COMPLIANCE_FILES: dict[str, tuple[str, ...]] = {
    "LICENSE": ("Apache License", "Version 2.0", "APPENDIX"),
    "LICENSES/Apache-2.0.txt": ("Apache License", "Version 2.0"),
    "LICENSES/CC-BY-NC-4.0.txt": (
        "Attribution-NonCommercial 4.0",
        "https://github.com/deng-cn/MiniYuanYuan",
    ),
    "LICENSING.md": (
        "Apache License 2.0",
        "CC BY-NC 4.0",
        "model/",
        "ref/",
    ),
    "NOTICE": (
        "MiniYuanYuan",
        "CC BY-NC 4.0",
        "https://github.com/deng-cn/MiniYuanYuan",
        "Apache License, Version 2.0",
        "Modified by MiniLM-JS Team",
    ),
}

# Apache-2.0 upstreams that must be credited in NOTICE (Section 4).
APACHE_UPSTREAMS: dict[str, str] = {
    "GSQ": "https://github.com/IST-DASLab/GSQ",
    "RCO": "https://github.com/IST-DASLab/RCO",
    "GSQ-RCO-eval": "https://github.com/IST-DASLab/GSQ-RCO-eval",
}

# Files derived from the Apache-2.0 GSQ-RCO packed inference/export path.  They
# must keep the Apache 2.0 Section 4(b) modification statement in their header.
DERIVED_FILES: dict[str, tuple[str, ...]] = {
    "src/runtime/dequant.ts": ("GSQ-RCO", MODIFIED_HEADER),
    "src/runtime/generate.ts": ("GSQ-RCO", MODIFIED_HEADER),
    "src/runtime/model.ts": ("GSQ-RCO", MODIFIED_HEADER),
    "src/runtime/sampler.ts": ("GSQ-RCO", MODIFIED_HEADER),
    "src/runtime/tokenizer.ts": ("GSQ-RCO", MODIFIED_HEADER),
    "src/runtime/worker.ts": ("GSQ-RCO", MODIFIED_HEADER),
    "tools/export_web_model.py": ("GSQ-RCO", MODIFIED_HEADER),
}

# Binary weights, corpora and vocabulary artifacts must live in model/ or ref/,
# never inside an Apache-2.0 directory.
FORBIDDEN_FILE_SUFFIXES = frozenset(
    {
        ".7z",
        ".arrow",
        ".bin",
        ".ckpt",
        ".gguf",
        ".gz",
        ".h5",
        ".hdf5",
        ".jsonl",
        ".msgpack",
        ".npz",
        ".onnx",
        ".parquet",
        ".pt",
        ".pth",
        ".safetensors",
        ".tar",
        ".xz",
        ".zip",
    }
)
FORBIDDEN_FILE_NAMES = frozenset(
    {
        "merges.txt",
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "vocab_v2.json",
    }
)

# "MIT" may only survive in explicit third-party / build-dependency context.
MIT_ALLOWED_CONTEXT = ("esbuild", "devdependency", "devdependencies", "第三方", "third-party")


def _relative(path: Path) -> Path:
    return path.relative_to(REPO_ROOT)


def _iter_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        relative = _relative(path)
        if any(part in IGNORED_DIR_NAMES for part in relative.parts):
            continue
        if path.is_file():
            yield path


def _iter_code_files() -> list[Path]:
    files: list[Path] = []
    for directory_name in APACHE_CODE_DIRS:
        directory = REPO_ROOT / directory_name
        assert directory.is_dir(), (
            f"Apache-2.0 directory is missing: {directory_name!r} "
            f"(expected at {directory})"
        )
        files.extend(
            path for path in _iter_files(directory) if path.suffix in CODE_SUFFIXES
        )
    for relative_path in APACHE_CODE_FILES:
        path = REPO_ROOT / relative_path
        if path.is_file():
            files.append(path)
    return files


def _iter_text_files() -> Iterator[tuple[Path, str]]:
    """Yield (relative path, text) for every UTF-8 text file we ship.

    ``model/`` and ``ref/`` are skipped: they are NC binary/JSON artifacts and
    are checked separately by their own NC-notice tests.
    """
    for path in _iter_files(REPO_ROOT):
        relative = _relative(path)
        if relative.parts[0] in {"model", "ref"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable file
        yield relative, text


def _head(path: Path, lines: int = 15) -> str:
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[:lines])


def _nc_packages() -> list[Path]:
    model_dir = REPO_ROOT / "model"
    if not model_dir.is_dir():
        return []
    return sorted(
        package
        for package in model_dir.iterdir()
        if package.is_dir() and (package / "manifest.json").is_file()
    )


# ---------------------------------------------------------------------------
# Key compliance files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("relative_path", "markers"),
    sorted(REQUIRED_COMPLIANCE_FILES.items()),
    ids=sorted(REQUIRED_COMPLIANCE_FILES),
)
def test_required_compliance_file_exists_and_is_non_empty(
    relative_path: str, markers: tuple[str, ...]
) -> None:
    path = REPO_ROOT / relative_path
    assert path.is_file(), f"Missing required compliance file: {relative_path}"
    text = path.read_text(encoding="utf-8", errors="replace")
    assert text.strip(), f"Compliance file is empty: {relative_path}"
    folded = text.casefold()
    missing = [marker for marker in markers if marker.casefold() not in folded]
    assert not missing, (
        f"Compliance file {relative_path} lost required license markers: "
        + ", ".join(repr(marker) for marker in missing)
    )


def test_license_is_the_full_apache_2_0_text() -> None:
    """Apache 2.0 Section 4(a): recipients must receive the licence copy."""
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    folded = text.casefold()
    for marker in (
        "apache license",
        "version 2.0, january 2004",
        "terms and conditions for use, reproduction, and distribution",
        "redistribution.",
        "end of terms and conditions",
    ):
        assert marker in folded, f"LICENSE is missing the Apache 2.0 marker {marker!r}"
    # The retired MIT text must not survive as the repository licence.
    assert "permission is hereby granted, free of charge" not in folded


def test_spdx_reference_copy_matches_repository_license() -> None:
    """The SPDX reference copy in LICENSES/ must equal the repository LICENSE."""
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").strip()
    spdx_text = (
        REPO_ROOT / "LICENSES" / "Apache-2.0.txt"
    ).read_text(encoding="utf-8").strip()
    assert license_text == spdx_text, (
        "LICENSES/Apache-2.0.txt drifted from LICENSE; both must hold the "
        "verbatim Apache License 2.0 text"
    )


def test_notice_credits_every_apache_upstream_and_records_modifications() -> None:
    """Apache 2.0 Section 4(d): NOTICE must reproduce upstream attribution."""
    text = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    folded = text.casefold()
    for name, url in APACHE_UPSTREAMS.items():
        assert name.casefold() in folded, f"NOTICE does not credit {name}"
        assert url.casefold() in folded, f"NOTICE does not link {url}"
    assert "modified by minilm-js team" in folded, (
        "NOTICE must state the modifications applied to the upstream works"
    )
    # Build-time dependency and its MIT terms must be identified as such.
    assert "esbuild" in folded and "mit license" in folded, (
        "NOTICE must record esbuild as an MIT-licensed build-time dependency"
    )
    assert "2026-12-01" in folded, "NOTICE must keep the 2026-12-01 change log entry"


# ---------------------------------------------------------------------------
# SPDX headers on source files and build artifacts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "relative_path",
    [str(_relative(path)) for path in _iter_code_files()],
)
def test_code_file_declares_apache_spdx_header(relative_path: str) -> None:
    """Every shipped code file must declare Apache-2.0 and the copyright line."""
    path = REPO_ROOT / relative_path
    head = _head(path)
    assert SPDX_HEADER in head, (
        f"{relative_path} is missing {SPDX_HEADER!r} in its first lines"
    )
    assert COPYRIGHT_HEADER in head, (
        f"{relative_path} is missing {COPYRIGHT_HEADER!r} in its first lines"
    )
    assert MIT_SPDX not in head, (
        f"{relative_path} still declares the retired MIT licence"
    )


@pytest.mark.parametrize(
    ("relative_path", "markers"),
    sorted(DERIVED_FILES.items()),
    ids=sorted(DERIVED_FILES),
)
def test_derived_file_keeps_modification_statement(
    relative_path: str, markers: tuple[str, ...]
) -> None:
    """Apache 2.0 Section 4(b)/(c): modified files keep modification notices."""
    path = REPO_ROOT / relative_path
    assert path.is_file(), f"Derived module is missing: {relative_path}"
    head = _head(path, lines=20)
    for marker in markers:
        assert marker in head, (
            f"{relative_path} lost the upstream marker {marker!r} required by "
            "Apache License 2.0 Section 4(b)/(c)"
        )
    assert "Apache" in head, (
        f"{relative_path} must name the Apache License it is distributed under"
    )


def test_dist_bundles_carry_spdx_banner() -> None:
    """web/dist/*.js are generated; build.sh must inject the Apache-2.0 banner."""
    dist = REPO_ROOT / "web" / "dist"
    bundles = sorted(dist.glob("*.js"))
    if not bundles:
        pytest.skip("web/dist/ is not built; run ./scripts/build.sh first")
    for bundle in bundles:
        head = _head(bundle, lines=4)
        assert SPDX_HEADER in head, f"{_relative(bundle)} is missing the SPDX banner"
        assert COPYRIGHT_HEADER in head, (
            f"{_relative(bundle)} is missing the copyright banner"
        )


# ---------------------------------------------------------------------------
# No MIT SPDX anywhere; docs may only mention MIT for third-party build deps
# ---------------------------------------------------------------------------


def test_repository_has_no_mit_spdx_identifier() -> None:
    offenders = [
        str(relative)
        for relative, text in _iter_text_files()
        if MIT_SPDX in text
    ]
    assert not offenders, (
        "Code and documentation must declare Apache-2.0, not MIT:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_docs_only_mention_mit_for_third_party_build_dependencies() -> None:
    word = re.compile(r"\bMIT\b")
    offenders: list[str] = []
    for relative, text in _iter_text_files():
        if relative.suffix != ".md":
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not word.search(line):
                continue
            folded = line.casefold()
            if any(context in folded for context in MIT_ALLOWED_CONTEXT):
                continue
            offenders.append(f"{relative}:{lineno}: {line.strip()}")
    assert not offenders, (
        "Documentation still describes the project or model assets as MIT; "
        "only third-party/build-dependency mentions are allowed:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


# ---------------------------------------------------------------------------
# Model / reference assets stay outside the Apache-2.0 tree
# ---------------------------------------------------------------------------


def test_nc_directories_are_not_in_the_apache_license_tree() -> None:
    """model/ and ref/ must stay outside the Apache-2.0 directories."""
    apache_roots = {REPO_ROOT / name for name in APACHE_CODE_DIRS}
    for nc_name in ("model", "ref"):
        nc_path = REPO_ROOT / nc_name
        assert nc_path not in apache_roots, f"{nc_name}/ must not be an Apache-2.0 root"
        for root in apache_roots:
            assert not nc_path.is_relative_to(root), (
                f"{nc_name}/ must not live inside the Apache-2.0 tree {root}"
            )


def test_gitignore_keeps_nc_reference_fixtures_out_of_the_repository() -> None:
    """``model/`` ships under CC BY-NC 4.0; ``ref/`` fixtures stay gitignored."""
    lines = {
        line.strip().rstrip("/")
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "ref" in lines, "ref/ is a CC BY-NC 4.0 derivative and must stay gitignored"
    assert "model" not in lines, (
        "model/ ships with the repository under CC BY-NC 4.0; do not gitignore it"
    )


@pytest.mark.parametrize("package", _nc_packages(), ids=lambda p: p.name or "model")
def test_nc_model_package_keeps_its_notices(package: Path) -> None:
    """Locally exported packages must ship the NC licence and NOTICE."""
    license_file = package / "LICENSE-CC-BY-NC-4.0.txt"
    notice_file = package / "NOTICE.md"
    assert license_file.is_file(), f"{package.name} is missing LICENSE-CC-BY-NC-4.0.txt"
    assert notice_file.is_file(), f"{package.name} is missing NOTICE.md"
    license_text = license_file.read_text(encoding="utf-8")
    notice_text = notice_file.read_text(encoding="utf-8")
    for text, name in ((license_text, "LICENSE-CC-BY-NC-4.0.txt"), (notice_text, "NOTICE.md")):
        assert text.strip(), f"{package.name}/{name} is empty"
    assert "CC BY-NC 4.0" in license_text, (
        f"{package.name}/LICENSE-CC-BY-NC-4.0.txt must name CC BY-NC 4.0"
    )
    combined = (license_text + notice_text).casefold()
    assert "https://github.com/deng-cn/miniyuanyuan" in combined, (
        f"{package.name} notices must credit Deng / MiniYuanYuan"
    )
    assert "cc by-nc 4.0" in notice_text.casefold(), (
        f"{package.name}/NOTICE.md must state the CC BY-NC 4.0 terms"
    )


# ---------------------------------------------------------------------------
# No binary assets leak into Apache-2.0 directories; package.json is Apache
# ---------------------------------------------------------------------------


def _is_forbidden_asset(path: Path) -> bool:
    if path.name.casefold() in FORBIDDEN_FILE_NAMES:
        return True
    return any(
        suffix.casefold() in FORBIDDEN_FILE_SUFFIXES for suffix in path.suffixes
    )


def test_apache_directories_contain_no_binary_weights_or_corpora() -> None:
    offenders = [
        str(_relative(path))
        for directory_name in APACHE_CODE_DIRS
        for path in _iter_files(REPO_ROOT / directory_name)
        if _is_forbidden_asset(path)
    ]
    assert not offenders, (
        "Binary weight/corpus/vocabulary assets must live under model/ or ref/ "
        "(CC BY-NC 4.0), never in Apache-2.0 directories:\n"
        + "\n".join(f"  - {item}" for item in offenders)
    )


def test_package_json_declares_apache_license() -> None:
    data = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    assert data.get("license") == "Apache-2.0", (
        "package.json must declare the repository license as Apache-2.0"
    )
