from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_cli_module():
    cli_path = Path(__file__).resolve().parents[2] / "tools" / "miniretain_cli.py"
    spec = importlib.util.spec_from_file_location("miniretain_cli_testmod", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_reading_guide_increments_page_numbers_from_page_index(tmp_path: Path):
    cli = _load_cli_module()
    doc = {
        "version": "document.v1",
        "pages": [
            {"page_index": 0, "blocks": [{"block_id": "p0b0001", "layout_role": "title", "text": "Title"}]},
            {"page_index": 1, "blocks": [{"block_id": "p1b0001", "layout_role": "body", "text": "Body 2"}]},
            {"page_index": 2, "blocks": [{"block_id": "p2b0001", "layout_role": "body", "text": "Body 3"}]},
        ],
    }
    trans = {
        "items": [
            {"block_id": "p0b0001", "translation": "标题"},
            {"block_id": "p1b0001", "translation": "第二页正文"},
            {"block_id": "p2b0001", "translation": "第三页正文"},
        ]
    }
    (tmp_path / "document.v1.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "translation.payload.json").write_text(json.dumps(trans), encoding="utf-8")

    md = cli.build_reading_guide(tmp_path, "demo", "job-1", {})
    headings = [line for line in md.splitlines() if line.startswith("### ")]
    assert headings == ["### 第 1 页", "### 第 2 页", "### 第 3 页"]


def test_build_reading_guide_page_number_precedence_and_fallback(tmp_path: Path):
    cli = _load_cli_module()
    doc = {
        "version": "document.v1",
        "pages": [
            {"page_number": 5, "blocks": []},
            {"number": 5, "blocks": []},
            {"blocks": []},
        ],
    }
    (tmp_path / "document.v1.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "translation.payload.json").write_text(json.dumps({"items": []}), encoding="utf-8")

    md = cli.build_reading_guide(tmp_path, "demo", "job-2", {})
    headings = [line for line in md.splitlines() if line.startswith("### ")]
    assert headings == ["### 第 5 页", "### 第 6 页", "### 第 3 页"]


def test_build_reading_guide_omits_empty_routed_providers_and_shows_model_version(tmp_path: Path):
    cli = _load_cli_module()
    doc = {"version": "document.v1", "pages": [{"page_index": 0, "blocks": []}]}
    (tmp_path / "document.v1.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "translation.payload.json").write_text(json.dumps({"items": []}), encoding="utf-8")

    meta = {
        "ocr": {
            "provider": "mineru",
            "blocks": 285,
            "stage_wall_ms": 57080,
            "routed_providers": {},
            "paddle_service": {"provider": "mineru", "model_version": "vlm"},
        }
    }
    md = cli.build_reading_guide(tmp_path, "dualmap", "job-3", meta)
    assert "`mineru (vlm)`，识别 `285` 块（耗时 `57080 ms`）" in md
    assert "路由 {}" not in md


def test_build_reading_guide_renders_non_empty_routed_providers(tmp_path: Path):
    cli = _load_cli_module()
    doc = {"version": "document.v1", "pages": [{"page_index": 0, "blocks": []}]}
    (tmp_path / "document.v1.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "translation.payload.json").write_text(json.dumps({"items": []}), encoding="utf-8")

    meta = {
        "ocr": {
            "provider": "auto",
            "blocks": 120,
            "stage_wall_ms": 3200,
            "routed_providers": {"pymupdf": 10, "paddle-http": 2},
        }
    }
    md = cli.build_reading_guide(tmp_path, "mixed", "job-4", meta)
    assert '`auto`，识别 `120` 块，路由 `{"pymupdf": 10, "paddle-http": 2}`（耗时 `3200 ms`）' in md
