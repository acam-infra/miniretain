"""Regression tests for Swarm audit fixes (missing translations & formula rendering)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr.normalize import _is_code_listing, _CAPTION_RE, normalize_pages
from llm.formula_protect import _looks_like_non_math_dollar, protect_formulas
from llm.openai_client import _is_verbatim_untranslated_echo
from render.math_normalizer import prepare_formula_for_render
from render.typst_renderer import _looks_like_currency_span, typst_rich_text_expr


def test_prose_with_single_snake_case_not_suppressed_as_code():
    sent = "We optimize the kv_cache eviction policy across all worker nodes during decoding."
    assert _is_code_listing(sent) is False
    assert _is_code_listing("x = compute_loss(y_hat, y_true)") is True
    assert _is_code_listing("kv_cache.evict(batch_size)") is True


def test_caption_regex_spares_body_prose():
    assert _CAPTION_RE.match("Table 8 compares different execution strategies on SWE-bench.") is None
    assert _CAPTION_RE.match("Algorithm 1 shows the TTL computation.") is None
    assert _CAPTION_RE.match("Table 8: Comparison of execution strategies.") is not None
    assert _CAPTION_RE.match("Figure 4. System architecture.") is not None


def test_normalize_preserves_asterisks_in_formula_and_honors_heading_hint():
    pages = [{
        "page_index": 0,
        "width": 612.0,
        "height": 792.0,
        "figure_regions": [],
        "table_regions": [],
        "blocks": [
            {
                "block_id": "p0b0000",
                "kind": "text",
                "text": "1 Introduction",
                "bbox": [50.0, 100.0, 200.0, 118.0],
                "font_size_pt": 14.0,
                "is_bold": True,
                "layout_role_hint": "heading",
            },
            {
                "block_id": "p0b0001",
                "kind": "formula",
                "text": "$$T_w^* = K_{curr} + w_s^*$$",
                "bbox": [50.0, 150.0, 300.0, 180.0],
                "font_size_pt": 10.0,
                "is_math_font": True,
                "policy": {"translate": False, "preserve_reason": "formula", "redact_source": False},
            },
        ],
    }]
    norm = normalize_pages(pages)
    blks = norm[0]["blocks"]
    assert blks[0]["layout_role"] == "heading"
    assert blks[0]["policy"]["translate"] is True
    assert "*" in blks[1]["text"]
    assert "T_w^*" in blks[1]["text"]


def test_currency_vs_digit_plus_math():
    assert _looks_like_currency_span("30+") is False
    assert _looks_like_non_math_dollar("30+") is False
    assert _looks_like_currency_span("50/kW") is True
    assert _looks_like_non_math_dollar("50/kW") is True
    expr = typst_rich_text_expr("到 $30+$ 秒")
    assert "#mi(`30+`)" in expr


def test_textcircled_and_upright_subscripts_and_plain_sec_pct():
    assert prepare_formula_for_render(r"\textcircled{\times}") == r"\otimes"
    assert prepare_formula_for_render(r"T_{max} + E_{early}") == r"T_{\mathrm{max}} + E_{\mathrm{early}}"
    assert prepare_formula_for_render(r"\widehat {L} _ {\mathrm{hist}}") == r"\widehat{L}_{\mathrm{hist}}"
    expr = typst_rich_text_expr(r"（$\S7$）和 $38\%$ 与 $§4$")
    assert "#mi(" not in expr
    assert "§7" in expr and "38%" in expr and "§4" in expr


def test_partial_translation_echo_caught_for_long_paragraphs():
    src = (
        "This paper presents a comprehensive system for scheduling large language model "
        "inference workloads across heterogeneous clusters with dynamic memory allocation "
        "and adaptive batching strategies to minimize tail latency."
    )
    # Only 2 CJK chars appended, rest untouched English
    partial = src + "（图1）"
    assert _is_verbatim_untranslated_echo({"text": src, "layout_role": "body"}, partial, "zh") is True
    good = "本文提出了一个面向异构集群的大语言模型推理调度系统，通过动态内存分配与自适应批处理策略降低尾延迟（图1）。"
    assert _is_verbatim_untranslated_echo({"text": src, "layout_role": "body"}, good, "zh") is False


def test_cluster_figure_regions_rejects_runaway_axis_and_spares_prose_and_headings():
    from ocr.normalize import cluster_figure_regions
    frs = cluster_figure_regions(
        drawing_rects=[[175.94, 52.07, 440.16, 34826.71], [-12.37, 52.90, 379.81, 273.50]],
        image_rects=[],
        page_width=612.0,
        page_height=792.0,
    )
    assert len(frs) == 1
    assert frs[0][0] >= 0.0 and frs[0][3] <= 792.0

    pages = [{
        "page_index": 0,
        "width": 612.0,
        "height": 792.0,
        "figure_regions": [[0.0, 50.0, 380.0, 275.0]],
        "table_regions": [],
        "blocks": [
            {
                "block_id": "p0b0000",
                "kind": "text",
                "text": "D. When is OGS-only rational, and when is hybrid required?",
                "bbox": [54.0, 100.0, 350.0, 112.0],
                "font_size_pt": 9.5,
            },
            {
                "block_id": "p0b0001",
                "kind": "text",
                "text": "Let B_min and B_max denote the battery level of satellite n, and let B_s(t) be the energy state over time.",
                "bbox": [53.7, 250.0, 294.0, 280.0],
                "font_size_pt": 9.65,
            },
        ],
    }]
    norm = normalize_pages(pages)
    for b in norm[0]["blocks"]:
        assert b["policy"]["translate"] is True
        assert b["layout_role"] != "figure_label"


def test_contained_in_parent_spares_titles_headings_and_unrelated_body():
    pages = [{
        "page_index": 0,
        "width": 612.0,
        "height": 792.0,
        "figure_regions": [],
        "table_regions": [],
        "blocks": [
            {
                "block_id": "p0b0000",
                "kind": "text",
                "text": "Constella: A Novel Framework for Distributed AI Inference",
                "bbox": [149.0, 114.0, 465.0, 142.0],
                "font_size_pt": 14.0,
                "layout_role_hint": "title",
            },
            {
                "block_id": "p0b0001",
                "kind": "text",
                "text": "A completely different body paragraph whose oversized MinerU bbox overlaps the title and another paragraph.",
                "bbox": [131.0, 114.0, 482.0, 248.0],
                "font_size_pt": 10.0,
            },
            {
                "block_id": "p0b0002",
                "kind": "text",
                "text": "Atmospheric loss and pointing loss are interpreted through the lumped factors in Section 3.",
                "bbox": [135.0, 160.0, 480.0, 210.0],
                "font_size_pt": 10.0,
            },
        ],
    }]
    norm = normalize_pages(pages)
    by_id = {b["block_id"]: b for b in norm[0]["blocks"]}
    assert by_id["p0b0000"]["policy"]["translate"] is True
    assert by_id["p0b0002"]["policy"]["translate"] is True


def test_http_400_gateway_io_timeout_classified_as_timeout_not_fatal():
    from llm.retry import classify_error
    exc = RuntimeError('LLM HTTP 400 (slot=m0-k0-ip0): {"error":{"message":"read tcp 100.99.0.3:8083: i/o timeout"}}')
    cat, _ = classify_error(exc)
    assert cat == "timeout"
