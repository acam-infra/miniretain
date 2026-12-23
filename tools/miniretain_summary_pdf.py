#!/usr/bin/env python3
"""Compact A4 "精读卡" PDF renderer for Miniretain ``*_Reading_Guide.md``.

Extracted (cleaned) from the archived ``acam-infra/paper-pipeline`` renderer
(``src/paper_pipeline/reporting/typst.py`` + ``typst_theme.py`` +
``docs/formula_rendering.md``) so the verified anti-footgun chain survives in
``acam-infra/miniretain`` without dragging in the archived job/layout DSL.

Pipeline (never deviate — see docs/formula_rendering.md):

    guide.md -> _normalize_math() -> pandoc --from=gfm+tex_math_dollars --to=typst
             -> typst compile -> <slug>_Summary.pdf

Invariants carried over verbatim from paper-pipeline:

* **Never inject Typst markup before pandoc.** Pandoc escapes anything that
  looks like Typst source, so an up-front ``#mi(...)`` rewrite prints literal
  ``#mi(...)`` into the PDF. Math stays LaTeX until pandoc's typst writer
  converts it to native Typst math.
* **No mitex.** A single non-standard macro aborts the whole compile
  (``error: unknown variable: argmax``). Pandoc degrades one bad equation to
  escaped literal TeX with a warning and still produces a PDF — for
  LLM-authored LaTeX, local degradation beats total failure.
* **``\\`` outside an environment kills the whole equation.** Block math
  containing a bare row break is wrapped in ``\\begin{aligned}...\\end{aligned}``
  because texmath rejects a top-level ``\\\\``.
* **``$`` inside code fences / inline code is stripped** so Typst raw regions
  print ``q_i`` instead of ``$q_i$``.

Offline CLI surface:

    miniretain-summary-pdf <guide.md> [-o <out.pdf>] [--title "..."] [--keep-typ]
    miniretain-summary-pdf --batch-dir <dir> [--recursive] [--skip-existing]
                           [--workers 2] [--out-dir <dir>]

Batch mode matches ``*_Reading_Guide.md`` and writes ``<slug>_Summary.pdf``
next to the guide (or into ``--out-dir``), so historical papers can be
back-filled without re-running OCR or the LLM stages.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GUIDE_SUFFIX = "_Reading_Guide.md"
SUMMARY_SUFFIX = "_Summary.pdf"
AI_SUMMARY_SUFFIX = "_AI_Summary.md"

# ---------------------------------------------------------------------------
# Math normalisation (paper-pipeline parity)
# ---------------------------------------------------------------------------

_DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH = re.compile(r"\$(?!\$)(.+?)(?<!\$)\$", re.DOTALL)
# A fenced block (kept together with its fence lines) or an inline code span.
# Math inside either is verbatim text for pandoc, so the delimiters would be
# printed literally instead of typeset.
_CODE_REGION = re.compile(
    r"(?ms)^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*\1[^\n]*$|\Z)|`[^`\n]+`",
)


def _display_math_body(latex: str) -> str:
    """Wrap a bare ``\\\\`` row break in ``aligned``; texmath rejects it bare."""
    body = latex.strip()
    if "\\\\" in body and "\\begin{" not in body:
        return f"\\begin{{aligned}} {body} \\end{{aligned}}"
    return body


def _verbatim_math(code: str) -> str:
    """Drop math delimiters that a code region would otherwise print literally."""
    code = _DISPLAY_MATH.sub(lambda m: m.group(1).strip(), code)
    return _INLINE_MATH.sub(lambda m: m.group(1), code)


def _prose_math(markdown: str) -> str:
    return _DISPLAY_MATH.sub(lambda m: f"$${_display_math_body(m.group(1))}$$", markdown)


# A LaTeX *text* control sequence (\S, \dag, \copyright, ...) is not a math
# symbol pandoc knows. texmath rejects the control sequence, drops the WHOLE
# equation back to literal source and only warns — so `$\S8.1$` reaches the
# reader as `$\S8.1$`. Rewrite these to their Unicode glyphs before pandoc sees
# them; texmath converts the literal glyph (\S -> § -> `section`) cleanly.
# Guards keep `\mathcal{S}`, `\sum`, `\\S` and `\Sfoo` untouched.
LATEX_TEXT_SYMBOLS = {
    "\\S": "\u00a7",
    "\\P": "\u00b6",
    "\\dag": "\u2020",
    "\\ddag": "\u2021",
    "\\copyright": "\u00a9",
    "\\textcopyright": "\u00a9",
    "\\textregistered": "\u00ae",
    "\\texttrademark": "\u2122",
    "\\pounds": "\u00a3",
    "\\euro": "\u20ac",
    "\\EUR": "\u20ac",
    "\\textdegree": "\u00b0",
    "\\degree": "\u00b0",
    "\\textmu": "\u00b5",
    "\\textasciitilde": "~",
    "\\textunderscore": "_",
    "\\textendash": "\u2013",
    "\\textemdash": "\u2014",
    "\\ldots": "\u2026",
    "\\dots": "\u2026",
    "\\textbullet": "\u2022",
    "\\checkmark": "\u2713",
}
_LATEX_TEXT_RE = re.compile(
    r"(?<![A-Za-z\\])("
    + "|".join(re.escape(key) for key in sorted(LATEX_TEXT_SYMBOLS, key=len, reverse=True))
    + r")(?![A-Za-z])"
)


def _rescue_latex_text_symbols(markdown: str) -> str:
    """Replace LaTeX text control sequences that texmath would reject outright."""
    return _LATEX_TEXT_RE.sub(lambda m: LATEX_TEXT_SYMBOLS[m.group(1)], markdown)


def _normalize_math(markdown: str) -> str:
    """Hand LaTeX math to pandoc in the shape its typst writer accepts.

    Pandoc's typst writer converts ``$...$`` / ``$$...$$`` into native Typst
    math itself, and it escapes anything that merely looks like Typst markup in
    the source. Math must therefore stay LaTeX here: injecting ``#mi(...)`` up
    front only produces a literal ``\\#mi(...)`` in the output.
    """
    out: list[str] = []
    position = 0
    markdown = _rescue_latex_text_symbols(markdown)
    for match in _CODE_REGION.finditer(markdown):
        out.append(_prose_math(markdown[position:match.start()]))
        out.append(_verbatim_math(match.group(0)))
        position = match.end()
    out.append(_prose_math(markdown[position:]))
    return "".join(out)


# ---------------------------------------------------------------------------
# Post-pandoc Typst fixups (paper-pipeline parity)
# ---------------------------------------------------------------------------

# Pandoc's typst writer emits a call for a Markdown horizontal rule and renames
# it between releases: `#horizontalrule` up to 3.1.x, `#divider()` by 3.10.
# Neither is defined by any Typst version, so the writer assumes a template
# supplies it — and an unrecognised name aborts the compile with
# "unknown variable". Match every spelling rather than pinning a pandoc version.
_BLOCK_RULE_RE = re.compile(r"#(?:horizontalrule|divider)(?:\(\))?")

# Pandoc 3.1.3's typst writer targets a pre-0.13 symbol set. Where the old name
# is a bare identifier the preamble rebinds it, but a renamed *modifier* such as
# `angle.l` is a field access no `#let` can intercept, so rewrite those tokens.
_LEGACY_SYMBOLS = {
    "angle.l": "chevron.l",   # \langle
    "angle.r": "chevron.r",   # \rangle
    "times.circle": "times",  # \otimes in pre-0.13 pandoc
}
_LEGACY_SYMBOL_RE = re.compile(
    r"(?<![\w.])(" + "|".join(re.escape(k) for k in _LEGACY_SYMBOLS) + r")(?![\w.])"
)

# Guide images are addressed relative to the guide's directory, which is the
# Typst root; `../` escapes the root and aborts the compile.
_ESCAPING_ASSET_RE = re.compile(r'(#image\(\s*")(?:\.\./)+')


def _retarget_block_helpers(typst: str) -> str:
    return _BLOCK_RULE_RE.sub("#line(length: 100%)", typst)


def _retarget_legacy_symbols(typst: str) -> str:
    return _LEGACY_SYMBOL_RE.sub(lambda m: _LEGACY_SYMBOLS[m.group(1)], typst)


def _reroot_asset_paths(typst: str) -> str:
    return _ESCAPING_ASSET_RE.sub(r"\1", typst)


# Page locations are useful only to the OCR/LLM stages; they make the reader
# card noisy, so strip them defensively even for older guides.
_PAGE_ANNOTATIONS = (
    re.compile(r"\s*\[页码\s*[：:]\s*[^\]]+\]"),
    re.compile(r"[；;，,]?\s*页码\s*[：:]\s*\d+(?:\s*[-–,，]\s*\d+)*"),
    re.compile(r"\s*来源\s*[：:]\s*OCR\s*第\s*\d+\s*页。?"),
)


def _strip_page_annotations(markdown: str) -> str:
    for pattern in _PAGE_ANNOTATIONS:
        markdown = pattern.sub("", markdown)
    return markdown


# Provenance chips: miniretain guides label claims with `[作者明确陈述]` etc.
_PROVENANCE_LABEL = re.compile(
    r"#strong\[\\?\["
    r"(作者明确陈述|实验支持|基于文中逻辑的推断|背景知识)"
    r"\\?\]\]"
)
_PROVENANCE_STYLE = {
    "作者明确陈述": ("rgb(19, 109, 143, 14%)", "rgb(15, 86, 118)"),
    "实验支持": ("rgb(38, 137, 86, 14%)", "rgb(24, 102, 60)"),
    "基于文中逻辑的推断": ("rgb(214, 136, 31, 18%)", "rgb(148, 85, 0)"),
    "背景知识": ("rgb(108, 80, 154, 13%)", "rgb(82, 57, 126)"),
}


def _render_provenance_labels(typst: str) -> str:
    def chip(match: re.Match[str]) -> str:
        label = match.group(1)
        background, foreground = _PROVENANCE_STYLE[label]
        return (
            f'#box(inset: (x: 4.5pt, y: 1.3pt), radius: 3pt, fill: {background})['
            f'#text(size: 8.1pt, weight: "bold", fill: {foreground})[{label}]]'
        )

    return _PROVENANCE_LABEL.sub(chip, typst)


# ---------------------------------------------------------------------------
# Numbered "[p.N]" style source chips inside prose (miniretain guide flavour)
# ---------------------------------------------------------------------------

_PAGE_CHIP_RE = re.compile(r"(?:#strong\[)?\\?\[p\.\s*(\d+)\\?\](?:\])?")


def _render_page_chips(typst: str) -> str:
    def chip(match: re.Match[str]) -> str:
        return (
            '#box(inset: (x: 3.5pt, y: 1pt), radius: 2.5pt, fill: rgb(25, 79, 95, 12%))['
            f'#text(size: 7.6pt, weight: "bold", fill: rgb(25, 79, 95))[p.{match.group(1)}]]'
        )

    return _PAGE_CHIP_RE.sub(chip, typst)


# ---------------------------------------------------------------------------
# Typst preamble — compact A4 academic reading card
# ---------------------------------------------------------------------------

def _typst_str(value: str) -> str:
    """Quote a Python string as a Typst string literal.

    Every guide-derived value that reaches a `#let`/function argument must go
    through here: a stray `"` or backslash is otherwise interpolated verbatim
    and turns the whole program into `error: expected comma`.
    """
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", " ")
        .replace("\r", " ")
    )
    return f'"{escaped}"'


def preamble(title: str, subtitle: str, source_label: str) -> str:
    """Every ``#let`` the rendered document depends on, plus page/text setup."""
    safe_title = _typst_str(title)
    safe_subtitle = _typst_str(subtitle)
    safe_source = _typst_str(source_label)
    return f'''// Pandoc 3.1.3's typst writer still emits pre-0.13 math identifiers
// (\\cap -> sect, \\partial -> diff) which Typst 0.15 no longer defines and
// which would abort the whole compile with "unknown variable".
#let sect = math.inter
#let diff = math.partial
#let document-title = {safe_title}
#let document-subtitle = {safe_subtitle}
#let document-source = {safe_source}

#set document(title: document-title, author: "miniretain-summary-pdf")
#set page(
  paper: "a4",
  margin: (x: 32pt, y: 34pt),
  header: context {{
    set text(font: "Noto Sans CJK SC", size: 7.6pt, fill: luma(130))
    grid(
      columns: (1fr, auto),
      align: (left, right),
      [ #document-source ],
      [ #document-subtitle ],
    )
    v(-4pt)
    line(length: 100%, stroke: 0.4pt + luma(205))
  }},
  footer: context {{
    set text(font: "Noto Sans CJK SC", size: 7.6pt, fill: luma(140))
    grid(
      columns: (1fr, auto),
      [ #text(fill: rgb(25, 79, 95))[miniretain · 精读总结卡] ],
      [ #counter(page).display("1 / 1", both: true) ],
    )
  }},
)
#set text(font: ("Noto Sans CJK SC", "LXGW WenKai", "Noto Sans", "DejaVu Sans"), size: 9.4pt, lang: "zh", region: "cn", cjk-latin-spacing: auto)
#show math.equation: set text(font: ("New Computer Modern Math", "Latin Modern Math", "DejaVu Serif"))
#set par(justify: true, leading: 0.9em, spacing: 0.82em)
#set list(indent: 1.3em, body-indent: 0.5em, spacing: 0.5em)
#set enum(indent: 1.3em, body-indent: 0.5em, spacing: 0.5em)
#set strong(delta: 350)
#show heading.where(level: 1): set block(above: 1.0em, below: 0.6em)
#show heading.where(level: 2): set block(above: 0.92em, below: 0.5em, inset: (x: 9pt, y: 5pt), fill: luma(245), radius: 3pt, stroke: (rest: none, left: 4pt + rgb(25, 79, 95)))
#show heading.where(level: 3): set block(above: 0.9em, below: 0.5em)
#show heading.where(level: 4): set block(above: 0.5em, below: 0.3em)
#show heading.where(level: 1): it => [
  #text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 16.4pt, weight: "bold", tracking: 0.022em, fill: rgb(25, 79, 95))[#it.body]
  #v(-4pt)
  #line(length: 100%, stroke: 0.6pt + rgb(25, 79, 95))
]
#show heading.where(level: 2): it => [#text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 12.6pt, weight: "bold", tracking: 0.016em, fill: rgb(25, 79, 95))[#it.body]]
#show heading.where(level: 3): it => [#text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 10.9pt, weight: "bold", tracking: 0.012em, fill: rgb(40, 110, 130))[#it.body]]
#show heading.where(level: 4): it => [#text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 10pt, weight: "bold", fill: luma(80))[#it.body]]
#show strong: it => text(weight: "bold", fill: rgb(25, 79, 95))[#it]
#set table(
  stroke: (x, y) => if y == 0 {{ (bottom: 1.4pt + rgb(25, 79, 95)) }} else {{ 0.4pt + luma(215) }},
  fill: (col, row) => if row == 0 {{ rgb(25, 79, 95, 10%) }} else if calc.even(row) {{ luma(252) }} else {{ white }},
  inset: (x: 5.5pt, y: 4.6pt),
)
#show table.cell.where(y: 0): set text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 8.6pt, weight: "bold", fill: rgb(25, 79, 95))
#show figure.caption: set text(size: 8.6pt, fill: luma(80))
#show quote: it => block(
  width: 100%,
  inset: (left: 10pt, top: 4pt, bottom: 4pt, right: 6pt),
  fill: luma(248),
  stroke: (left: 2.6pt + rgb(25, 79, 95)),
)[#it.body]
#show raw.where(block: true): it => block(
  width: 100%,
  fill: luma(247),
  stroke: 0.5pt + luma(215),
  radius: 3pt,
  inset: (x: 8pt, y: 6pt),
  text(font: ("DejaVu Sans Mono", "Noto Sans Mono CJK SC"), size: 8.2pt, it),
)
#show raw.where(block: false): it => box(
  fill: luma(243),
  inset: (x: 2.5pt, y: 0.6pt),
  radius: 2pt,
  text(font: ("DejaVu Sans Mono", "Noto Sans Mono CJK SC"), size: 8.4pt, it),
)
#show link: it => text(fill: rgb(19, 109, 143))[#it]

#let card-box(
  title: none,
  tag: none,
  tag-color: rgb(25, 79, 95),
  stroke-color: rgb(25, 79, 95),
  fill-color: rgb(250, 252, 253),
  body,
) = block(
  width: 100%,
  breakable: true,
  radius: 4.5pt,
  stroke: (left: 3.2pt + stroke-color, rest: 0.6pt + stroke-color.lighten(65%)),
  fill: fill-color,
  inset: (x: 8.5pt, y: 7pt),
  [
    #if title != none or tag != none [
      #grid(
        columns: (auto, 1fr),
        gutter: 6pt,
        align: horizon,
        [
          #if tag != none [
            #box(
              fill: tag-color,
              radius: 2.5pt,
              inset: (x: 4.5pt, y: 2pt),
            )[#text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 7.4pt, weight: "bold", fill: white)[#tag]]
          ]
        ],
        [
          #if title != none [
            #text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 9.4pt, weight: "bold", fill: stroke-color)[#title]
          ]
        ],
      )
      #v(3.2pt)
    ]
    #body
  ],
)
#let blockquote(body) = block(
  width: 100%,
  inset: (left: 11pt, top: 4.5pt, bottom: 4.5pt),
  fill: luma(248),
  stroke: (left: 2.8pt + rgb(25, 79, 95)),
)[#body]
#let meta-chip(label, value) = box(
  inset: (x: 5pt, y: 2.2pt),
  radius: 3pt,
  fill: rgb(25, 79, 95, 9%),
  stroke: 0.4pt + rgb(25, 79, 95, 22%),
)[
  #text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 7.4pt, fill: luma(105))[#label]
  #h(2pt)
  #text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 7.8pt, weight: "bold", fill: rgb(25, 79, 95))[#value]
]
'''


def _cover(title: str, subtitle: str, source_label: str, meta: dict[str, Any]) -> str:
    """Build the cover block with the metadata chips fully expanded.

    The chips are inlined into the literal instead of being handed to Typst
    through a variable: inside a content block a trailing bare `#name` is parsed
    as markup-first and resolves as an undefined variable in Typst 0.15 — which
    would abort the whole compile over a cosmetic header.
    """
    rendered_chips = " ".join(
        f"#meta-chip({_typst_str(label)}, {_typst_str(chip_value)})"
        for label, chip_value in meta.items()
        if chip_value
    ) or '#text(size: 8pt, fill: luma(120))[miniretain · summary card]'
    return f'''#block(width: 100%, inset: (x: 11pt, y: 10pt), radius: 6pt, fill: rgb(248, 251, 252), stroke: 1pt + rgb(25, 79, 95, 26%))[
  #text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 8.2pt, weight: "bold", fill: rgb(25, 79, 95, 75%))[MINIRETAIN · 紧凑精读总结卡]
  #v(3pt)
  #text(font: ("Noto Sans CJK SC", "Noto Sans"), size: 17pt, weight: "bold", fill: rgb(25, 79, 95), hyphenate: false)[#document-title]
  #v(4pt)
  #text(size: 9pt, fill: luma(95))[#document-source]
  #v(5pt)
  #line(length: 100%, stroke: 0.5pt + rgb(25, 79, 95, 22%))
  #v(5pt)
  {rendered_chips}
]
'''


# ---------------------------------------------------------------------------
# Markdown -> Typst -> PDF
# ---------------------------------------------------------------------------


class SummaryPdfError(RuntimeError):
    """Raised when pandoc or typst refuses to produce a document."""


@dataclass
class CompileStats:
    pages: int | None = None
    size_bytes: int = 0
    elapsed_s: float = 0.0
    warnings: list[str] = field(default_factory=list)
    ai_summary: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "pages": self.pages,
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / (1024 * 1024), 3),
            "elapsed_s": round(self.elapsed_s, 3),
            "warnings": self.warnings,
            "ai_summary": self.ai_summary,
        }


def _which(command: str) -> str | None:
    found = shutil.which(command)
    if found:
        return found
    # User-space fallbacks: `cc` keeps typst in ~/.local/bin and pandoc in
    # ~/.local/opt; a non-login shell may not carry ~/.local/bin on PATH.
    for candidate in (
        Path.home() / ".local" / "bin" / command,
        Path.home() / ".local" / "opt" / f"{command}-3.1.3" / "bin" / command,
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


# ---------------------------------------------------------------------------
# Optional LLM causal-deconstruction summary (paper-pipeline parity)
# ---------------------------------------------------------------------------

# Extracted from the archived paper-pipeline 8-section causal decomposition:
# every sentence must open with an evidence tag and close with a page marker,
# so the rendered card stays auditable instead of reading as free-floating prose.
LLM_SUMMARY_PROMPT = """你是资深论文精读编辑。请把下面这份论文双语精读导读，重写成一份**因果解构式**中文精读总结。

硬性要求：
1. 严格使用下列 8 个二级标题，顺序不可变、不可增减：
## 1. 一句话总览
## 2. 根问题与研究动机
## 3. 现有方法为何不够
## 4. 核心洞见与关键假设
## 5. 系统设计与关键机制
## 6. 关键实验结果与消融
## 7. 局限性与适用边界
## 8. 速读索引与核心术语表
2. 每一句陈述**句首必须**标注证据来源，只能取这四个标签之一：
   `[作者明确陈述]` · `[实验支持]` · `[基于文中逻辑的推断]` · `[背景知识]`
3. 凡是来自论文正文的事实，**句末**追加页码标注 `[页码：N]`（N 取自导读中的 `第 N 页`）。
4. 保留导读中的关键数字、指标、公式符号；数学公式用 `$...$`（行内）或 `$$...$$`（独立成行）。
5. 不要写参考文献、不要写目录、不要复述原文大段译文；总长度控制在 1200~2000 字。
6. 第 8 节用表格列出 5~10 个核心术语（术语 / 含义 / 首次出现页码）。

直接输出 Markdown 正文，不要任何前言或收尾说明。

================ 论文精读导读 ================
{guide}
"""


def _load_llm_config(config_path: Path | None) -> dict[str, str]:
    """Read llm.base_url / api_key / model from miniretain.yaml without PyYAML.

    The file is a flat two-level YAML document; a regex walk over the ``llm:``
    block is enough and avoids adding a dependency to a stdlib-only tool.
    Env vars override everything so the CLI stays scriptable.
    """
    cfg: dict[str, str] = {
        "base_url": "http://127.0.0.1:8083/v1",
        "model": "gemini-3.6-flash",
        "api_key": "",
        "timeout": "300",
    }
    candidates = [config_path] if config_path else [
        Path("/home/ccds/miniretain/miniretain.yaml"),
        Path.home() / "miniretain" / "miniretain.yaml",
        Path.home() / ".config" / "miniretain" / "cli.yaml",
    ]
    for candidate in candidates:
        if not candidate or not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8")
        except OSError:
            continue
        block = re.search(r"(?ms)^llm:\s*\n(?P<body>(?:[ \t]+.*\n?)*)", text)
        if not block:
            continue
        body = block.group("body")
        for key, pattern in (
            ("base_url", r"^\s+base_url:\s*[\"']?(?P<v>[^\"'\n]+)"),
            ("model", r"^\s+model:\s*[\"']?(?P<v>[^\"'\n]+)"),
            ("api_key_file", r"^\s+api_key_file:\s*[\"']?(?P<v>[^\"'\n]+)"),
            ("api_key", r"^\s+api_key:\s*[\"']?(?P<v>[^\"'\n]+)"),
            ("timeout_ms", r"^\s+timeout_ms:\s*[\"']?(?P<v>[^\"'\n]+)"),
        ):
            found = re.search(pattern, body, re.MULTILINE)
            if not found:
                continue
            value = found.group("v").strip()
            if key == "api_key_file":
                key_file = Path(value).expanduser()
                if key_file.is_file():
                    cfg["api_key"] = key_file.read_text(encoding="utf-8").strip()
            elif key == "timeout_ms":
                try:
                    cfg["timeout"] = str(max(30, int(value) // 1000))
                except ValueError:
                    pass
            else:
                cfg[key] = value
        break

    env_key = os.environ.get("MINIRETAIN_LLM_API_KEY")
    if env_key:
        cfg["api_key"] = env_key.strip()
    for env_name, field in (
        ("MINIRETAIN_LLM_BASE_URL", "base_url"),
        ("MINIRETAIN_LLM_MODEL", "model"),
    ):
        override = os.environ.get(env_name)
        if override:
            cfg[field] = override.strip()
    return cfg


def _call_llm(messages: list[dict[str, str]], cfg: dict[str, str], model: str) -> str:
    """POST to the local OpenAI-compatible gateway with proxies disabled.

    The gateway is on 127.0.0.1; any inherited http(s)_proxy would route a
    loopback call through the proxy pool and fail, so ProxyHandler({}) is
    mandatory here, not an optimisation.
    """
    import urllib.request

    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": 0.3, "stream": False},
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    timeout = float(cfg.get("timeout", "300"))
    with opener.open(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    choices = body.get("choices") or []
    if not choices:
        raise SummaryPdfError(f"LLM gateway returned no choices: {str(body)[:300]}")
    content = (choices[0].get("message") or {}).get("content") or ""
    if not content.strip():
        raise SummaryPdfError("LLM gateway returned an empty completion")
    return content.strip()


def generate_llm_summary(
    guide_path: Path,
    *,
    config_path: Path | None = None,
    model: str | None = None,
) -> str:
    """Turn a Reading Guide into an 8-section causal-deconstruction summary."""
    markdown = guide_path.read_text(encoding="utf-8")
    cfg = _load_llm_config(config_path)
    use_model = model or cfg["model"]
    # The guide can be hundreds of KB; keep the prompt bounded so the local
    # gateway does not silently truncate from the front (which would drop the
    # abstract and the problem statement).
    budget = 40000
    if len(markdown) > budget:
        markdown = markdown[:budget] + "\n\n…（导读已截断，请基于以上内容总结）"
    messages = [
        {
            "role": "system",
            "content": "你是严谨的学术论文精读编辑，只依据给定导读作答，绝不编造论文未提及的实验或数字。",
        },
        {"role": "user", "content": LLM_SUMMARY_PROMPT.replace("{guide}", markdown)},
    ]
    return _call_llm(messages, cfg, use_model)


def markdown_to_typst(markdown: str, pandoc_command: str) -> tuple[str, list[str]]:
    """Convert GFM+LaTeX markdown into Typst source, with pandoc warnings."""
    preprocessed = _normalize_math(markdown)
    completed = subprocess.run(
        [pandoc_command, "--from=gfm+tex_math_dollars", "--to=typst", "--wrap=none"],
        input=preprocessed,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise SummaryPdfError(
            f"pandoc conversion failed (rc={completed.returncode}): "
            f"{(completed.stderr or completed.stdout).strip()[:2000]}"
        )
    warnings = [ln.strip() for ln in (completed.stderr or "").splitlines() if ln.strip()]
    typst = _retarget_block_helpers(completed.stdout.strip())
    typst = _retarget_legacy_symbols(typst)
    typst = _reroot_asset_paths(typst)
    typst = _render_page_chips(typst)
    return _render_provenance_labels(typst), warnings


_TITLE_LINE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


_CORE_TITLE_RE = re.compile(
    r"^[-*]\s+\*\*\[TITLE[^\]]*\]\*\*\s*(?P<value>.+?)\s*$", re.MULTILINE
)


def _clean_core_title(raw: str) -> str:
    """Pull the paper title out of a `[TITLE · pXbY]` bullet's value.

    The bullet looks like ``**区域 p0b0000**: The real title`` or
    ``**[TITLE · `p0b0000`]** 真实标题``; the raw OCR/TITLE segment is often
    prefixed with an English stub such as
    ``how distributed inference is executed, ... SpaceMoE: Towards ...``,
    so prefer the longest sentence-like clause after a `Title:`/`标题:` marker
    when one is present.
    """
    value = re.sub(r"[`*]", "", raw).strip()
    # `原文: `...`` / `Title: ...` follow-ups carry the canonical string.
    followup = re.search(r"(?:原文|标题|Title)\s*[：:]\s*(?P<t>.+)$", value)
    if followup:
        value = followup.group("t").strip().strip("`")
    value = re.sub(r"\s+", " ", value).strip(" ·—-")
    # The TITLE bullet sometimes carries the paper's opening sentence before
    # the actual title (pandoc concatenated them):
    # "分布式推理的执行方式带来了新的挑战与机遇。SpaceMoE：面向…"
    # A concrete "<Name>：/:" colon later in the string marks where the title
    # starts, so drop the leading prose when a colon-delimited title follows.
    if "：" in value or ":" in value:
        idx = min(
            (i for i in (value.find("："), value.find(":")) if i > 0),
            default=-1,
        )
        head = value[:idx]
        # Only strip sentences that read as prose (not part of the title itself).
        if idx > 0 and ("。" in head or "，" in head):
            value = value[head.rfind("。") + 1 :].strip() if "。" in head else value[idx:].strip()
    return value


def derive_title(markdown: str, fallback: str) -> tuple[str, str]:
    """Split the guide's H1 into a readable title and its source label.

    A Miniretain H1 is ``# arxiv_2407_00079 — Miniretain 双语精读速览报告``: the
    left half is a slug, not a title. Printing that as the cover headline and
    repeating it in the header reads as a bug, so when the H1 degenerates to a
    slug/Miniretain boilerplate we lift the paper's real title from the
    guide's `[TITLE · ...]` bullet instead and keep the slug as source label.
    """
    match = _TITLE_LINE_RE.search(markdown)
    raw = match.group(1).strip() if match else ""
    heading, heading_source = "", ""
    if raw:
        # Miniretain guides use "<arxiv_id> — Miniretain 双语精读速览报告".
        parts = re.split(r"\s+[—–-]\s+", raw, maxsplit=1)
        if len(parts) == 2 and parts[0].strip():
            heading, heading_source = parts[1].strip(), parts[0].strip()
        else:
            heading = raw

    core_match = _CORE_TITLE_RE.search(markdown)
    core = _clean_core_title(core_match.group("value")) if core_match else ""

    degenerated = (
        not heading
        or "miniretain" in heading.lower()
        or re.fullmatch(r"arxiv[_\-\s]*[\d_v.\-]+", heading, re.IGNORECASE) is not None
    )
    if degenerated and core:
        return core, heading_source or fallback
    if heading:
        return heading, heading_source
    if core:
        return core, fallback
    return fallback, ""


_META_BULLET_RE = re.compile(
    r"^-\s+\*\*(?P<label>[^*]+)\*\*:\s*(?P<value>.+?)\s*$", re.MULTILINE
)


def extract_meta(markdown: str, limit: int = 4) -> dict[str, str]:
    """Lift the guide's 对账摘要 bullets into header chips.

    Values are noise-stripped before clipping: a raw `[:38]` slice cut
    `LLM 翻译统计` mid-word at `(耗时 1` and kept an empty `路由 {}`, both of
    which looked like corruption on the cover.
    """
    chips: dict[str, str] = {}
    for match in _META_BULLET_RE.finditer(markdown):
        label = match.group("label").strip()
        value = re.sub(r"[`*]", "", match.group("value")).strip()
        # Drop timing parentheticals, routing dicts and batch/retry counters
        # that carry no meaning on a cover card.
        value = re.sub(r"[（(]\s*耗时[^）)]*[）)]", "", value)
        value = re.sub(r"路由\s*\{[^}]*\}", "", value)
        value = re.sub(r"批次\s*\d+\s*[，,]?\s*重试\s*\d+", "", value)
        # Guide values routinely contain Typst-hostile fragments —
        # `路由 {"pymupdf": [0, 1, 2]}` would be interpolated straight into a
        # string literal and abort the compile with "expected comma".
        value = value.replace('"', "'").replace("\\", "/")
        # Collapse the punctuation left behind by the strips above.
        value = re.sub(r"[（(]\s*[）)]", "", value)
        value = re.sub(r"[\s，,、]+", " ", value).strip(" \u3002\uff0c,\u3001")
        if len(value) > 36:
            value = value[:36].rstrip(" \u3002\uff0c,\u3001") + "\u2026"
        if value and re.search(r"[^\W\d_]", value):
            chips[label] = value
        if len(chips) >= limit:
            break
    return chips


def _strip_h1(markdown: str) -> str:
    """The cover already carries the H1; drop it so it is not rendered twice."""
    return _TITLE_LINE_RE.sub("", markdown, count=1).lstrip("\n")


def _compiled_pages(pdf_path: Path) -> int | None:
    if not shutil.which("pdfinfo"):
        return None
    completed = subprocess.run(
        ["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=False
    )
    match = re.search(r"^Pages:\s+(\d+)", completed.stdout or "", re.MULTILINE)
    return int(match.group(1)) if match else None


def build_typst_source(
    guide_path: Path,
    *,
    title: str | None = None,
    pandoc_command: str,
    preserve_citations: bool = False,
) -> tuple[str, list[str]]:
    """Assemble the full Typst document for one markdown file.

    ``preserve_citations`` keeps inline ``[页码：N]`` markers. In a Reading
    Guide they are redundant per-block section labels and are stripped; in an
    LLM causal-deconstruction summary they are the required evidence
    citations, so stripping them would silently delete every provenance
    anchor the user asked for.
    """
    markdown = guide_path.read_text(encoding="utf-8")
    fallback_title = guide_path.name[: -len(GUIDE_SUFFIX)] if guide_path.name.endswith(GUIDE_SUFFIX) else guide_path.stem
    derived_title, source_label = derive_title(markdown, fallback_title)
    header_title = (title or derived_title or fallback_title).strip()
    meta = extract_meta(markdown)
    body_md = _strip_h1(markdown)
    if not preserve_citations:
        body_md = _strip_page_annotations(body_md)
    body_typ, warnings = markdown_to_typst(body_md, pandoc_command)
    document = "\n\n".join(
        # Header left = provenance slug, right = the paper title. Passing the
        # slug to both slots printed the arXiv id twice on every page and a
        # third time on the cover; the right slot carries the real title.
        part
        for part in (
            preamble(header_title, header_title, source_label).strip(),
            _cover(header_title, source_label, source_label, meta).strip(),
            body_typ.strip(),
        )
        if part
    )
    return document + "\n", warnings


def compile_pdf(
    guide_path: Path,
    out_pdf: Path,
    *,
    title: str | None = None,
    keep_typ: bool = False,
    pandoc_command: str | None = None,
    typst_command: str | None = None,
    timeout_s: float = 300.0,
    llm_summary: bool = False,
    llm_model: str | None = None,
    config_path: Path | None = None,
) -> CompileStats:
    """Render ``guide_path`` into ``out_pdf`` and return compile statistics.

    With ``llm_summary`` the guide is first rewritten by the LLM into an
    8-section causal deconstruction, cached as ``<slug>_AI_Summary.md`` beside
    the guide, and *that* markdown is what gets rendered.
    """
    pandoc = pandoc_command or _which("pandoc")
    typst = typst_command or _which("typst")
    if not pandoc:
        raise SummaryPdfError(
            "pandoc not found. Install it in user space (e.g. "
            "~/.local/opt/pandoc-3.1.3/bin/pandoc + ~/.local/bin symlink) or pass --pandoc."
        )
    if not typst:
        raise SummaryPdfError("typst not found (expected ~/.local/bin/typst, Typst 0.15.x).")

    t0 = time.time()
    render_source = guide_path
    ai_summary_path: Path | None = None
    if llm_summary:
        base = guide_path.name[: -len(GUIDE_SUFFIX)] if guide_path.name.endswith(GUIDE_SUFFIX) else guide_path.stem
        ai_summary_path = guide_path.parent / f"{base}{AI_SUMMARY_SUFFIX}"
        if ai_summary_path.is_file() and ai_summary_path.stat().st_size > 0:
            print(f"[miniretain-summary-pdf] reusing {ai_summary_path.name}", file=sys.stderr)
        else:
            print(f"[miniretain-summary-pdf] LLM summary: {guide_path.name}", file=sys.stderr)
            summary_md = generate_llm_summary(
                guide_path, config_path=config_path, model=llm_model
            )
            ai_summary_path.write_text(summary_md + "\n", encoding="utf-8")
        render_source = ai_summary_path

    typst_source, warnings = build_typst_source(
        render_source,
        title=title,
        pandoc_command=pandoc,
        preserve_citations=llm_summary,
    )
    out_pdf = out_pdf.expanduser().resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    # Typst refuses to read any input outside --root, so the root has to cover
    # both the guide directory (where relative image paths resolve) and the
    # output directory, which is often an unrelated /tmp scratch dir. Use the
    # common ancestor of both, never a single one of them.
    guide_dir = render_source.expanduser().resolve().parent
    root = Path(os.path.commonpath([str(guide_dir), str(out_pdf.parent)]))
    while not guide_dir.is_relative_to(root):  # pragma: no cover - defensive
        root = root.parent

    # Keep the generated .typ inside the root as well.
    typ_path = out_pdf.with_suffix(".typ") if out_pdf.with_suffix(".typ").is_relative_to(root) else root / f".miniretain-{out_pdf.stem}.typ"
    typ_path.write_text(typst_source, encoding="utf-8")
    try:
        completed = subprocess.run(
            [typst, "compile", "--root", str(root), str(typ_path), str(out_pdf)],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise SummaryPdfError(f"typst compile timed out after {timeout_s:.0f}s") from exc

    if completed.returncode != 0 or not out_pdf.exists():
        detail = (completed.stderr or completed.stdout or "").strip()
        diagnostic = typ_path.with_suffix(".typst-log")
        diagnostic.write_text(detail, encoding="utf-8")
        if not keep_typ:
            typ_path.unlink(missing_ok=True)
        raise SummaryPdfError(
            f"typst compile failed (rc={completed.returncode}); log: {diagnostic}\n{detail[:2000]}"
        )
    for line in (completed.stderr or "").splitlines():
        if line.strip():
            warnings.append(line.strip())

    if not keep_typ and typ_path.name.startswith(".miniretain-"):
        typ_path.unlink(missing_ok=True)
    elif not keep_typ:
        typ_path.unlink(missing_ok=True)

    stats = CompileStats(
        pages=_compiled_pages(out_pdf),
        size_bytes=out_pdf.stat().st_size,
        elapsed_s=time.time() - t0,
        warnings=warnings,
        ai_summary=str(ai_summary_path) if ai_summary_path else None,
    )
    return stats


# ---------------------------------------------------------------------------
# Batch driver
# ---------------------------------------------------------------------------


def _slug_of(guide_path: Path) -> str:
    name = guide_path.name
    return name[: -len(GUIDE_SUFFIX)] if name.endswith(GUIDE_SUFFIX) else guide_path.stem


def _find_guides(batch_dir: Path, recursive: bool) -> list[Path]:
    iterator = batch_dir.rglob("*") if recursive else batch_dir.iterdir()
    return sorted(
        p for p in iterator if p.is_file() and p.name.endswith(GUIDE_SUFFIX)
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="miniretain-summary-pdf",
        description=(
            "Render Miniretain *_Reading_Guide.md into a compact A4 精读总结卡 PDF "
            "(LaTeX -> pandoc typst -> typst compile). Offline: no OCR/LLM calls."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  miniretain-summary-pdf "paper_Reading_Guide.md"
  miniretain-summary-pdf guide.md -o /tmp/out.pdf --title "SpaceMoE" --keep-typ
  miniretain-summary-pdf --batch-dir ~/retainpdf-translated --skip-existing --workers 4
""",
    )
    parser.add_argument("guide", nargs="?", help="Path to a single *_Reading_Guide.md")
    parser.add_argument("-o", "--output", default=None, help="Output PDF path (single-file mode)")
    parser.add_argument("--title", default=None, help="Override the cover title")
    parser.add_argument("--keep-typ", action="store_true", help="Keep the intermediate .typ file")
    parser.add_argument("--batch-dir", default=None, help="Directory of *_Reading_Guide.md files")
    parser.add_argument("--recursive", action="store_true", help="Recurse into subdirectories in batch mode")
    parser.add_argument("--skip-existing", action="store_true", help="Skip guides whose <slug>_Summary.pdf already exists")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent typst compiles in batch mode (default: 2)")
    parser.add_argument("--out-dir", default=None, help="Batch output directory (default: alongside each guide)")
    parser.add_argument("--pandoc", default=None, help="Explicit pandoc executable path")
    parser.add_argument("--typst", default=None, help="Explicit typst executable path")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-document compile timeout in seconds (default: 300)")
    parser.add_argument(
        "--llm-summary",
        action="store_true",
        help=(
            "Rewrite the guide into an 8-section causal deconstruction with the local "
            "LLM gateway first (<slug>_AI_Summary.md, reused when present), then render "
            "that. Requires miniretain.yaml llm.base_url + api_key_file."
        ),
    )
    parser.add_argument("--llm-model", default=None, help="Override the LLM model (default: llm.model from config)")
    parser.add_argument("--config", default=None, help="Path to miniretain.yaml (default: auto-discover)")
    parser.add_argument("--json", action="store_true", help="Emit the structured summary as JSON only")
    return parser.parse_args(argv)


def _emit(summary: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    print(
        f"[miniretain-summary-pdf] mode={summary['mode']} "
        f"ok={summary['succeeded']} skipped={summary['skipped']} failed={summary['failed']} "
        f"wall={summary['wall_time_s']}s",
        file=sys.stderr,
    )
    for entry in summary["results"]:
        state = entry.get("status")
        if state == "succeeded":
            print(
                f"  ✔ {Path(entry['guide']).name} -> {entry['output']} "
                f"({entry['pages']}p, {entry['size_mb']} MB, {entry['elapsed_s']}s)",
                file=sys.stderr,
            )
        elif state == "skipped":
            print(f"  … {Path(entry['guide']).name} (existing {entry['output']})", file=sys.stderr)
        else:
            print(f"  ✘ {Path(entry['guide']).name}: {entry.get('error')}", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    t0 = time.time()

    if args.batch_dir:
        batch_dir = Path(args.batch_dir).expanduser().resolve()
        if not batch_dir.is_dir():
            print(f"[miniretain-summary-pdf] not a directory: {batch_dir}", file=sys.stderr)
            return 2
        guides = _find_guides(batch_dir, args.recursive)
        if not guides:
            print(f"[miniretain-summary-pdf] no *{GUIDE_SUFFIX} under {batch_dir}", file=sys.stderr)
            return 2
        out_root = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
        if out_root:
            out_root.mkdir(parents=True, exist_ok=True)

        def _work(guide: Path) -> dict[str, Any]:
            slug = _slug_of(guide)
            target_dir = out_root if out_root else guide.parent
            out_pdf = target_dir / f"{slug}{SUMMARY_SUFFIX}"
            if args.skip_existing and out_pdf.exists():
                return {
                    "guide": str(guide),
                    "output": str(out_pdf),
                    "status": "skipped",
                    "pages": _compiled_pages(out_pdf),
                    "size_bytes": out_pdf.stat().st_size,
                    "size_mb": round(out_pdf.stat().st_size / (1024 * 1024), 3),
                    "elapsed_s": 0.0,
                }
            try:
                stats = compile_pdf(
                    guide,
                    out_pdf,
                    title=args.title,
                    keep_typ=args.keep_typ,
                    pandoc_command=args.pandoc,
                    typst_command=args.typst,
                    timeout_s=args.timeout,
                    llm_summary=args.llm_summary,
                    llm_model=args.llm_model,
                    config_path=Path(args.config).expanduser() if args.config else None,
                )
            except SummaryPdfError as exc:
                return {"guide": str(guide), "output": str(out_pdf), "status": "failed", "error": str(exc)}
            return {"guide": str(guide), "output": str(out_pdf), "status": "succeeded", **stats.as_dict()}

        workers = max(1, min(args.workers, len(guides)))
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_work, guide): guide for guide in guides}
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as exc:  # noqa: BLE001 - one bad guide must not kill the batch
                    results.append(
                        {"guide": str(futures[future]), "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                    )
        results.sort(key=lambda item: item["guide"])
        summary = {
            "mode": "batch",
            "batch_dir": str(batch_dir),
            "total": len(guides),
            "succeeded": sum(1 for r in results if r["status"] == "succeeded"),
            "skipped": sum(1 for r in results if r["status"] == "skipped"),
            "failed": sum(1 for r in results if r["status"] == "failed"),
            "wall_time_s": round(time.time() - t0, 3),
            "results": results,
        }
        _emit(summary, args.json)
        return 0 if summary["failed"] == 0 else 3

    if not args.guide:
        print(
            "[miniretain-summary-pdf] provide a guide path or --batch-dir (see --help)",
            file=sys.stderr,
        )
        return 2
    guide = Path(args.guide).expanduser().resolve()
    if not guide.is_file():
        print(f"[miniretain-summary-pdf] no such guide: {guide}", file=sys.stderr)
        return 2
    out_pdf = (
        Path(args.output).expanduser().resolve()
        if args.output
        else guide.parent / f"{_slug_of(guide)}{SUMMARY_SUFFIX}"
    )
    try:
        stats = compile_pdf(
            guide,
            out_pdf,
            title=args.title,
            keep_typ=args.keep_typ,
            pandoc_command=args.pandoc,
            typst_command=args.typst,
            timeout_s=args.timeout,
            llm_summary=args.llm_summary,
            llm_model=args.llm_model,
            config_path=Path(args.config).expanduser() if args.config else None,
        )
    except SummaryPdfError as exc:
        summary = {
            "mode": "single",
            "total": 1,
            "succeeded": 0,
            "skipped": 0,
            "failed": 1,
            "wall_time_s": round(time.time() - t0, 3),
            "results": [{"guide": str(guide), "output": str(out_pdf), "status": "failed", "error": str(exc)}],
        }
        _emit(summary, args.json)
        return 3
    summary = {
        "mode": "single",
        "total": 1,
        "succeeded": 1,
        "skipped": 0,
        "failed": 0,
        "wall_time_s": round(time.time() - t0, 3),
        "results": [{"guide": str(guide), "output": str(out_pdf), "status": "succeeded", **stats.as_dict()}],
    }
    if not args.json:
        for warning in summary["results"][0]["warnings"][:5]:
            print(f"[miniretain-summary-pdf] pandoc/typst: {warning}", file=sys.stderr)
    _emit(summary, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
