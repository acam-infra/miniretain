#!/usr/bin/env python3
"""miniretain-audit: Batch job diagnostics and quality audit for acam-infra/miniretain."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_JOBS_DIR = Path("/home/ccds/miniretain/data/jobs")
DEFAULT_API_BASE = "http://127.0.0.1:18082"
DEFAULT_SCHEMA = "/home/ccds/miniretain/contracts/task.spec.schema.json"
DEFAULT_PYTHON = "/home/ccds/miniretain-venv/bin/python"
DEFAULT_WORKER = "/home/ccds/miniretain/python/worker.py"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _fmt_mtime(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return "-"


def audit_job_dir(
    job_dir: Path,
    *,
    skip_ratio_warn: float = 0.40,
    min_pt_warn: float = 5.5,
    cov_warn: float = 0.98,
) -> dict[str, Any]:
    job_id = job_dir.name
    ocr_spec = _read_json(job_dir / "ocr.spec.json") or {}
    ocr_res = _read_json(job_dir / "ocr.result.json") or {}
    doc_v1 = _read_json(job_dir / "document.v1.json") or {}
    llm_res = _read_json(job_dir / "llm.result.json") or {}
    manifest = _read_json(job_dir / "translation-manifest.json") or {}
    ren_res = _read_json(job_dir / "render.result.json") or {}

    source_path = (
        ocr_spec.get("source_path")
        or ocr_spec.get("input", {}).get("source_path")
        or ocr_res.get("source_path")
        or ""
    )
    slug = Path(source_path).stem if source_path else ""
    if not slug:
        for p in sorted(job_dir.glob("*_CN.pdf")):
            slug = p.name[: -len("_CN.pdf")]
            break
    if not slug:
        slug = job_id

    # --- OCR metrics ---
    ocr_provider = (
        ocr_res.get("provider")
        or ocr_res.get("effective_provider")
        or ocr_spec.get("ocr", {}).get("provider")
        or "?"
    )
    pages = doc_v1.get("pages") if isinstance(doc_v1.get("pages"), list) else []
    page_count = len(pages)
    total_blocks = 0
    translatable_blocks = 0
    unreliable_pages = 0
    skipped_roles: Counter[str] = Counter()
    for pg in pages:
        if not isinstance(pg, dict):
            continue
        if pg.get("ocr_reliable") is False:
            unreliable_pages += 1
        blocks = pg.get("blocks") if isinstance(pg.get("blocks"), list) else []
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            total_blocks += 1
            pol = blk.get("policy") if isinstance(blk.get("policy"), dict) else {}
            if pol.get("translate") is True:
                translatable_blocks += 1
            else:
                role = str(blk.get("layout_role") or "unknown")
                skipped_roles[role] += 1

    skip_ratio = (1.0 - translatable_blocks / total_blocks) if total_blocks > 0 else 0.0
    top_skipped = ", ".join(f"{r}:{c}" for r, c in skipped_roles.most_common(3))

    # --- LLM metrics ---
    cov = manifest.get("coverage_ratio")
    if cov is None:
        cov = llm_res.get("coverage_ratio")
    crit_fails = manifest.get("critical_failures") or llm_res.get("critical_failures") or []
    crit_fail_cnt = len(crit_fails) if isinstance(crit_fails, list) else int(crit_fails or 0)
    non_crit = manifest.get("non_critical_fallback_items") or manifest.get("non_critical_fallbacks") or 0
    non_crit_cnt = len(non_crit) if isinstance(non_crit, list) else int(non_crit or 0)
    formula_warns = manifest.get("formula_warnings") or llm_res.get("formula_warnings") or []
    formula_warn_cnt = len(formula_warns) if isinstance(formula_warns, list) else int(formula_warns or 0)

    sched = llm_res.get("scheduler") if isinstance(llm_res.get("scheduler"), dict) else {}
    rl_429 = int(sched.get("rate_limit_429") or llm_res.get("rate_limit_429") or 0)
    timeouts = int(sched.get("timeouts") or llm_res.get("timeouts") or 0)
    failed_batches = int(sched.get("failed_batches") or llm_res.get("failed_batches") or 0)

    # --- Render metrics ---
    unplaced = ren_res.get("unplaced")
    if unplaced is None:
        ub = ren_res.get("unplaced_block_ids") or []
        unplaced = len(ub) if isinstance(ub, list) else 0
    ren_failed = ren_res.get("failed_block_ids") or []
    ren_failed_cnt = len(ren_failed) if isinstance(ren_failed, list) else int(ren_failed or 0)
    font_stats = ren_res.get("font_size_stats") if isinstance(ren_res.get("font_size_stats"), dict) else {}
    min_pt = font_stats.get("min_pt")
    shrunk_blocks = int(font_stats.get("shrunk_blocks") or 0)
    ren_total_s = (ren_res.get("timings_s") or {}).get("total_s") if isinstance(ren_res.get("timings_s"), dict) else None

    # --- Stage status & issue classification ---
    issues: list[str] = []
    severity = "OK"
    failed_stage: str | None = None

    def add_issue(sev: str, msg: str, stage: str | None = None) -> None:
        nonlocal severity, failed_stage
        issues.append(msg)
        if sev == "ERR":
            severity = "ERR"
            if stage and not failed_stage:
                failed_stage = stage
        elif sev == "WARN" and severity == "OK":
            severity = "WARN"

    if not ocr_res:
        add_issue("ERR", "ocr: missing ocr.result.json", "ocr")
    elif ocr_res.get("ok") is False or ocr_res.get("error"):
        add_issue("ERR", f"ocr: {ocr_res.get('error', 'failed')}", "ocr")
    if unreliable_pages > 0:
        add_issue("WARN", f"ocr: {unreliable_pages}/{page_count} unreliable pages")
    if total_blocks >= 10 and skip_ratio >= skip_ratio_warn:
        add_issue("WARN", f"ocr: high skip_ratio={skip_ratio:.0%} ({top_skipped})")
    if page_count >= 2 and total_blocks > 0 and (total_blocks / page_count) < 3.0:
        add_issue("WARN", f"ocr: sparse extraction ({total_blocks} blocks / {page_count} pages)")

    if not llm_res and not manifest:
        add_issue("ERR", "llm: missing llm.result.json", "llm")
    elif llm_res.get("ok") is False or llm_res.get("error"):
        add_issue("ERR", f"llm: {llm_res.get('error', 'failed')}", "llm")
    if crit_fail_cnt > 0:
        add_issue("ERR", f"llm: critical_failures={crit_fail_cnt}", "llm")
    if isinstance(cov, (int, float)) and cov < cov_warn:
        add_issue("WARN", f"llm: low coverage={cov:.1%}")
    if formula_warn_cnt > 0:
        add_issue("WARN", f"llm: formula_warnings={formula_warn_cnt}")
    if rl_429 > 0 or timeouts > 0 or failed_batches > 0:
        add_issue("WARN", f"llm: 429={rl_429} timeout={timeouts} fail_batch={failed_batches}")

    if not ren_res:
        add_issue("ERR", "render: missing render.result.json", "render")
    elif ren_res.get("ok") is False or ren_res.get("error"):
        add_issue("ERR", f"render: {ren_res.get('error', 'failed')}", "render")
    if unplaced and int(unplaced) > 0:
        add_issue("ERR", f"render: unplaced={unplaced}", "render")
    if ren_failed_cnt > 0:
        add_issue("ERR", f"render: failed_blocks={ren_failed_cnt}", "render")
    if isinstance(min_pt, (int, float)) and min_pt <= min_pt_warn:
        add_issue("WARN", f"render: tight font min_pt={min_pt:.1f}pt (shrunk={shrunk_blocks})")

    # Repro stage priority: an OCR-stage failure/warning always wins (ocr -> render -> llm),
    # because a bad OCR passthrough makes every downstream stage meaningless to re-run.
    has_ocr_issue = any(i.startswith("ocr:") for i in issues)
    if failed_stage == "ocr" or has_ocr_issue:
        repro_stage = "ocr"
    elif failed_stage:
        repro_stage = failed_stage
    else:
        repro_stage = "render" if (unplaced or ren_failed_cnt) else "llm"

    # Fall back to a stage whose spec actually exists, keeping the ocr -> render -> llm order so
    # the printed command is always runnable instead of pointing at a missing spec file.
    stage_order = [repro_stage] + [s for s in ("ocr", "render", "llm") if s != repro_stage]
    spec_file = next((job_dir / f"{s}.spec.json" for s in stage_order if (job_dir / f"{s}.spec.json").is_file()), None)
    repro_worker = (
        f"{DEFAULT_PYTHON} {DEFAULT_WORKER} --spec {spec_file} --schema {DEFAULT_SCHEMA}"
        if spec_file is not None
        else None
    )
    repro_retry = f"curl --noproxy '*' -sS -X POST {DEFAULT_API_BASE}/v1/jobs/{job_id}/retry"

    return {
        "job_id": job_id,
        "slug": slug,
        "mtime_utc": _fmt_mtime(job_dir),
        "severity": severity,
        "ocr_provider": ocr_provider,
        "pages": page_count,
        "blocks": total_blocks,
        "translatable": translatable_blocks,
        "skip_ratio": round(skip_ratio, 4),
        "top_skipped_roles": top_skipped,
        "coverage_ratio": round(float(cov), 4) if isinstance(cov, (int, float)) else None,
        "critical_failures": crit_fail_cnt,
        "non_critical_fallbacks": non_crit_cnt,
        "formula_warnings": formula_warn_cnt,
        "rate_limit_429": rl_429,
        "timeouts": timeouts,
        "unplaced": int(unplaced or 0),
        "render_failed_blocks": ren_failed_cnt,
        "min_pt": round(float(min_pt), 2) if isinstance(min_pt, (int, float)) else None,
        "shrunk_blocks": shrunk_blocks,
        "render_total_s": round(float(ren_total_s), 2) if isinstance(ren_total_s, (int, float)) else None,
        "issues": issues,
        "repro_worker": repro_worker,
        "repro_retry": repro_retry,
    }


def _collect_job_dirs(args: argparse.Namespace) -> list[Path]:
    jobs_dir = Path(args.jobs_dir).expanduser()
    if args.job:
        out = []
        for jid in args.job:
            p = Path(jid)
            if p.is_dir():
                out.append(p)
            else:
                cand = jobs_dir / jid
                if cand.is_dir():
                    out.append(cand)
        return out

    if args.summary:
        sdata = _read_json(Path(args.summary).expanduser()) or {}
        out = []
        for item in sdata.get("results", []):
            if not isinstance(item, dict):
                continue
            jid = item.get("job_id")
            if jid and (jobs_dir / jid).is_dir():
                out.append(jobs_dir / jid)
        return out

    if not jobs_dir.is_dir():
        return []
    dirs = [p for p in jobs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if args.latest and args.latest > 0:
        dirs = dirs[: args.latest]
    return dirs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch diagnostic & quality auditor for miniretain jobs (OCR/LLM/Render)."
    )
    parser.add_argument("--jobs-dir", default=str(DEFAULT_JOBS_DIR), help=f"Path to data/jobs directory (default: {DEFAULT_JOBS_DIR})")
    parser.add_argument("--job", action="append", help="Specific job_id or job directory path (repeatable)")
    parser.add_argument("--summary", default=None, help="Audit jobs referenced in a batch_summary.json file")
    parser.add_argument("--latest", type=int, default=20, help="Inspect latest N jobs when scanning --jobs-dir (0 = all, default: 20)")
    parser.add_argument("--only-issues", action="store_true", help="Show only WARN/ERR jobs")
    parser.add_argument("--skip-ratio-warn", type=float, default=0.40, help="OCR non-translatable block ratio warning threshold (default: 0.40)")
    parser.add_argument("--min-pt-warn", type=float, default=5.5, help="Render min font size warning threshold in pt (default: 5.5)")
    parser.add_argument("--cov-warn", type=float, default=0.98, help="LLM coverage ratio warning threshold (default: 0.98)")
    parser.add_argument("--show-repro", action="store_true", help="Print copy-pasteable worker/retry repro commands for WARN/ERR jobs")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON report")
    args = parser.parse_args()

    dirs = _collect_job_dirs(args)
    if not dirs:
        print(f"[miniretain-audit] No job directories found under {args.jobs_dir}", file=sys.stderr)
        return 1

    records = [
        audit_job_dir(
            d,
            skip_ratio_warn=args.skip_ratio_warn,
            min_pt_warn=args.min_pt_warn,
            cov_warn=args.cov_warn,
        )
        for d in dirs
    ]
    ok_cnt = sum(1 for r in records if r["severity"] == "OK")
    warn_cnt = sum(1 for r in records if r["severity"] == "WARN")
    err_cnt = sum(1 for r in records if r["severity"] == "ERR")

    shown = [r for r in records if r["severity"] != "OK"] if args.only_issues else records

    if args.as_json:
        print(
            json.dumps(
                {
                    "scanned": len(records),
                    "ok": ok_cnt,
                    "warn": warn_cnt,
                    "err": err_cnt,
                    "jobs": shown,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2 if err_cnt > 0 else 0

    print(f"Scanned {len(records)} jobs: OK={ok_cnt}, WARN={warn_cnt}, ERR={err_cnt}")
    header = f"{'SEV':4} {'JOB_ID':16} {'SLUG':22} {'OCR':8} {'PG':>2} {'TRANS/TOT':>9} {'SKIP%':>5} {'COV%':>6} {'UNP':>3} {'MINPT':>5}  ISSUES"
    print(header)
    print("-" * len(header))
    for r in shown:
        cov_s = f"{r['coverage_ratio']*100:5.1f}%" if r["coverage_ratio"] is not None else "    -"
        minpt_s = f"{r['min_pt']:5.1f}" if r["min_pt"] is not None else "    -"
        tr_tot = f"{r['translatable']}/{r['blocks']}"
        issue_s = "; ".join(r["issues"]) if r["issues"] else "-"
        print(
            f"{r['severity']:4} {r['job_id'][:16]:16} {r['slug'][:22]:22} {str(r['ocr_provider'])[:8]:8} "
            f"{r['pages']:>2} {tr_tot:>9} {r['skip_ratio']*100:4.0f}% {cov_s:>6} {r['unplaced']:>3} {minpt_s:>5}  {issue_s}"
        )

    if args.show_repro:
        bad = [r for r in shown if r["severity"] != "OK"]
        if bad:
            print("\nRepro commands:")
            for r in bad:
                print(f"# [{r['severity']}] {r['job_id']} ({r['slug']})")
                if r["repro_worker"]:
                    print(f"  {r['repro_worker']}")
                print(f"  {r['repro_retry']}")

    return 2 if err_cnt > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
