#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional


REQUIRED_ARTIFACTS = [
    "eval_report.json",
    "eval_report.csv",
    "examples_supported.md",
    "examples_failed.md",
]

REQUIRED_PLOTS = [
    "latency_distribution.png",
    "src_ucr_bar.png",
]

REQUIRED_TOPLEVEL_KEYS = [
    "timestamp_utc",
    "run_dir",
    "config",
    "system",
    "ablation",
    "aggregate_metrics",
    "examples",
]

REQUIRED_SYSTEM_KEYS = [
    "python_version",
    "torch_version",
    "git_commit",
]

REQUIRED_ABLATION_KEYS = ["use_repair", "use_nli"]

REQUIRED_AGG_KEYS = [
    "count_examples",
    "mean_src",
    "mean_ucr",
    "mean_avg_confidence",
    "mean_groundedness_ratio",
    "mean_citation_precision",
    "mean_citation_recall",
    "abstention_rate",
    "mean_latency",
]

REQUIRED_EXAMPLE_KEYS = [
    "id",
    "query",
    "answer_text",
    "repaired_answer",
    "claims",
    "verifications",
    "retrieved_chunk_ids",
    "citations",
    "gold_citations",
    "metrics",
    "latency",
    "error",
]

REQUIRED_METRICS_KEYS = [
    "src",
    "ucr",
    "avg_confidence",
    "citation_precision",
    "citation_recall",
    "abstained",
    "groundedness_ratio",
]


@dataclass
class Check:
    id: str
    ok: bool
    detail: str
    evidence: Optional[str] = None
    severity: str = "HIGH"  # HIGH/MED/LOW


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_json(path: Path) -> Any:
    return json.loads(_read_text(path))


def _csv_headers(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        return next(reader, [])


def _exists(path: Path) -> bool:
    return path.exists()


def _check_keyset(obj: Dict[str, Any], keys: List[str]) -> Tuple[bool, List[str]]:
    missing = [k for k in keys if k not in obj]
    return (len(missing) == 0), missing


def _has_failure_taxonomy(md_text: str) -> bool:
    # Your exporter prints "**🔴 DIAGNOSIS**:" lines for failures
    return ("DIAGNOSIS" in md_text) or ("🔴" in md_text)


def _has_citations_per_line(text: str) -> float:
    """
    Returns groundedness ratio (lines with [chunk:...] / non-empty lines).
    This is a *validator-side* recomputation.
    """
    if not text or not text.strip():
        return 0.0
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    cited = sum(1 for ln in lines if re.search(r"\[chunk:[^\]]+\]", ln))
    return cited / len(lines)


def validate(run_dir: Path, config_path: str, queries_path: str) -> Dict[str, Any]:
    checks: List[Check] = []
    run_dir = run_dir.resolve()

    # 0) Basic run dir
    checks.append(Check(
        id="run_dir_exists",
        ok=run_dir.exists() and run_dir.is_dir(),
        detail=f"Run directory exists: {run_dir}",
        evidence=str(run_dir),
        severity="HIGH"
    ))

    # 1) Artifacts exist
    for name in REQUIRED_ARTIFACTS:
        p = run_dir / name
        checks.append(Check(
            id=f"artifact_{name}",
            ok=_exists(p),
            detail=f"Required artifact present: {name}",
            evidence=str(p),
            severity="HIGH"
        ))

    # 2) Figures/plots exist (soft fail if absent; could be skipped in some setups)
    figures_dir = run_dir / "figures" / "plots"
    checks.append(Check(
        id="plots_dir_exists",
        ok=figures_dir.exists() and figures_dir.is_dir(),
        detail="figures/plots directory present",
        evidence=str(figures_dir),
        severity="MED"
    ))
    for plot in REQUIRED_PLOTS:
        p = figures_dir / plot
        checks.append(Check(
            id=f"plot_{plot}",
            ok=_exists(p),
            detail=f"Expected plot present: {plot}",
            evidence=str(p),
            severity="MED"
        ))

    # 3) LATEST pointer sanity (if present)
    latest_ptr = run_dir.parent / "LATEST.txt"
    if latest_ptr.exists():
        latest_path = _read_text(latest_ptr).strip()
        checks.append(Check(
            id="latest_ptr_points_to_run",
            ok=(Path(latest_path).resolve() == run_dir),
            detail="LATEST.txt points to this run_dir",
            evidence=f"LATEST={latest_path} | run_dir={run_dir}",
            severity="MED"
        ))
    else:
        checks.append(Check(
            id="latest_ptr_missing",
            ok=False,
            detail="LATEST.txt missing (expected at data/processed/runs/LATEST.txt)",
            evidence=str(latest_ptr),
            severity="LOW"
        ))

    # 4) JSON schema checks
    report_path = run_dir / "eval_report.json"
    if report_path.exists():
        try:
            report = _load_json(report_path)
            ok, missing = _check_keyset(report, REQUIRED_TOPLEVEL_KEYS)
            checks.append(Check(
                id="json_top_level_keys",
                ok=ok,
                detail=f"eval_report.json has required top-level keys (missing={missing})",
                evidence=str(report_path),
                severity="HIGH"
            ))

            system = report.get("system", {})
            ok_s, missing_s = _check_keyset(system, REQUIRED_SYSTEM_KEYS)
            checks.append(Check(
                id="json_system_keys",
                ok=ok_s,
                detail=f"system has required keys (missing={missing_s})",
                evidence=json.dumps(system, indent=2)[:600],
                severity="MED"
            ))

            ablation = report.get("ablation", {})
            ok_a, missing_a = _check_keyset(ablation, REQUIRED_ABLATION_KEYS)
            checks.append(Check(
                id="json_ablation_keys",
                ok=ok_a,
                detail=f"ablation has required keys (missing={missing_a})",
                evidence=json.dumps(ablation, indent=2)[:600],
                severity="MED"
            ))

            agg = report.get("aggregate_metrics", {})
            ok_g, missing_g = _check_keyset(agg, REQUIRED_AGG_KEYS)
            checks.append(Check(
                id="json_aggregate_metrics_keys",
                ok=ok_g,
                detail=f"aggregate_metrics has required keys (missing={missing_g})",
                evidence=json.dumps(agg, indent=2)[:800],
                severity="HIGH"
            ))

            examples = report.get("examples", [])
            checks.append(Check(
                id="json_examples_nonempty",
                ok=isinstance(examples, list) and len(examples) > 0,
                detail=f"examples is a non-empty list (n={len(examples) if isinstance(examples,list) else 'NA'})",
                evidence=f"type={type(examples)}",
                severity="HIGH"
            ))

            if isinstance(examples, list) and examples:
                ex0 = examples[0]
                ok_e, missing_e = _check_keyset(ex0, REQUIRED_EXAMPLE_KEYS)
                checks.append(Check(
                    id="json_example_keys",
                    ok=ok_e,
                    detail=f"example[0] has required keys (missing={missing_e})",
                    evidence=json.dumps({k: ex0.get(k) for k in list(ex0.keys())[:30]}, indent=2)[:800],
                    severity="HIGH"
                ))

                m = ex0.get("metrics", {})
                ok_m, missing_m = _check_keyset(m, REQUIRED_METRICS_KEYS)
                checks.append(Check(
                    id="json_example_metrics_keys",
                    ok=ok_m,
                    detail=f"example[0].metrics has required keys (missing={missing_m})",
                    evidence=json.dumps(m, indent=2)[:800],
                    severity="HIGH"
                ))

                # Recompute groundedness ratio from repaired_answer if exists else answer_text
                final_text = ex0.get("repaired_answer") or ex0.get("answer_text") or ""
                recomputed = _has_citations_per_line(final_text)
                reported = m.get("groundedness_ratio", None)
                # Allow small floating differences; also allow None if ablation/no-repair/no-nli
                ok_gr = (reported is None) or (abs(float(reported) - recomputed) < 1e-6)
                checks.append(Check(
                    id="groundedness_ratio_consistency",
                    ok=ok_gr,
                    detail=f"groundedness_ratio matches recomputed (reported={reported}, recomputed={recomputed:.6f})",
                    evidence="Uses citation regex [chunk:...] per non-empty line",
                    severity="MED"
                ))
        except Exception as e:
            checks.append(Check(
                id="json_parse_error",
                ok=False,
                detail=f"Failed to parse eval_report.json: {e}",
                evidence=str(report_path),
                severity="HIGH"
            ))
    else:
        checks.append(Check(
            id="json_missing",
            ok=False,
            detail="eval_report.json missing; cannot validate schema",
            evidence=str(report_path),
            severity="HIGH"
        ))

    # 5) CSV header checks
    csv_path = run_dir / "eval_report.csv"
    if csv_path.exists():
        try:
            headers = _csv_headers(csv_path)
            # Require latency_total (exporter) and latency (plots compatibility)
            need = ["latency_total", "latency", "src", "ucr", "groundedness_ratio", "citation_precision", "citation_recall", "abstained"]
            missing = [k for k in need if k not in headers]
            checks.append(Check(
                id="csv_required_headers",
                ok=len(missing) == 0,
                detail=f"CSV has required headers (missing={missing})",
                evidence=f"headers={headers[:50]}",
                severity="HIGH"
            ))
        except Exception as e:
            checks.append(Check(
                id="csv_parse_error",
                ok=False,
                detail=f"Failed to read eval_report.csv: {e}",
                evidence=str(csv_path),
                severity="HIGH"
            ))

    # 6) Markdown checks
    sup_md = run_dir / "examples_supported.md"
    fail_md = run_dir / "examples_failed.md"
    if sup_md.exists():
        text = _read_text(sup_md)
        checks.append(Check(
            id="md_supported_has_examples",
            ok=("### Example" in text) or ("# Top Supported Examples" in text),
            detail="examples_supported.md contains formatted examples",
            evidence=str(sup_md),
            severity="MED"
        ))
    if fail_md.exists():
        text = _read_text(fail_md)
        checks.append(Check(
            id="md_failed_has_taxonomy",
            ok=_has_failure_taxonomy(text),
            detail="examples_failed.md includes failure taxonomy (DIAGNOSIS tags)",
            evidence=str(fail_md),
            severity="MED"
        ))

    # 7) Overall verdict
    highs = [c for c in checks if c.severity == "HIGH"]
    highs_failed = [c for c in highs if not c.ok]
    overall = "PASS"
    if highs_failed:
        overall = "FAIL"
    else:
        # If only MED/LOW fails, call PARTIAL_PASS
        if any((not c.ok) for c in checks if c.severity in ("MED", "LOW")):
            overall = "PARTIAL_PASS"

    result = {
        "run_dir": str(run_dir),
        "config_path": config_path,
        "queries_path": queries_path,
        "overall_status": overall,
        "checks": [c.__dict__ for c in checks],
        "failed_high_severity": [c.__dict__ for c in highs_failed],
    }
    return result


def main():
    ap = argparse.ArgumentParser(description="Validate VeriRAG evaluation results pack + report schema")
    ap.add_argument("--run-dir", required=True, help="Path to a single run folder in data/processed/runs/<timestamp>/")
    ap.add_argument("--config", default="configs/default.yaml", help="Config path (informational)")
    ap.add_argument("--queries", default="data/eval/eval_set.jsonl", help="Queries path (informational)")
    ap.add_argument("--out", default="", help="Optional output JSON path")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    res = validate(run_dir, args.config, args.queries)

    print("\n" + "=" * 70)
    print("VERIRAG VALIDATION RESULT")
    print("=" * 70)
    print("Run dir:", res["run_dir"])
    print("Status:", res["overall_status"])
    print("-" * 70)

    for c in res["checks"]:
        icon = "✅" if c["ok"] else "❌"
        print(f"{icon} [{c['severity']}] {c['id']}: {c['detail']}")

    if res["failed_high_severity"]:
        print("\nHIGH-SEVERITY FAILURES:")
        for f in res["failed_high_severity"]:
            print(f"- {f['id']}: {f['detail']}")

    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("\nWrote validation JSON:", str(outp))

    # Exit code: FAIL -> 2, PARTIAL_PASS -> 1, PASS -> 0
    if res["overall_status"] == "FAIL":
        raise SystemExit(2)
    if res["overall_status"] == "PARTIAL_PASS":
        raise SystemExit(1)
    raise SystemExit(0)


if __name__ == "__main__":
    main()
