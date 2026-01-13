# filename: src/eval/exporter.py
import json
import csv
import sys
import platform
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional
from dataclasses import asdict, is_dataclass

from src.eval import plots


def _utc_stamp() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d_%H%M%S")


def _safe_json(obj: Any) -> Any:
    """
    JSON serializer that safely handles:
    - dataclasses
    - numpy scalars/arrays
    - sets
    - Path
    - datetime/date
    """
    # Dataclasses
    if is_dataclass(obj):
        return asdict(obj)

    # pathlib.Path
    if isinstance(obj, Path):
        return str(obj)

    # numpy
    try:
        import numpy as np  # optional dependency

        # numpy scalar (np.float32, np.int64, etc.)
        if isinstance(obj, np.generic):
            return obj.item()

        # numpy array
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass

    # sets
    if isinstance(obj, set):
        return list(obj)

    # datetime/date-like
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:
            pass

    # fallback
    return str(obj)


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_safe_json)
    tmp.replace(path)


def get_system_info() -> Dict[str, str]:
    """Collects environment details for reproducibility."""
    info: Dict[str, str] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": "unknown",
    }

    # Best-effort library versions
    try:
        import torch

        info["torch_version"] = torch.__version__
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
        except Exception:
            pass
        info["device"] = device
    except Exception:
        info["torch_version"] = "N/A"

    try:
        import transformers

        info["transformers_version"] = transformers.__version__
    except Exception:
        pass

    try:
        import sentence_transformers

        info["sentence_transformers_version"] = sentence_transformers.__version__
    except Exception:
        pass

    try:
        import faiss

        info["faiss_version"] = getattr(faiss, "__version__", "unknown")
    except Exception:
        pass

    return info


def create_run_folder(base_dir: str = "data/processed/runs") -> Path:
    """
    Creates a unique timestamped folder for the run results.
    If a folder already exists (rare, but possible in same-second runs),
    we append _01, _02, ...
    """
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)

    name = _utc_stamp()
    run_dir = base / name
    if not run_dir.exists():
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir

    # Collision handling (same-second)
    for i in range(1, 100):
        candidate = base / f"{name}_{i:02d}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate

    # Fallback (extremely unlikely)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def export_reports(
    run_dir: Path,
    eval_results: Dict[str, Any],
    per_query_rows: List[Dict[str, Any]],
) -> Dict[str, str]:
    """
    Exports:
    - eval_report.json (full bundle)
    - eval_report.csv  (flat metrics)
    Also updates LATEST.txt pointer.
    """
    paths: Dict[str, str] = {}

    # 1) Update LATEST pointer (best-effort)
    try:
        pointer = run_dir.parent / "LATEST.txt"
        _atomic_write_text(pointer, str(run_dir.absolute()))
    except Exception as e:
        print(f"Warning: could not update LATEST.txt: {e}")

    # 2) Save JSON report (atomic)
    json_path = run_dir / "eval_report.json"
    try:
        _atomic_write_json(json_path, eval_results)
        paths["json"] = str(json_path)
    except Exception as e:
        raise RuntimeError(f"Failed to write eval_report.json: {e}") from e

    # 3) Save CSV report
    csv_path = run_dir / "eval_report.csv"
    try:
        if per_query_rows:
            preferred_order = [
                "query_id",
                "query",
                "src",
                "ucr",
                "avg_confidence",
                "groundedness_ratio",
                "citation_precision",
                "citation_recall",
                "latency_total",
                "latency",
                "abstained",
                "num_claims",
                "num_supported",
                "num_partial",
                "num_unsupported",
                "n_citations",
                "n_gold_citations",
                "output_path_run_folder",
                "use_repair",
                "use_nli",
            ]

            all_keys = set().union(*(r.keys() for r in per_query_rows))
            header = [k for k in preferred_order if k in all_keys]
            for k in sorted(all_keys):
                if k not in header:
                    header.append(k)

            tmp = csv_path.with_suffix(".csv.tmp")
            with tmp.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writeheader()
                writer.writerows(per_query_rows)
            tmp.replace(csv_path)
        else:
            # Still create an empty file for consistency
            _atomic_write_text(csv_path, "")
        paths["csv"] = str(csv_path)
    except Exception as e:
        raise RuntimeError(f"Failed to write eval_report.csv: {e}") from e

    return paths


def _diagnose_failure(ex: Dict[str, Any]) -> str:
    """Auto-tags failures using lightweight heuristics."""
    m = ex.get("metrics", {}) or {}

    if m.get("abstained"):
        return "Abstained (Insufficient Evidence)"

    gold = ex.get("gold_citations", []) or []
    chunks = ex.get("retrieved_chunk_ids", []) or []
    if gold and not chunks:
        return "Retrieval Failure (No chunks found)"

    src = m.get("src")
    try:
        src_val = float(src) if src is not None else 0.0
    except Exception:
        src_val = 0.0

    if src_val == 0.0:
        return "Verification Failed (No supported claims)"

    ground = m.get("groundedness_ratio")
    if ground is not None:
        try:
            if float(ground) < 0.5:
                return "Poor Grounding (Few citations in output)"
        except Exception:
            pass

    rec = m.get("citation_recall")
    if rec is not None:
        try:
            if float(rec) < 0.3:
                return "Citation Mismatch (Missed gold citations)"
        except Exception:
            pass

    return "Partial Failure / Other"


def _claim_to_str(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return str(c.get("text") or c.get("claim") or c)
    return str(c)


def _label_to_icon(label: str) -> str:
    lu = (label or "").strip().upper()
    if lu == "SUPPORTED":
        return "✅"
    if lu == "PARTIAL":
        return "⚠️"
    if lu == "UNSUPPORTED":
        return "❌"
    return "❔"


def _format_md_example(ex: Dict[str, Any], is_failure_list: bool = False) -> str:
    md: List[str] = []
    eid = ex.get("id") or ex.get("query_id") or "Unknown"
    md.append(f"### Example {eid}")
    md.append(f"**Query**: {ex.get('query')}")

    if is_failure_list:
        md.append(f"**🔴 DIAGNOSIS**: `{_diagnose_failure(ex)}`")

    m = ex.get("metrics", {}) or {}
    src = m.get("src", ex.get("src"))
    lat = ex.get("latency") or ex.get("latency_total") or 0.0
    ground = m.get("groundedness_ratio")

    metrics_str = f"SRC: {src if src is not None else 'N/A'} | Latency: {float(lat):.2f}s"
    if ground is not None:
        try:
            metrics_str += f" | Groundedness: {float(ground):.0%}"
        except Exception:
            pass
    md.append(f"**Metrics**: `{metrics_str}`")

    ans = ex.get("repaired_answer") or ex.get("answer_text") or "(No output)"
    md.append(f"\n**Output**:\n> {ans.replace(chr(10), ' ')}")

    claims = ex.get("claims", []) or []
    verifs = ex.get("verifications", []) or []
    if claims:
        md.append(f"\n**Claims** ({len(claims)}):")
        for i, c in enumerate(claims):
            label = "?"
            if i < len(verifs):
                v = verifs[i]
                if isinstance(v, dict):
                    label = v.get("label", "?")
                else:
                    label = getattr(v, "label", "?")
            md.append(f"- {_label_to_icon(label)} [{(label or '?').upper()}] {_claim_to_str(c)}")

    md.append("\n---\n")
    return "\n".join(md)


def export_examples_md(run_dir: Path, examples_list: List[Dict[str, Any]], top_n: int = 5) -> Dict[str, str]:
    """Exports supported/failed examples to Markdown for qualitative analysis."""
    if not examples_list:
        return {}

    paths: Dict[str, str] = {}

    def get_m(ex: Dict[str, Any], key: str, default: Any = 0.0) -> Any:
        m = ex.get("metrics", {}) or {}
        if key in m and m[key] is not None:
            return m[key]
        if key in ex and ex[key] is not None:
            return ex[key]
        return default

    # Best: High SRC, High precision, Low latency
    sorted_best = sorted(
        examples_list,
        key=lambda x: (
            -float(get_m(x, "src", -1.0) or -1.0),
            -float(get_m(x, "citation_precision", -1.0) or -1.0),
            float(get_m(x, "latency", 999.0) or 999.0),
        ),
    )

    best_path = run_dir / "examples_supported.md"
    _atomic_write_text(
        best_path,
        "# Top Supported Examples\n\n" + "".join(_format_md_example(ex, is_failure_list=False) for ex in sorted_best[:top_n]),
    )
    paths["supported"] = str(best_path)

    # Worst: abstained first, then low SRC
    sorted_worst = sorted(
        examples_list,
        key=lambda x: (
            not bool(get_m(x, "abstained", False)),
            float(get_m(x, "src", 1.0) or 1.0),
        ),
    )

    failed_path = run_dir / "examples_failed.md"
    _atomic_write_text(
        failed_path,
        "# Needs Improvement Examples\n\nFailure Taxonomy Tags Included.\n\n"
        + "".join(_format_md_example(ex, is_failure_list=True) for ex in sorted_worst[:top_n]),
    )
    paths["failed"] = str(failed_path)

    return paths


def export_plots(run_dir: Path, per_query_rows: List[Dict[str, Any]]) -> Dict[str, str]:
    """Generates plots from the CSV data."""
    csv_path = run_dir / "eval_report.csv"
    figures_dir = run_dir / "figures" / "plots"
    if not csv_path.exists():
        return {}
    plots.create_plots(str(csv_path), str(figures_dir))
    return {"plots": str(figures_dir)}
