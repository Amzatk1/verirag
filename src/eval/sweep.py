# src/eval/sweep.py
from __future__ import annotations

import csv
import json
import os
import matplotlib.pyplot as plt
import pandas as pd

from dataclasses import asdict, is_dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

from src.utils.logging import get_logger
from src.eval.metrics import compute_src, compute_ucr, compute_avg_confidence # Using dictionary-safe names

from src.verify.nli_verifier import ClaimVerification

logger = get_logger(__name__)


def _utc_stamp() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d_%H%M%S")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_eval_set(path: str) -> List[Dict[str, Any]]:
    """
    Supports:
      - JSONL: each line is an object with at least {"query": "..."}
      - JSON: either list[object] or {"items":[...]}
    Optional fields per item:
      - gold_citations: ["chunk:doc_1", "chunk:doc_2"] or ["doc_1", "doc_2"]
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Eval set not found: {path}")

    if p.suffix.lower() in {".jsonl", ".jsonl.txt"}:
        items = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                items.append(json.loads(line))
        return items

    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and "items" in obj and isinstance(obj["items"], list):
            return obj["items"]
        raise ValueError("JSON eval set must be a list or {'items':[...]}")

    raise ValueError(f"Unsupported eval set format: {p.suffix}")


def _to_plain(obj: Any) -> Any:
    """Make dataclasses / custom objects JSON-serializable."""
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "__dict__"):
        # e.g., ClaimVerification dataclass-like objects
        try:
            return dict(obj.__dict__)
        except Exception:
            return str(obj)
    return obj


def parse_citations(text: str) -> List[str]:
    """
    Extracts chunk citations from the repaired answer.
    Accepts patterns like:
      [chunk:doc_1]
      [chunk:verirag_test_document_2]
    Returns unique citations in order seen.
    """
    if not text:
        return []
    out: List[str] = []
    i = 0
    while True:
        start = text.find("[chunk:", i)
        if start == -1:
            break
        end = text.find("]", start)
        if end == -1:
            break
        cit = text[start + 1 : end]  # "chunk:doc_1"
        if cit not in out:
            out.append(cit)
        i = end + 1
    return out


def _normalize_gold_citations(gold: Any) -> List[str]:
    if not gold:
        return []
    if isinstance(gold, str):
        gold = [gold]
    if not isinstance(gold, list):
        return []
    norm = []
    for g in gold:
        if not isinstance(g, str):
            continue
        g = g.strip()
        if not g:
            continue
        # allow either "doc_1" or "chunk:doc_1"
        if g.startswith("chunk:"):
            norm.append(g)
        else:
            norm.append(f"chunk:{g}")
    # unique preserving order
    out = []
    for x in norm:
        if x not in out:
            out.append(x)
    return out


def citation_precision_recall(pred: List[str], gold: List[str]) -> Tuple[float, float]:
    pred_set = set(pred)
    gold_set = set(gold)
    if not pred_set:
        precision = 0.0
    else:
        precision = len(pred_set & gold_set) / len(pred_set)

    if not gold_set:
        recall = 0.0
    else:
        recall = len(pred_set & gold_set) / len(gold_set)

    return precision, recall


def _abstained(repaired_answer: Optional[str]) -> bool:
    if not repaired_answer:
        return True
    t = repaired_answer.strip().lower()
    return (
        "insufficient evidence" in t
        or "no sufficient evidence" in t
        or "cannot answer" in t
    )


def _apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Overrides structure like:
      {"verification.entailment_threshold": 0.78, "retrieval.top_k": 5}
    """
    cfg = json.loads(json.dumps(config))  # deep copy
    for k, v in overrides.items():
        parts = k.split(".")
        cur = cfg
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = v
    return cfg


def create_sweep_plots(run_dir: Path, rows: List[Dict[str, Any]]) -> None:
    """
    Creates various plots to visualize sweep results:
      - SRC vs Entailment Threshold
      - Score vs Entailment Threshold
      - Precision/Recall curves
    """
    if not rows:
        return
    
    df = pd.DataFrame(rows)
    figures_dir = run_dir / "figures"
    _ensure_dir(figures_dir)

    # 1. SRC and Score vs Entailment Threshold (grouped by other params if needed)
    # For simplicity, we'll plot the mean across other parameters or just the best for each threshold
    if "verification.entailment_threshold" in df.columns:
        plt.figure(figsize=(10, 6))
        # Plot mean SRC vs threshold
        mean_metrics = df.groupby("verification.entailment_threshold")[["mean_src", "score"]].mean()
        plt.plot(mean_metrics.index, mean_metrics["mean_src"], label="Mean SRC", marker='o')
        plt.plot(mean_metrics.index, mean_metrics["score"], label="Overall Score", marker='s')
        plt.title("Metrics vs Entailment Threshold")
        plt.xlabel("Entailment Threshold")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True)
        plt.savefig(figures_dir / "threshold_calibration.png")
        plt.close()

    # 2. Precision/Recall Scatter
    plt.figure(figsize=(10, 6))
    plt.scatter(df["mean_citation_recall"], df["mean_citation_precision"], alpha=0.6)
    for i, row in df.iterrows():
        # Label points with a snippet of the config if desired
        pass
    plt.title("Citation Precision vs Recall")
    plt.xlabel("Mean Citation Recall")
    plt.ylabel("Mean Citation Precision")
    plt.grid(True)
    plt.savefig(figures_dir / "citation_pr_curve.png")
    plt.close()

    logger.info(f"Sweep plots saved to {figures_dir}")


def run_sweep(

    base_config: Dict[str, Any],
    pipeline,  # VeriRAGPipeline
    eval_path: str,
    out_root: str = "data/processed/runs",
    grid: Optional[Dict[str, List[Any]]] = None,
) -> Dict[str, Any]:
    """
    Sweeps thresholds and outputs:
      - sweep_results.csv
      - sweep_results.json
      - best_overrides.json
    Returns the final JSON report dict.
    """
    items = load_eval_set(eval_path)

    # Default grid (safe + small)
    if grid is None:
        grid = {
            "verification.entailment_threshold": [0.70, 0.75, 0.80],
            "verification.partial_threshold": [0.55, 0.60, 0.65],
            "retrieval.top_k": [3, 5],
            "verification.alignment_top_k": [2, 3],
        }

    # output folder
    run_dir = Path(out_root) / _utc_stamp() / "sweep"
    _ensure_dir(run_dir)

    keys = list(grid.keys())
    combos = list(product(*[grid[k] for k in keys]))
    logger.info(f"Sweep combos: {len(combos)}")

    rows: List[Dict[str, Any]] = []
    best = {"score": -1e9, "row": None}

    for values in combos:
        overrides = dict(zip(keys, values))
        cfg = _apply_overrides(base_config, overrides)

        # Update pipeline config in-place (answer_query reads self.config)
        pipeline.config = cfg

        per_query = []
        precisions = []
        recalls = []
        latencies = []
        abstentions = 0

        for ex in items:
            query = ex.get("query") or ex.get("question")
            if not query:
                continue

            # Run pipeline
            result = pipeline.answer_query(query)

            verifications: List[ClaimVerification] = result.get("verifications", []) or []
            repaired = result.get("repaired_answer")

            # claim metrics
            src = compute_src(verifications)

            ucr = compute_ucr(verifications)
            avg_conf = compute_avg_confidence(verifications)

            latency = float(result.get("total_latency", 0.0) or 0.0)

            # citation metrics (if gold exists)
            pred_cits = parse_citations(repaired or "")
            gold_cits = _normalize_gold_citations(ex.get("gold_citations") or ex.get("citations"))
            p, r = citation_precision_recall(pred_cits, gold_cits)

            precisions.append(p)
            recalls.append(r)
            latencies.append(latency)
            abstentions += 1 if _abstained(repaired) else 0

            per_query.append(
                {
                    "query": query,
                    "src": src,
                    "ucr": ucr,
                    "avg_confidence": avg_conf,
                    "latency": latency,
                    "citation_precision": p,
                    "citation_recall": r,
                    "abstained": _abstained(repaired),
                }
            )

        if not per_query:
            continue

        mean_src = sum(x["src"] for x in per_query) / len(per_query)
        mean_ucr = sum(x["ucr"] for x in per_query) / len(per_query)
        mean_conf = sum(x["avg_confidence"] for x in per_query) / len(per_query)
        mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
        mean_prec = sum(precisions) / len(precisions) if precisions else 0.0
        mean_rec = sum(recalls) / len(recalls) if recalls else 0.0
        abst_rate = abstentions / len(per_query)

        # Simple weighted score (feel free to tune weights in dissertation)
        # Reward: faithfulness + citation quality; Penalize: abstention + latency.
        score = (
            0.45 * mean_src
            + 0.25 * mean_prec
            + 0.25 * mean_rec
            - 0.10 * abst_rate
        )

        row = {
            **overrides,
            "mean_src": round(mean_src, 4),
            "mean_ucr": round(mean_ucr, 4),
            "mean_avg_confidence": round(mean_conf, 6),
            "mean_citation_precision": round(mean_prec, 4),
            "mean_citation_recall": round(mean_rec, 4),
            "abstention_rate": round(abst_rate, 4),
            "mean_latency": round(mean_lat, 4),
            "score": round(score, 6),
        }
        rows.append(row)

        if score > best["score"]:
            best = {"score": score, "row": row}

        logger.info(f"Sweep {overrides} -> score={score:.4f}")

    # Save CSV
    csv_path = run_dir / "sweep_results.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Save JSON summary
    report = {
        "run_dir": str(run_dir),
        "eval_path": eval_path,
        "grid": grid,
        "num_combos": len(combos),
        "num_rows": len(rows),
        "best": best["row"],
        "rows": rows,
    }

    (run_dir / "sweep_results.json").write_text(
        json.dumps(report, indent=2, default=_to_plain), encoding="utf-8"
    )

    if best["row"]:
        best_overrides = {k: best["row"][k] for k in keys}
        (run_dir / "best_overrides.json").write_text(
            json.dumps(best_overrides, indent=2), encoding="utf-8"
        )

    if rows:
        create_sweep_plots(run_dir, rows)

    logger.info(f"Sweep finished. Outputs: {run_dir}")

    return report
