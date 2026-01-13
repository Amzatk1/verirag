import logging
import time
import json
import numpy as np
from typing import Dict, Any, List, Optional
from pathlib import Path

from src.pipeline.verirag_pipeline import VeriRAGPipeline
from src.eval import metrics, exporter

logger = logging.getLogger(__name__)

def _load_queries(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Queries file not found: {path}")
    
    items = []
    if p.suffix.lower() in [".jsonl", ".txt"]:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(json.loads(line))
    elif p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict) and "items" in data:
            items = data["items"]
        else:
            items = [data]
    else:
        raise ValueError(f"Unknown file format: {p.suffix}")
    return items

def _jsonable(x: Any) -> Any:
    """Helper to convert objects to JSON-serializable types."""
    if x is None:
        return None
    if isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    if hasattr(x, "__dict__"):
        return {k: _jsonable(v) for k, v in vars(x).items()}
    return str(x)

def run_evaluation(
    pipeline: VeriRAGPipeline,
    queries_path: str,
    output_dir: Optional[str] = None,
    use_repair: bool = True,
    use_nli: bool = True,
    max_examples: Optional[int] = None
) -> Dict[str, Any]:
    
    # 1. Create Run Directory
    run_dir = exporter.create_run_folder()
    logger.info(f"Starting evaluation. Run dir: {run_dir}")

    # 2. Configure Pipeline
    original_repair = pipeline.config["pipeline"].get("use_repair", True)
    pipeline.config["pipeline"]["use_repair"] = use_repair

    # 3. Load Data
    all_queries = _load_queries(queries_path)
    if max_examples:
        all_queries = all_queries[:max_examples]

    print(f"Running evaluation on {len(all_queries)} examples...")

    full_examples_list: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []
    
    # 4. Evaluation Loop
    for idx, item in enumerate(all_queries):
        eid = item.get("id", f"ex_{idx:03d}")
        query = item.get("query")
        gold_citations = item.get("gold_citations", [])
        
        if not query:
            continue
            
        t0 = time.time()
        error_msg = None
        
        try:
            res = pipeline.answer_query(query)
        except Exception as e:
            logger.error(f"Error on {eid}: {e}")
            error_msg = str(e)
            res = {}

        latency = time.time() - t0
        
        answer_text = res.get("answer_text", "")
        repaired_answer = res.get("repaired_answer")
        verifications = res.get("verifications", [])
        claims = res.get("claims", [])
        # Robust extraction for chunk IDs (handle multiple potential keys)
        chunk_ids = res.get("retrieved_chunk_ids") or res.get("retrieved_chunks") or []
        chunk_ids = list(chunk_ids)

        if not use_nli:
            verifications = []
            claims = []
        
        if not use_repair:
            repaired_answer = None

        final_text = repaired_answer if (use_repair and repaired_answer) else answer_text

        # Compute Metrics
        metrics_dict = {}
        if use_nli:
            metrics_dict["src"] = metrics.compute_src(verifications)
            metrics_dict["ucr"] = metrics.compute_ucr(verifications)
            metrics_dict["avg_confidence"] = metrics.compute_avg_confidence(verifications)
        else:
            metrics_dict["src"] = None
            metrics_dict["ucr"] = None
            metrics_dict["avg_confidence"] = 0.0

        found_citations = metrics.extract_citations(final_text)
        prec, rec = metrics.citation_precision_recall(found_citations, gold_citations)
        metrics_dict["citation_precision"] = prec
        metrics_dict["citation_recall"] = rec
        
        is_abs = metrics.is_abstained(final_text)
        metrics_dict["abstained"] = is_abs
        
        # New Metric: Groundedness Ratio
        metrics_dict["groundedness_ratio"] = metrics.compute_groundedness_ratio(final_text)

        counts = metrics.per_example_verification_counts(verifications)
        
        # Example Record
        example_record = {
            "id": eid,
            "query": query,
            "answer_text": answer_text,
            "repaired_answer": repaired_answer,
            "claims": _jsonable(claims),
            "verifications": _jsonable(verifications),
            "retrieved_chunk_ids": chunk_ids,
            "citations": found_citations,
            "gold_citations": gold_citations,
            "timings": res.get("timings", {}),
            "latency": latency,
            "metrics": metrics_dict,
            "error": error_msg
        }
        full_examples_list.append(example_record)
        
        # CSV Row (Flat)
        # Fix: 'latency_total' for exporter, but 'latency' for plots compatibility
        csv_row = {
            "query_id": eid,
            "query": query,
            "src": metrics_dict["src"],
            "ucr": metrics_dict["ucr"],
            "avg_confidence": metrics_dict["avg_confidence"],
            "groundedness_ratio": metrics_dict["groundedness_ratio"],
            "latency": latency, # Use 'latency' key for plots.py compatibility
            "latency_total": latency, # Also 'latency_total' for CSV requirement
            "abstained": is_abs,
            "num_claims": len(claims),
            "num_supported": counts["supported"],
            "num_partial": counts["partial"],
            "num_unsupported": counts["unsupported"],
            "citation_precision": prec,
            "citation_recall": rec,
            "n_citations": len(found_citations),
            "n_gold_citations": len(gold_citations),
            "has_gold_citations": bool(gold_citations),
            "output_path_run_folder": str(run_dir.absolute()),
            "use_repair": use_repair,
            "use_nli": use_nli
        }
        csv_rows.append(csv_row)

        print(f"[{idx+1}/{len(all_queries)}] {eid} | Latency: {latency:.2f}s | SRC: {metrics_dict['src'] if metrics_dict['src'] is not None else 'N/A'}")

    # 5. Aggregate Metrics
    cnt = len(full_examples_list)
    
    def mean_m(key):
        vals = [r["metrics"][key] for r in full_examples_list if r["metrics"].get(key) is not None]
        return float(np.mean(vals)) if vals else 0.0
    
    agg = {
        "count_examples": cnt,
        "mean_src": mean_m("src"),
        "mean_ucr": mean_m("ucr"),
        "mean_avg_confidence": mean_m("avg_confidence"),
        "mean_groundedness_ratio": mean_m("groundedness_ratio"),
        "mean_citation_precision": mean_m("citation_precision"),
        "mean_citation_recall": mean_m("citation_recall"),
        "abstention_rate": sum(1 for r in full_examples_list if r["metrics"]["abstained"]) / max(1, cnt),
        "mean_latency": float(np.mean([r["latency"] for r in full_examples_list])) if full_examples_list else 0.0
    }

    # 6. Build Eval Report Bundle
    eval_results = {
        "timestamp_utc": exporter._utc_stamp(),
        "run_dir": str(run_dir.absolute()),
        "config": pipeline.config,
        "system": exporter.get_system_info(),
        "ablation": {"use_repair": use_repair, "use_nli": use_nli},
        "aggregate_metrics": agg,
        "examples": full_examples_list
    }
    
    # 7. Write Artifacts
    exporter.export_reports(run_dir, eval_results, csv_rows)
    exporter.export_examples_md(run_dir, full_examples_list, top_n=5)
    exporter.export_plots(run_dir, csv_rows)
    
    if output_dir:
        import shutil
        try:
            p = Path(output_dir)
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(run_dir / "eval_report.json", p)
            print(f"Copied report to {p}")
        except Exception as e:
            logger.error(f"Failed to copy report: {e}")

    # 8. Clean Console Summary
    print("\n" + "="*50)
    print(" EVALUATION COMPLETED")
    print(f" Folder: {run_dir}")
    print("-" * 50)
    print(f" Mean SRC:          {agg['mean_src']:.2%}")
    print(f" Mean Groundedness: {agg['mean_groundedness_ratio']:.2%}")
    print(f" Abstention:        {agg['abstention_rate']:.2%}")
    print("="*50 + "\n")
    
    pipeline.config["pipeline"]["use_repair"] = original_repair

    return eval_results