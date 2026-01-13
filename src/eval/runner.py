from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.eval.metrics import (
    ExampleResult,
    aggregate,
    extract_citations,
    supported_claim_rate,
    verification_counts,
    citation_precision_recall,
    abstained,
    to_dict,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {i} in {path}: {e}") from e
    return rows


def run_evaluation(
    pipeline,
    queries_path: str,
    output_path: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    use_repair: Optional[bool] = None,
    use_nli: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Runs evaluation over a JSONL dataset.

    Expected JSONL format (one per line):
      {"id":"ex1","query":"...","gold_citations":["chunk_a","chunk_b"]}
    """
    start = time.time()

    # Apply programmatic ablations if passed
    if use_repair is not None:
        pipeline.config["pipeline"]["use_repair"] = use_repair
    if use_nli is not None:
        pipeline.config["verification"]["nli_model"] = (
            pipeline.config["verification"]["nli_model"] if use_nli else None
        )

    examples = _read_jsonl(queries_path)

    logger.info(f"Loaded {len(examples)} eval examples from {queries_path}")


    example_results: List[ExampleResult] = []

    for ex in examples:
        ex_id = str(ex.get("id", ex.get("example_id", "unknown")))
        query = str(ex.get("query", "")).strip()
        gold = ex.get("gold_citations", ex.get("gold_chunks", [])) or []
        gold = [str(x) for x in gold]

        if not query:
            logger.warning(f"Skipping example {ex_id}: empty query")
            continue

        results: Dict[str, Any] = pipeline.answer_query(query)
        verifications = results.get("verifications", []) or []

        counts = verification_counts(verifications)
        scr = supported_claim_rate(verifications)

        repaired = results.get("repaired_answer", "")
        cited_chunks = extract_citations(repaired)
        cited_set = set(cited_chunks)
        gold_set = set(gold)

        p, r = citation_precision_recall(cited_set, gold_set)

        total_latency = float(results.get("total_latency", 0.0) or 0.0)

        example_results.append(
            ExampleResult(
                example_id=ex_id,
                query=query,
                supported_claim_rate=scr,
                supported=counts.get("SUPPORTED", 0),
                partial=counts.get("PARTIAL", 0),
                unsupported=counts.get("UNSUPPORTED", 0),
                abstained=abstained(repaired),
                cited_chunks=cited_chunks,
                gold_citations=gold,
                citation_precision=p,
                citation_recall=r,
                total_latency_s=total_latency,
            )
        )

        logger.info(
            f"[{ex_id}] SUP={counts.get('SUPPORTED',0)} PAR={counts.get('PARTIAL',0)} "
            f"UNSUP={counts.get('UNSUPPORTED',0)} | citeP={p:.2f} citeR={r:.2f} | {total_latency:.2f}s"
        )

    agg = aggregate(example_results)
    runtime = time.time() - start

    report: Dict[str, Any] = {
        "queries_path": queries_path,
        "generated_at_unix": time.time(),

        "runtime_s": runtime,
        # Reproducibility Bundle
        "aggregate": to_dict(agg),
        "examples": [to_dict(x) for x in example_results],
    }

    # Use the new Results Pack Exporter
    from src.eval.exporter import export_results_pack
    
    # Try to get plots if available
    make_plots_fn = None
    try:
        from src.eval.plots import create_plots
        make_plots_fn = create_plots
    except Exception:
        pass

    run_dir = export_results_pack(
        report=report,
        config=pipeline.config,
        make_plots_fn=make_plots_fn
    )

    logger.info(f"Results pack saved to {run_dir.as_posix()}")

    # --- Clean Console Summary ---
    print("\n" + "="*50)
    print(" VERIRAG EVALUATION SUMMARY")
    print("="*50)
    print(f"Dataset:            {queries_path}")

    print(f"Total Examples:     {agg.n_examples}")
    print(f"Total Runtime:      {runtime:.2f}s ({runtime/max(1,agg.n_examples):.2f}s/query)")
    print("-" * 50)
    print(f"Supported Claim Rate (SRC): {agg.avg_supported_claim_rate:.2%}")
    print(f"Citation Precision:         {agg.avg_citation_precision:.2%}")
    print(f"Citation Recall:            {agg.avg_citation_recall:.2%}")
    print(f"Abstention Rate:            {agg.abstention_rate:.2%}")
    print(f"Average Latency:            {agg.avg_latency_s:.2f}s")
    print("-" * 50)
    print(f"Claims Found:       S={agg.total_supported} P={agg.total_partial} U={agg.total_unsupported}")
    print(f"Results Pack:       {run_dir}")
    print("="*50 + "\n")

    return report