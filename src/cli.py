import argparse
import sys
import json
from pathlib import Path

# --- Lazy Imports in commands to keep CLI fast ---

def _load_config(config_path: str):
    from src.utils.io import load_yaml
    return load_yaml(config_path)

def _make_pipeline(config_path: str):
    from src.pipeline.verirag_pipeline import VeriRAGPipeline
    from src.utils.logging import setup_logging
    
    setup_logging()
    config = _load_config(config_path)
    return VeriRAGPipeline(config)

# --- Commands ---

def cmd_build(args):
    pipeline = _make_pipeline(args.config)
    pipeline.build_corpus()
    print("Corpus built successfully.")

def cmd_ask(args):
    pipeline = _make_pipeline(args.config)
    
    # Ablation support via CLI flags (CLI overrides config)
    if args.no_repair:
        pipeline.config["pipeline"]["use_repair"] = False

    # Load index logic (assuming pipeline handles path resolution from config)
    # The original logic manually loaded it. We mimic that.
    index_dir = pipeline.config.get("processed_data_dir", "data/processed")
    pipeline.index.load(index_dir)

    results = pipeline.answer_query(args.query)

    print("\n--- VeriRAG Answer ---")
    print(results.get("answer_text", ""))

    print("\n--- Repaired Answer ---")
    print(results.get("repaired_answer", ""))

    print("\n--- Timings ---")
    for step, duration in results.get("timings", {}).items():
        print(f"{step}: {duration:.4f}s")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")

def cmd_eval(args):
    # Lazy import to avoid heavy dependencies (torch/pandas) if not needed
    from src.eval.run_eval import run_evaluation
    
    config = _load_config(args.config)
    
    # Initialize pipeline
    from src.pipeline.verirag_pipeline import VeriRAGPipeline
    pipeline = VeriRAGPipeline(config)
    # Ensure index is loaded
    index_dir = config.get("processed_data_dir", "data/processed")
    pipeline.index.load(index_dir)

    # Convert args to booleans for ablation (negate the 'no' flags)
    use_repair = not args.no_repair
    use_nli = not args.no_nli
    
    run_evaluation(
        pipeline=pipeline,
        queries_path=args.queries,
        output_dir=args.output,
        use_repair=use_repair,
        use_nli=use_nli
    )

def cmd_sweep(args):
    from src.eval.sweep import run_sweep
    
    config = _load_config(args.config)
    from src.pipeline.verirag_pipeline import VeriRAGPipeline
    pipeline = VeriRAGPipeline(config)
    index_dir = config.get("processed_data_dir", "data/processed")
    pipeline.index.load(index_dir)

    grid = {
        "verification.entailment_threshold": [float(x) for x in args.entail.split(",") if x.strip()],
        "verification.partial_threshold": [float(x) for x in args.partial.split(",") if x.strip()],
        "retrieval.top_k": [int(x) for x in args.topk.split(",") if x.strip()],
        "verification.alignment_top_k": [int(x) for x in args.alignk.split(",") if x.strip()],
    }

    report = run_sweep(config, pipeline, args.queries, out_root=args.out_root, grid=grid)
    best = report.get("best") or {}
    print("\n" + "="*50)
    print(" SWEEP COMPLETED")
    print("="*50)
    print("Best config overrides:")
    for k, v in best.items():
        if "mean_" in k or k in ("score", "abstention_rate"):
            continue
        print(f"- {k}: {v}")
    print(f"Score: {best.get('score')}")
    print(f"Outputs: {report.get('run_dir')}")
    print("="*50 + "\n")

# --- Main Parser ---

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="VeriRAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # build
    p_build = sub.add_parser("build", help="Build the corpus + FAISS index")
    p_build.add_argument("--config", default="configs/default.yaml", help="Path to config file")
    p_build.set_defaults(func=cmd_build)

    # ask
    p_ask = sub.add_parser("ask", help="Ask a query to the VeriRAG pipeline")
    p_ask.add_argument("query", help="The user query")
    p_ask.add_argument("--config", default="configs/default.yaml", help="Path to config file")
    p_ask.add_argument("--output", help="Path to save result JSON")
    p_ask.add_argument("--no-repair", action="store_true", help="Ablation: skip repair step")
    p_ask.set_defaults(func=cmd_ask)

    # eval
    p_eval = sub.add_parser("eval", help="Run evaluation suite")
    p_eval.add_argument("--config", default="configs/default.yaml", help="Path to config file")
    p_eval.add_argument("--queries", default="data/eval/eval_set.jsonl", help="Path to evaluation JSONL file")
    p_eval.add_argument("--output", help="Optional path to copy summary report JSON")
    p_eval.add_argument("--no-repair", action="store_true", help="Ablation: skip repair step")
    p_eval.add_argument("--no-nli", action="store_true", help="Ablation: skip NLI verification")
    p_eval.set_defaults(func=cmd_eval)

    # sweep
    p_sweep = sub.add_parser("sweep", help="Sweep thresholds and export calibration report")
    p_sweep.add_argument("--config", default="configs/default.yaml", help="Path to config file")
    p_sweep.add_argument("--queries", default="data/eval/eval_set.jsonl", help="Eval set (jsonl/json)")
    p_sweep.add_argument("--out-root", default="data/processed/runs", help="Root output folder")
    p_sweep.add_argument("--entail", default="0.70,0.75,0.80")
    p_sweep.add_argument("--partial", default="0.55,0.60,0.65")
    p_sweep.add_argument("--topk", default="3,5")
    p_sweep.add_argument("--alignk", default="2,3")
    p_sweep.set_defaults(func=cmd_sweep)

    return parser

def main():
    parser = build_parser()
    # If no args, print help
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
        
    args = parser.parse_args()
    
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()