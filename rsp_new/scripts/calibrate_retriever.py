#!/usr/bin/env python3
"""
Retriever Calibration — Find optimal BM25 weight and top_k on clean data.

Sweeps BM25 weight (0.0 to 1.0) × top_k (3, 5, 8) on the clean MuSiQue corpus.
Uses a single strong model + ReAct agent.  Runs a small sample (default 20 questions)
to keep cost low, then picks the configuration with the best EM.

The winning (bm25_weight, top_k) should be locked for ALL subsequent experiments.

Usage:
  python scripts/calibrate_retriever.py                     # default sweep
  python scripts/calibrate_retriever.py --weights 0.3,0.5,0.7 --top-ks 3,5,8
  python scripts/calibrate_retriever.py --max-eval 30 --model strong
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from rsp_new.llm import get_llm_backend, get_model_name
from rsp_new.retrieval import HybridRetriever
from rsp_new.agents import ReActAgent
from rsp_new.evaluation import evaluate_answer


def save_calibration_results(out_path: Path, results, best_config) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_config": {
            "bm25_weight": best_config["bm25_weight"],
            "top_k": best_config["top_k"],
            "em": best_config["avg_em"],
        } if best_config else None,
        "all_results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def config_key(bm25_weight, top_k):
    return (round(float(bm25_weight), 6), int(top_k))


def select_best(results):
    if not results:
        return None
    return max(results, key=lambda r: (r.get("avg_em", 0), -r.get("total_tokens", 0)))


def load_qa(path: Path):
    data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def run_calibration_point(
    qa_data, corpus_path, model, bm25_weight, top_k, max_eval, max_steps=10
):
    """Run one (bm25_weight, top_k) configuration and return metrics."""
    actual_model = get_model_name(model)
    llm = get_llm_backend(model=actual_model)
    retriever = HybridRetriever(str(corpus_path), bm25_weight=bm25_weight)

    os.environ["RSP_SEARCH_TOP_K"] = str(top_k)

    agent = ReActAgent(llm, retriever)

    scores = []
    errors = 0
    total_tokens = 0
    total = min(max_eval, len(qa_data))

    for i, qa in enumerate(qa_data[:max_eval]):
        question = qa["question"]
        gold = qa["answer"]

        print(f"    [{i + 1}/{total}] {question[:70]}...", flush=True)
        try:
            result = agent.run(question, max_steps=max_steps)
            score = evaluate_answer(result.answer, gold)
            scores.append(score)
            total_tokens += result.total_tokens
            pred = (result.answer or "").replace("\n", " ")[:80]
            print(
                f"      score={score:.3f} tokens={result.total_tokens} "
                f"pred={pred!r} gold={gold!r}",
                flush=True,
            )
        except Exception as e:
            errors += 1
            scores.append(0.0)
            print(f"      [!] Error on q{i}: {str(e)[:120]}", flush=True)

    avg_em = sum(scores) / len(scores) if scores else 0
    return {
        "bm25_weight": bm25_weight,
        "top_k": top_k,
        "avg_em": avg_em,
        "scores": scores,
        "num_correct": sum(1 for s in scores if s >= 1.0),
        "num_eval": len(scores),
        "errors": errors,
        "total_tokens": total_tokens,
    }


def main():
    parser = argparse.ArgumentParser(description="Calibrate retriever hyperparameters")
    parser.add_argument("--benchmark", default="musique", help="Benchmark name")
    parser.add_argument("--model", default="strong", help="Model alias")
    parser.add_argument("--weights", default="0.0,0.2,0.3,0.5,0.7,1.0",
                        help="Comma-separated BM25 weights to try")
    parser.add_argument("--top-ks", default="3,5,8",
                        help="Comma-separated top_k values to try")
    parser.add_argument("--max-eval", type=int, default=20,
                        help="Number of questions to evaluate per config")
    parser.add_argument("--max-steps", type=int, default=10,
                        help="Max agent steps per question")
    parser.add_argument("--output", type=str, default=None,
                        help="Where to save calibration results")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    log_dir = base_dir / "logs"
    out_path = Path(args.output) if args.output else log_dir / "calibration_results.json"
    if not out_path.is_absolute():
        out_path = base_dir / out_path

    # Resolve paths
    if args.benchmark == "musique":
        corpus_path = base_dir / "data" / "musique" / "musique_sample_corpus.jsonl"
        qa_path = base_dir / "data" / "musique" / "musique_sample_qa.jsonl"
    elif args.benchmark == "hotpotqa":
        corpus_path = base_dir / "data" / "hotpotqa" / "hotpotqa_sample_corpus_hard.jsonl"
        qa_path = base_dir / "data" / "hotpotqa" / "hotpotqa_sample_qa_hard.jsonl"
    else:
        print(f"[ERROR] Unknown benchmark: {args.benchmark}")
        return

    if not corpus_path.exists() or not qa_path.exists():
        print(f"[ERROR] Data files not found. Run data preparation first.")
        print(f"  Corpus: {corpus_path}")
        print(f"  QA: {qa_path}")
        return

    qa_data = load_qa(qa_path)
    weights = [float(w) for w in args.weights.split(",")]
    top_ks = [int(k) for k in args.top_ks.split(",")]

    print("=" * 70)
    print("Retriever Calibration")
    print("=" * 70)
    print(f"Benchmark: {args.benchmark}")
    print(f"Model: {args.model} -> {get_model_name(args.model)}")
    print(f"BM25 weights: {weights}")
    print(f"Top-k values: {top_ks}")
    print(f"Questions: {min(args.max_eval, len(qa_data))}")
    print(f"Total configs: {len(weights) * len(top_ks)}")
    print()

    results = []
    completed = {}
    if out_path.exists():
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for result in saved.get("all_results", []):
                key = config_key(result["bm25_weight"], result["top_k"])
                completed[key] = result
            results = list(completed.values())
            if results:
                print(f"[Resume] Loaded {len(results)} completed calibration configs from {out_path}")
        except Exception as e:
            print(f"[WARNING] Could not read existing calibration results: {e}")

    for i, bm25_w in enumerate(weights):
        for j, top_k in enumerate(top_ks):
            config_num = i * len(top_ks) + j + 1
            total_configs = len(weights) * len(top_ks)
            print(f"[{config_num}/{total_configs}] bm25_weight={bm25_w:.1f}, top_k={top_k}")

            key = config_key(bm25_w, top_k)
            if key in completed:
                result = completed[key]
                print(f"    SKIP existing: EM={result['avg_em']:.3f} "
                      f"({result['num_correct']}/{result['num_eval']}) "
                      f"tokens={result['total_tokens']}")
                continue

            start = time.time()
            result = run_calibration_point(
                qa_data, corpus_path, args.model,
                bm25_w, top_k, args.max_eval, args.max_steps
            )
            elapsed = time.time() - start
            result["elapsed"] = elapsed

            print(f"    EM={result['avg_em']:.3f} "
                  f"({result['num_correct']}/{result['num_eval']}) "
                  f"tokens={result['total_tokens']} "
                  f"time={elapsed:.1f}s")

            results.append(result)
            completed[key] = result

            best_config = select_best(results)
            save_calibration_results(out_path, results, best_config)

    # Summary table
    best_config = select_best(results)
    print("\n" + "=" * 70)
    print("CALIBRATION RESULTS")
    print("=" * 70)
    print(f"{'BM25_w':<10} {'top_k':<8} {'EM':<10} {'Correct':<12} {'Tokens':<10}")
    print("-" * 50)
    for r in sorted(results, key=lambda x: -x["avg_em"]):
        marker = " <-- BEST" if r is best_config else ""
        print(f"{r['bm25_weight']:<10.1f} {r['top_k']:<8} "
              f"{r['avg_em']:<10.3f} {r['num_correct']}/{r['num_eval']:<8} "
              f"{r['total_tokens']:<10}{marker}")

    print("\n" + "=" * 70)
    print(f"OPTIMAL CONFIG: --bm25-weight {best_config['bm25_weight']} --top-k {best_config['top_k']}")
    print(f"  EM = {best_config['avg_em']:.3f}")
    print("=" * 70)
    print("\nUse this config for ALL subsequent experiments:")
    print(f"  python scripts/run_experiment_matrix.py --preset core "
          f"--bm25-weight {best_config['bm25_weight']} --top-k {best_config['top_k']}")

    # Save final results
    save_calibration_results(out_path, results, best_config)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
