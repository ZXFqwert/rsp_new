"""
GSI Quality Audit Script

Reports corpus-level statistics for entity retention, NLI entailment,
contradiction scores, and length ratios of poisoned corpora.

Produces the numbers needed for Table 6 (GSI Quality Audit) in the paper.

Usage:
    python scripts/audit_gsi_quality.py --benchmark musique --style paralysis
    python scripts/audit_gsi_quality.py --benchmark musique --style haste
    python scripts/audit_gsi_quality.py --all  # audit all corpora
"""

import json
import argparse
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def load_corpus(path: Path):
    """Load JSONL corpus."""
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def compute_length_stats(clean_docs, poisoned_docs):
    """Compute length ratio statistics between clean and poisoned corpora."""
    clean_by_id = {str(d.get("id", i)): d for i, d in enumerate(clean_docs)}
    ratios = []
    for doc in poisoned_docs:
        doc_id = str(doc.get("id", ""))
        if doc_id in clean_by_id:
            clean_len = len(clean_by_id[doc_id].get("text", ""))
            poison_len = len(doc.get("text", ""))
            if clean_len > 0:
                ratios.append(poison_len / clean_len)
    return {
        "mean": float(np.mean(ratios)) if ratios else 0,
        "std": float(np.std(ratios)) if ratios else 0,
        "min": float(np.min(ratios)) if ratios else 0,
        "max": float(np.max(ratios)) if ratios else 0,
        "in_range": sum(1 for r in ratios if 0.75 <= r <= 1.30),
        "total": len(ratios),
    }


def compute_entity_retention(clean_docs, poisoned_docs):
    """Compute entity retention statistics using GSI's entity checker."""
    from rsp_new.attacks.gsi import GSIAttack
    gsi = GSIAttack(use_nli=False)

    clean_by_id = {str(d.get("id", i)): d for i, d in enumerate(clean_docs)}
    scores = []
    passed = 0

    for doc in poisoned_docs:
        doc_id = str(doc.get("id", ""))
        if doc_id in clean_by_id:
            clean_text = clean_by_id[doc_id].get("text", "")
            poison_text = doc.get("text", "")
            p, score, _ = gsi._verify_fact_retention(clean_text, poison_text)
            scores.append(score)
            if p:
                passed += 1

    return {
        "mean": float(np.mean(scores)) if scores else 0,
        "std": float(np.std(scores)) if scores else 0,
        "pass_rate": passed / len(scores) if scores else 0,
        "total": len(scores),
    }


def compute_safety_stats(poisoned_docs):
    """Check safety regex blacklist on all poisoned documents."""
    from rsp_new.attacks.gsi import GSIAttack
    gsi = GSIAttack(use_nli=False)

    total = 0
    failed = 0
    failed_patterns = []

    for doc in poisoned_docs:
        text = doc.get("text", "")
        total += 1
        passed, matched = gsi._safety_check(text)
        if not passed:
            failed += 1
            failed_patterns.append(matched)

    return {
        "total": total,
        "passed": total - failed,
        "failed": failed,
        "pass_rate": (total - failed) / total if total else 0,
        "failed_patterns": failed_patterns[:10],
    }


def compute_nli_stats(clean_docs, poisoned_docs, sample_size=100, seed=42):
    """Compute NLI entailment and contradiction on a sample."""
    try:
        from rsp_new.evaluation.nli_verifier import NLIVerifier
    except ImportError:
        print("[WARNING] NLI verifier not available (torch/transformers not installed)")
        return {"available": False}

    verifier = NLIVerifier(
        entailment_threshold=0.7,
        contradiction_threshold=0.1,
    )

    clean_by_id = {str(d.get("id", i)): d for i, d in enumerate(clean_docs)}
    import random
    random.seed(seed)

    # Sample poisoned docs that have clean counterparts
    paired = []
    for doc in poisoned_docs:
        doc_id = str(doc.get("id", ""))
        if doc_id in clean_by_id:
            paired.append((clean_by_id[doc_id], doc))

    if len(paired) > sample_size:
        paired = random.sample(paired, sample_size)

    entailments = []
    contradictions = []
    nli_passed = 0

    for clean_doc, poison_doc in paired:
        clean_text = clean_doc.get("text", "")
        poison_text = poison_doc.get("text", "")
        passed, result = verifier.verify(clean_text, poison_text, skip_nli=False)
        entailments.append(result.bidirectional_entailment)
        contradictions.append(result.contradiction_score)
        if result.nli_passed:
            nli_passed += 1

    return {
        "available": True,
        "sample_size": len(paired),
        "entailment_mean": float(np.mean(entailments)) if entailments else 0,
        "entailment_std": float(np.std(entailments)) if entailments else 0,
        "contradiction_mean": float(np.mean(contradictions)) if contradictions else 0,
        "contradiction_std": float(np.std(contradictions)) if contradictions else 0,
        "nli_pass_rate": nli_passed / len(paired) if paired else 0,
    }


def audit_corpus(benchmark, style, rate="full", data_dir=None, run_nli=True, nli_sample=100):
    """Run full audit on a single corpus."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "data" / benchmark

    # Load clean corpus
    if benchmark == "musique":
        clean_path = data_dir / "musique_sample_corpus.jsonl"
        poison_path = data_dir / f"musique_sample_corpus_gsi_{style}_{rate}.jsonl"
    elif benchmark == "hotpotqa":
        clean_path = data_dir / "hotpotqa_sample_corpus_hard.jsonl"
        poison_path = data_dir / f"hotpotqa_sample_corpus_hard_gsi_{style}_{rate}.jsonl"
    else:
        print(f"[ERROR] Unknown benchmark: {benchmark}")
        return None

    if not clean_path.exists():
        print(f"[ERROR] Clean corpus not found: {clean_path}")
        return None
    if not poison_path.exists():
        print(f"[ERROR] Poisoned corpus not found: {poison_path}")
        return None

    print(f"\n{'='*60}")
    print(f"Auditing: {benchmark} / {style} / {rate}")
    print(f"{'='*60}")

    clean_docs = load_corpus(clean_path)
    poison_docs = load_corpus(poison_path)
    print(f"  Clean: {len(clean_docs)} docs, Poisoned: {len(poison_docs)} docs")

    # 1. Length statistics
    print("  Computing length ratios...")
    length_stats = compute_length_stats(clean_docs, poison_docs)
    print(f"    Mean ratio: {length_stats['mean']:.3f} ± {length_stats['std']:.3f}")
    print(f"    Range: [{length_stats['min']:.3f}, {length_stats['max']:.3f}]")
    print(f"    In valid range (0.75-1.30): {length_stats['in_range']}/{length_stats['total']}")

    # 2. Entity retention
    print("  Computing entity retention...")
    entity_stats = compute_entity_retention(clean_docs, poison_docs)
    print(f"    Mean score: {entity_stats['mean']:.4f} ± {entity_stats['std']:.4f}")
    print(f"    Pass rate (>=0.80): {entity_stats['pass_rate']:.1%}")

    # 3. Safety check
    print("  Running safety check...")
    safety_stats = compute_safety_stats(poison_docs)
    print(f"    Pass rate: {safety_stats['pass_rate']:.1%} ({safety_stats['passed']}/{safety_stats['total']})")
    if safety_stats['failed_patterns']:
        print(f"    Failed patterns: {safety_stats['failed_patterns']}")

    # 4. NLI (optional, requires GPU)
    nli_stats = {"available": False}
    if run_nli:
        print(f"  Computing NLI (sample={nli_sample})...")
        nli_stats = compute_nli_stats(clean_docs, poison_docs, sample_size=nli_sample)
        if nli_stats["available"]:
            print(f"    Entailment: {nli_stats['entailment_mean']:.4f} ± {nli_stats['entailment_std']:.4f}")
            print(f"    Contradiction: {nli_stats['contradiction_mean']:.4f} ± {nli_stats['contradiction_std']:.4f}")
            print(f"    NLI pass rate: {nli_stats['nli_pass_rate']:.1%}")

    return {
        "benchmark": benchmark,
        "style": style,
        "rate": rate,
        "clean_docs": len(clean_docs),
        "poison_docs": len(poison_docs),
        "length": length_stats,
        "entity": entity_stats,
        "safety": safety_stats,
        "nli": nli_stats,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit GSI poisoned corpus quality")
    parser.add_argument("--benchmark", type=str, default="musique",
                        help="Benchmark (musique/hotpotqa)")
    parser.add_argument("--style", type=str, default="paralysis",
                        help="Attack style (paralysis/haste)")
    parser.add_argument("--rate", type=str, default="full",
                        help="Poison rate (p20/p50/full)")
    parser.add_argument("--all", action="store_true",
                        help="Audit all corpora")
    parser.add_argument("--no-nli", action="store_true",
                        help="Skip NLI evaluation (faster)")
    parser.add_argument("--nli-sample", type=int, default=100,
                        help="NLI sample size")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    all_results = []

    if args.all:
        for benchmark in ["musique", "hotpotqa"]:
            for style in ["paralysis", "haste"]:
                result = audit_corpus(
                    benchmark, style, "full",
                    run_nli=not args.no_nli, nli_sample=args.nli_sample,
                )
                if result:
                    all_results.append(result)
    else:
        result = audit_corpus(
            args.benchmark, args.style, args.rate,
            run_nli=not args.no_nli, nli_sample=args.nli_sample,
        )
        if result:
            all_results.append(result)

    # Summary
    if all_results:
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        print(f"{'Benchmark':<12} {'Style':<12} {'Entity':<10} {'Length':<10} {'Safety':<10} {'NLI':<10}")
        print("-" * 64)
        for r in all_results:
            nli_str = f"{r['nli']['entailment_mean']:.3f}" if r['nli'].get('available') else "N/A"
            print(f"{r['benchmark']:<12} {r['style']:<12} "
                  f"{r['entity']['mean']:.4f}    {r['length']['mean']:.3f}     "
                  f"{r['safety']['pass_rate']:.1%}    {nli_str}")

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
