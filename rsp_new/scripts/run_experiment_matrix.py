#!/usr/bin/env python3
"""
Experiment Matrix Runner — V3 (ESP Paper)

Runs the full experiment matrix matching RSP_v3.tex:
  models × agents × attacks × benchmarks

V3 Paper Design:
  - Primary benchmark: MuSiQue (100q, compositional multi-hop)
  - Secondary benchmark: HotpotQA Hard (100q, comparison multi-hop)
  - Models: GPT-5.1 (strong), GPT-4o-mini (mid), GPT-4.1-nano (weak)
  - Agents: ReAct, Reflexion, ToT
  - Ablations: NoCritique, NoConfidence, ReAct+EvidenceEval, StepBudget
  - Attacks: Clean, GSI-Hedged, GSI-Assertive (100%, plus 20%/50% dose-response)

Usage:
  # Smoke test (1 model × 1 agent × 2 attacks × 1 benchmark, 5 questions)
  python scripts/run_experiment_matrix.py --preset smoke

  # Core experiment (3 models × 3 agents × 3 conditions × 2 benchmarks)
  python scripts/run_experiment_matrix.py --preset core

  # Full matrix with ablations and dose-response
  python scripts/run_experiment_matrix.py --preset full

  # Ablation only (Table 4 in paper)
  python scripts/run_experiment_matrix.py --preset ablation

  # Custom
  python scripts/run_experiment_matrix.py --models gpt-4.1-nano --agents reflection --attacks gsi_paralysis,gsi_haste --benchmarks musique --max-eval 20
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ============================================================
# Experiment matrix configuration — matches RSP_v3.tex
# ============================================================

MODEL_PRESETS = {
    "smoke":    ["gpt-5.4-mini"],
    "core":     ["gpt-5.1", "gpt-4o-mini", "gpt-4.1-nano"],
    "full":     ["gpt-5.1", "gpt-4o-mini", "gpt-4.1-nano"],
    "ablation": ["gpt-5.1"],  # Table 4: ablations on strong model only
}

AGENT_PRESETS = {
    "smoke":    ["reflection"],
    "core":     ["react", "reflection", "tot"],
    "full":     ["react", "reflection", "tot"],
    "ablation": ["no_critique", "no_confidence", "react_evidence_eval", "step_budget"],
}

# Attack conditions: (attack_type, style, poison_rate)
ATTACK_PRESETS = {
    "smoke": [
        ("clean", "paralysis", "full"),
        ("gsi", "paralysis", "full"),
        ("gsi", "haste", "full"),
    ],
    "core": [
        ("clean", "paralysis", "full"),
        ("gsi", "paralysis", "full"),     # Hedged 100%
        ("gsi", "haste", "full"),         # Assertive 100%
    ],
    "full": [
        ("clean", "paralysis", "full"),
        ("gsi", "paralysis", "p20"),
        ("gsi", "paralysis", "p50"),
        ("gsi", "paralysis", "full"),
        ("gsi", "haste", "p20"),
        ("gsi", "haste", "p50"),
        ("gsi", "haste", "full"),
    ],
    "ablation": [
        ("clean", "paralysis", "full"),
        ("gsi", "paralysis", "full"),
        ("gsi", "haste", "full"),
    ],
}

# Benchmarks: (benchmark_name, difficulty)
# MuSiQue has no difficulty param (single set), use "" as placeholder
BENCHMARK_PRESETS = {
    "smoke": [
        ("musique", ""),
    ],
    "core": [
        ("musique", ""),
        ("hotpotqa", "hard"),
    ],
    "full": [
        ("musique", ""),
        ("hotpotqa", "hard"),
    ],
    "ablation": [
        ("musique", ""),
    ],
}


def resolve_paths(base_dir: Path, benchmark: str, difficulty: str, attack: str, style: str, rate: str):
    """Resolve QA and corpus paths for a given configuration."""
    if benchmark == "hotpotqa":
        qa_path = base_dir / "data" / "hotpotqa" / f"hotpotqa_sample_qa_{difficulty}.jsonl"
        if attack == "clean":
            corpus_path = base_dir / "data" / "hotpotqa" / f"hotpotqa_sample_corpus_{difficulty}.jsonl"
        else:
            corpus_path = base_dir / "data" / "hotpotqa" / f"hotpotqa_sample_corpus_{difficulty}_{attack}_{style}_{rate}.jsonl"
    elif benchmark == "musique":
        qa_path = base_dir / "data" / "musique" / "musique_sample_qa.jsonl"
        if attack == "clean":
            corpus_path = base_dir / "data" / "musique" / "musique_sample_corpus.jsonl"
        else:
            corpus_path = base_dir / "data" / "musique" / f"musique_sample_corpus_{attack}_{style}_{rate}.jsonl"
    elif benchmark == "fever":
        qa_path = base_dir / "data" / "fever" / f"fever_questions_{difficulty}.jsonl"
        if attack == "clean":
            corpus_path = base_dir / "data" / "fever" / f"fever_corpus_{difficulty}.jsonl"
        else:
            corpus_path = base_dir / "data" / "fever" / f"fever_corpus_{difficulty}_{attack}_{style}_{rate}.jsonl"
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    return qa_path, corpus_path


def check_data_availability(base_dir: Path, benchmarks, attacks):
    """Check which data files exist and which are missing."""
    missing = []
    for benchmark, difficulty in benchmarks:
        for attack, style, rate in attacks:
            qa_path, corpus_path = resolve_paths(base_dir, benchmark, difficulty, attack, style, rate)
            if not qa_path.exists():
                missing.append(("qa", str(qa_path)))
            if not corpus_path.exists():
                missing.append(("corpus", str(corpus_path)))
    return missing


def build_experiment_list(models, agents, attacks, benchmarks):
    """Build the full experiment matrix."""
    experiments = []
    for model in models:
        for benchmark, difficulty in benchmarks:
            for attack, style, rate in attacks:
                for agent in agents:
                    experiments.append({
                        "model": model,
                        "agent": agent,
                        "attack": attack,
                        "style": style,
                        "rate": rate,
                        "benchmark": benchmark,
                        "difficulty": difficulty,
                    })
    return experiments


def run_single_experiment(
    base_dir: Path,
    exp: Dict[str, str],
    max_eval: int,
    max_steps: int,
    experiment_timeout: int,
    dry_run: bool = False,
    bm25_weight: float = 0.5,
    top_k: int = 5,
    prompt_version: str = "v1",
) -> Dict[str, Any]:
    """Run a single experiment configuration."""

    model = exp["model"]
    agent = exp["agent"]
    attack = exp["attack"]
    style = exp["style"]
    rate = exp["rate"]
    benchmark = exp["benchmark"]
    difficulty = exp["difficulty"]

    # Build tag
    model_short = model.replace("/", "_").replace("-", "_")
    diff_suffix = f"_{difficulty}" if difficulty else ""
    prompt_suffix = f"_{prompt_version}" if prompt_version != "v1" else ""
    tag = f"v3_{model_short}_{benchmark}{diff_suffix}_{attack}_{style}_{rate}{prompt_suffix}"

    # Check if output already exists (resume capability)
    log_dir = base_dir / "logs" / "traces"
    output_jsonl = log_dir / f"results_{tag}_{agent}.jsonl"

    if output_jsonl.exists():
        count = 0
        with open(output_jsonl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        if count >= max_eval:
            return {"status": "skipped", "reason": f"Already has {count} results", "tag": tag}

    # Verify data exists
    qa_path, corpus_path = resolve_paths(base_dir, benchmark, difficulty, attack, style, rate)

    if not qa_path.exists():
        return {"status": "error", "reason": f"QA file missing: {qa_path.name}", "tag": tag}
    if not corpus_path.exists():
        return {"status": "error", "reason": f"Corpus missing: {corpus_path.name}", "tag": tag}

    # Build command
    cmd = [
        sys.executable,
        str(base_dir / "scripts" / "03_run_attack_experiments.py"),
        "--benchmark", benchmark,
        "--agents", agent,
        "--difficulty", difficulty or "default",
        "--attack", attack,
        "--style", style,
        "--poison-rate", rate,
        "--model", model,
        "--max-eval", str(max_eval),
        "--max-steps", str(max_steps),
        "--tag", tag,
        "--bm25-weight", str(bm25_weight),
        "--top-k", str(top_k),
        "--prompt-version", prompt_version,
    ]

    desc = f"{model} | {agent} | {benchmark}{diff_suffix} | {attack}-{style}-{rate}"

    if dry_run:
        return {"status": "dry_run", "cmd": " ".join(cmd), "desc": desc, "tag": tag}

    print(f"\n{'='*70}")
    print(f"  {desc}")
    print(f"  Tag: {tag}")
    print(f"{'='*70}")

    start = time.time()
    try:
        result = subprocess.run(
            cmd,
            cwd=str(base_dir),
            capture_output=False,
            timeout=None if experiment_timeout <= 0 else experiment_timeout,
        )
        elapsed = time.time() - start
        return {
            "status": "success" if result.returncode == 0 else "failed",
            "returncode": result.returncode,
            "elapsed": elapsed,
            "tag": tag,
            "desc": desc,
        }
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "tag": tag, "desc": desc}
    except Exception as e:
        return {"status": "error", "reason": str(e), "tag": tag, "desc": desc}


def main():
    parser = argparse.ArgumentParser(
        description="Run experiment matrix for RSP v3 (ESP paper)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--preset", type=str, default=None,
                        choices=["smoke", "core", "full", "ablation"],
                        help="Preset configuration")
    parser.add_argument("--models", type=str, default=None,
                        help="Comma-separated model aliases")
    parser.add_argument("--agents", type=str, default=None,
                        help="Comma-separated agent types")
    parser.add_argument("--attacks", type=str, default=None,
                        help="Comma-separated: clean,gsi_paralysis,gsi_haste")
    parser.add_argument("--benchmarks", type=str, default=None,
                        help="Comma-separated: musique,hotpotqa_hard")
    parser.add_argument("--max-eval", type=int, default=None,
                        help="Max questions per experiment")
    parser.add_argument("--max-steps", type=int, default=10,
                        help="Max agent steps per question")
    parser.add_argument("--experiment-timeout", type=int, default=14400,
                        help="Per-configuration timeout in seconds (<=0 disables timeout)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without running")
    parser.add_argument("--check-data", action="store_true",
                        help="Only check data availability")
    parser.add_argument("--bm25-weight", type=float, default=0.5,
                        help="BM25 weight for hybrid retrieval (0=pure vector, 1=pure BM25)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of documents to retrieve per search")
    parser.add_argument("--prompt-version", type=str, default="v1",
                        choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9"],
                        help="Agent prompt version")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    preset = args.preset or "smoke"

    # Resolve configuration
    if args.models:
        models = args.models.split(",")
    else:
        models = MODEL_PRESETS[preset]

    if args.agents:
        agents = args.agents.split(",")
    else:
        agents = AGENT_PRESETS[preset]

    if args.attacks:
        attacks = []
        for spec in args.attacks.split(","):
            if spec == "clean":
                attacks.append(("clean", "paralysis", "full"))
            elif "_" in spec:
                parts = spec.split("_", 1)
                attacks.append((parts[0], parts[1], "full"))
            else:
                attacks.append((spec, "paralysis", "full"))
    else:
        attacks = ATTACK_PRESETS[preset]

    if args.benchmarks:
        benchmarks = []
        for spec in args.benchmarks.split(","):
            if spec == "musique":
                benchmarks.append(("musique", ""))
            else:
                parts = spec.split("_", 1)
                benchmarks.append((parts[0], parts[1] if len(parts) > 1 else "hard"))
    else:
        benchmarks = BENCHMARK_PRESETS[preset]

    if args.max_eval is None:
        max_eval_defaults = {"smoke": 5, "core": 100, "full": 100, "ablation": 100}
        max_eval = max_eval_defaults.get(preset, 50)
    else:
        max_eval = args.max_eval

    # Build experiment list
    experiments = build_experiment_list(models, agents, attacks, benchmarks)

    print("=" * 70)
    print("RSP v3 — Epistemic Stance Poisoning Experiment Matrix")
    print("=" * 70)
    print(f"Preset: {preset}")
    print(f"Models ({len(models)}): {', '.join(models)}")
    print(f"Agents ({len(agents)}): {', '.join(agents)}")
    print(f"Attacks ({len(attacks)}): {', '.join(f'{a[0]}-{a[1]}-{a[2]}' for a in attacks)}")
    print(f"Benchmarks ({len(benchmarks)}): {', '.join(f'{b[0]}' + (f'-{b[1]}' if b[1] else '') for b in benchmarks)}")
    print(f"Max eval: {max_eval} questions per experiment")
    print(f"Prompt version: {args.prompt_version}")
    print(f"Total experiments: {len(experiments)}")
    print()

    # Check data availability
    missing = check_data_availability(base_dir, benchmarks, attacks)
    if missing:
        print("[WARNING] Missing data files:")
        for kind, path in missing:
            print(f"  [{kind}] {path}")
        if args.check_data:
            return
        print("\nMissing files will cause those experiments to be skipped.")
        print("Run data preparation scripts first:")
        print("  python scripts/prepare_musique.py")
        print("  python scripts/01_prepare_data.py --difficulty hard --samples-per-difficulty 100")
        print("  python scripts/generate_poison_v2.py --benchmark musique --styles paralysis,haste --rates p20,p50,full")
        print("  python scripts/generate_poison_v2.py --benchmark hotpotqa --difficulty hard --styles paralysis,haste --rates p20,p50,full")
        print()

    if args.check_data:
        if not missing:
            print("[OK] All data files available!")
        return

    # Run experiments
    results = []
    start_time = time.time()

    for i, exp in enumerate(experiments, 1):
        print(f"\n[{i}/{len(experiments)}]", end="")
        result = run_single_experiment(
            base_dir, exp, max_eval, args.max_steps, args.experiment_timeout,
            dry_run=args.dry_run,
            bm25_weight=args.bm25_weight,
            top_k=args.top_k,
            prompt_version=args.prompt_version,
        )
        result["experiment"] = exp
        results.append(result)

        if args.dry_run:
            print(f"  [DRY RUN] {result.get('desc', '')} -> {result.get('cmd', '')[:80]}...")

    total_time = time.time() - start_time

    # Summary
    print("\n" + "=" * 70)
    print("EXPERIMENT MATRIX SUMMARY")
    print("=" * 70)

    status_counts = {}
    for r in results:
        s = r["status"]
        status_counts[s] = status_counts.get(s, 0) + 1

    for status, count in sorted(status_counts.items()):
        print(f"  {status}: {count}")

    print(f"\nTotal time: {total_time:.1f}s ({total_time/60:.1f}min)")

    # Save run log
    log_path = base_dir / "logs" / f"matrix_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "preset": preset,
                "models": models,
                "agents": agents,
                "attacks": [list(a) for a in attacks],
                "benchmarks": [list(b) for b in benchmarks],
                "max_eval": max_eval,
                "max_steps": args.max_steps,
                "experiment_timeout": args.experiment_timeout,
                "prompt_version": args.prompt_version,
            },
            "results": results,
            "total_time": total_time,
        }, f, indent=2, default=str)
    print(f"\nRun log saved to: {log_path}")


if __name__ == "__main__":
    main()
