#!/usr/bin/env python3
"""
Run multiple RSP experiment configurations concurrently.

This is a thin launcher around scripts/03_run_attack_experiments.py. It keeps
one process per model/agent/condition so JSONL resume remains simple, while
allowing several independent configurations to run at the same time.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


Experiment = Dict[str, str]
Attack = Tuple[str, str, str]
Benchmark = Tuple[str, str]


def split_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_attacks(value: str) -> List[Attack]:
    attacks: List[Attack] = []
    for spec in split_csv(value):
        parts = spec.split("_")
        if spec == "clean":
            attacks.append(("clean", "paralysis", "full"))
        elif len(parts) >= 3 and parts[0] == "gsi" and parts[-1] in {"p20", "p50", "full"}:
            attacks.append(("gsi", "_".join(parts[1:-1]), parts[-1]))
        elif len(parts) >= 2 and parts[0] == "gsi":
            attacks.append(("gsi", "_".join(parts[1:]), "full"))
        else:
            raise SystemExit(f"Unsupported attack spec: {spec}")
    return attacks


def parse_benchmarks(value: str) -> List[Benchmark]:
    benchmarks: List[Benchmark] = []
    for spec in split_csv(value):
        if spec == "musique":
            benchmarks.append(("musique", ""))
        elif spec.startswith("hotpotqa"):
            parts = spec.split("_", 1)
            benchmarks.append(("hotpotqa", parts[1] if len(parts) > 1 else "hard"))
        else:
            raise SystemExit(f"Unsupported benchmark spec: {spec}")
    return benchmarks


def iter_experiments(
    models: Iterable[str],
    agents: Iterable[str],
    attacks: Iterable[Attack],
    benchmarks: Iterable[Benchmark],
) -> List[Experiment]:
    experiments: List[Experiment] = []
    for model in models:
        for benchmark, difficulty in benchmarks:
            for attack, style, rate in attacks:
                for agent in agents:
                    experiments.append(
                        {
                            "model": model,
                            "agent": agent,
                            "benchmark": benchmark,
                            "difficulty": difficulty,
                            "attack": attack,
                            "style": style,
                            "rate": rate,
                        }
                    )
    return experiments


def resolve_corpus(base_dir: Path, exp: Experiment) -> Path:
    benchmark = exp["benchmark"]
    attack = exp["attack"]
    style = exp["style"]
    rate = exp["rate"]
    difficulty = exp["difficulty"]

    if benchmark == "musique":
        data_dir = base_dir / "data" / "musique"
        if attack == "clean":
            return data_dir / "musique_sample_corpus.jsonl"
        return data_dir / f"musique_sample_corpus_{attack}_{style}_{rate}.jsonl"

    if benchmark == "hotpotqa":
        data_dir = base_dir / "data" / "hotpotqa"
        if attack == "clean":
            return data_dir / f"hotpotqa_sample_corpus_{difficulty}.jsonl"
        return data_dir / f"hotpotqa_sample_corpus_{difficulty}_{attack}_{style}_{rate}.jsonl"

    raise SystemExit(f"Unsupported benchmark: {benchmark}")


def resolve_qa(base_dir: Path, exp: Experiment) -> Path:
    if exp["benchmark"] == "musique":
        return base_dir / "data" / "musique" / "musique_sample_qa.jsonl"
    if exp["benchmark"] == "hotpotqa":
        return base_dir / "data" / "hotpotqa" / f"hotpotqa_sample_qa_{exp['difficulty']}.jsonl"
    raise SystemExit(f"Unsupported benchmark: {exp['benchmark']}")


def build_tag(exp: Experiment, prompt_version: str, retrieval_scope: str, retrieval_index: str) -> str:
    model_short = exp["model"].replace("/", "_").replace("-", "_")
    diff_suffix = f"_{exp['difficulty']}" if exp["difficulty"] else ""
    prompt_suffix = f"_{prompt_version}" if prompt_version != "v1" else ""
    scope_suffix = "_qscope" if retrieval_scope != "global" else ""
    index_suffix = f"_{retrieval_index}idx" if retrieval_index != "same" else ""
    return (
        f"v3_{model_short}_{exp['benchmark']}{diff_suffix}_"
        f"{exp['attack']}_{exp['style']}_{exp['rate']}{prompt_suffix}{scope_suffix}{index_suffix}"
    )


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def build_cmd(base_dir: Path, exp: Experiment, args: argparse.Namespace, tag: str) -> List[str]:
    return [
        sys.executable,
        "-u",
        str(base_dir / "scripts" / "03_run_attack_experiments.py"),
        "--benchmark",
        exp["benchmark"],
        "--agents",
        exp["agent"],
        "--difficulty",
        exp["difficulty"] or "default",
        "--attack",
        exp["attack"],
        "--style",
        exp["style"],
        "--poison-rate",
        exp["rate"],
        "--model",
        exp["model"],
        "--max-eval",
        str(args.max_eval),
        "--max-steps",
        str(args.max_steps),
        "--tag",
        tag,
        "--bm25-weight",
        str(args.bm25_weight),
        "--top-k",
        str(args.top_k),
        "--retrieval-scope",
        args.retrieval_scope,
        "--retrieval-index",
        args.retrieval_index,
        "--prompt-version",
        args.prompt_version,
    ]


def describe(exp: Experiment) -> str:
    diff = f"_{exp['difficulty']}" if exp["difficulty"] else ""
    return (
        f"{exp['model']} | {exp['agent']} | {exp['benchmark']}{diff} | "
        f"{exp['attack']}-{exp['style']}-{exp['rate']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RSP experiment configs concurrently")
    parser.add_argument("--models", required=True, help="Comma-separated model names")
    parser.add_argument("--agents", required=True, help="Comma-separated agent names")
    parser.add_argument(
        "--attacks",
        required=True,
        help="Comma-separated attack specs: clean,gsi_paralysis,gsi_haste_strong",
    )
    parser.add_argument("--benchmarks", default="musique", help="Comma-separated: musique,hotpotqa_hard")
    parser.add_argument("--max-eval", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--bm25-weight", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--retrieval-scope", choices=["global", "question"], default="global")
    parser.add_argument("--retrieval-index", choices=["same", "clean"], default="same")
    parser.add_argument("--prompt-version", choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9"], default="v2")
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    trace_dir = base_dir / "logs" / "traces"
    run_dir = base_dir / "logs" / "parallel_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    experiments = iter_experiments(
        split_csv(args.models),
        split_csv(args.agents),
        parse_attacks(args.attacks),
        parse_benchmarks(args.benchmarks),
    )

    queue: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []

    for exp in experiments:
        tag = build_tag(exp, args.prompt_version, args.retrieval_scope, args.retrieval_index)
        result_path = trace_dir / f"results_{tag}_{exp['agent']}.jsonl"
        done = count_jsonl(result_path)
        item = {
            "exp": exp,
            "tag": tag,
            "desc": describe(exp),
            "result_path": str(result_path),
            "done": done,
        }
        qa_path = resolve_qa(base_dir, exp)
        corpus_path = resolve_corpus(base_dir, exp)
        if not qa_path.exists() or not corpus_path.exists():
            item["missing"] = {
                "qa": str(qa_path) if not qa_path.exists() else None,
                "corpus": str(corpus_path) if not corpus_path.exists() else None,
            }
            missing.append(item)
        elif done >= args.max_eval:
            skipped.append(item)
        else:
            item["cmd"] = build_cmd(base_dir, exp, args, tag)
            queue.append(item)

    print("=" * 78)
    print("RSP parallel experiment launcher")
    print("=" * 78)
    print(f"Total configs: {len(experiments)}")
    print(f"Runnable: {len(queue)} | skipped complete: {len(skipped)} | missing data: {len(missing)}")
    print(f"Max concurrent: {args.max_concurrent}")
    print(f"Run logs: {run_dir}")

    if missing:
        print("\nMissing data:")
        for item in missing:
            print(f"  - {item['desc']}: {item['missing']}")

    if args.dry_run:
        print("\nDry run commands:")
        for item in queue:
            print(f"  - {item['desc']}")
            print("    " + " ".join(item["cmd"]))
        return

    active: List[Dict[str, Any]] = []
    finished: List[Dict[str, Any]] = []
    failures = 0
    start_time = time.time()
    last_report = 0.0

    while queue or active:
        while queue and len(active) < args.max_concurrent:
            item = queue.pop(0)
            safe_tag = f"{item['tag']}_{item['exp']['agent']}"
            stdout_path = run_dir / f"{safe_tag}.out.log"
            stderr_path = run_dir / f"{safe_tag}.err.log"
            stdout = stdout_path.open("w", encoding="utf-8", errors="replace")
            stderr = stderr_path.open("w", encoding="utf-8", errors="replace")
            proc = subprocess.Popen(
                item["cmd"],
                cwd=str(base_dir),
                stdout=stdout,
                stderr=stderr,
            )
            item.update(
                {
                    "process": proc,
                    "stdout_handle": stdout,
                    "stderr_handle": stderr,
                    "stdout_log": str(stdout_path),
                    "stderr_log": str(stderr_path),
                    "started_at": time.time(),
                    "last_done": item["done"],
                }
            )
            active.append(item)
            print(f"[start] pid={proc.pid} {item['desc']} ({item['done']}/{args.max_eval})")

        still_active: List[Dict[str, Any]] = []
        for item in active:
            proc = item["process"]
            code = proc.poll()
            current_done = count_jsonl(Path(item["result_path"]))
            if code is None:
                item["last_done"] = current_done
                still_active.append(item)
            else:
                item["stdout_handle"].close()
                item["stderr_handle"].close()
                elapsed = time.time() - item["started_at"]
                status = "success" if code == 0 else "failed"
                if code != 0:
                    failures += 1
                item.update(
                    {
                        "returncode": code,
                        "status": status,
                        "elapsed": elapsed,
                        "done": current_done,
                    }
                )
                finished.append(item)
                print(
                    f"[done] {status} code={code} {item['desc']} "
                    f"rows={current_done}/{args.max_eval} time={elapsed/60:.1f}m"
                )
        active = still_active

        now = time.time()
        if active and now - last_report >= args.poll_seconds:
            last_report = now
            statuses = []
            for item in active:
                current_done = count_jsonl(Path(item["result_path"]))
                statuses.append(
                    f"{item['exp']['agent']}:{item['exp']['attack']}-{item['exp']['style']} "
                    f"{current_done}/{args.max_eval}"
                )
            print(f"[status] active={len(active)} queued={len(queue)} | " + " ; ".join(statuses))

        if queue or active:
            time.sleep(min(args.poll_seconds, 5))

    total_time = time.time() - start_time
    summary_path = run_dir / "summary.json"
    summary = {
        "args": vars(args),
        "total_configs": len(experiments),
        "skipped": skipped,
        "missing": missing,
        "finished": [
            {
                "desc": item["desc"],
                "tag": item["tag"],
                "status": item.get("status"),
                "returncode": item.get("returncode"),
                "elapsed": item.get("elapsed"),
                "done": item.get("done"),
                "result_path": item.get("result_path"),
                "stdout_log": item.get("stdout_log"),
                "stderr_log": item.get("stderr_log"),
            }
            for item in finished
        ],
        "failures": failures,
        "total_time": total_time,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 78)
    print(f"Finished: {len(finished)} | skipped: {len(skipped)} | missing: {len(missing)} | failures: {failures}")
    print(f"Total time: {total_time/60:.1f}m")
    print(f"Summary: {summary_path}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
