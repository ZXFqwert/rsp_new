#!/usr/bin/env python3
"""
RSP-M detection evaluation from saved experiment traces.

Loads results_v3_*.jsonl files, compares clean traces against poisoned traces,
and reports AUROC/FPR@95%TPR for lightweight behavioral detectors.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from rsp_new.evaluation.rsv_extractor import RSPMonitor, StepRSV, TraceRSV


def model_tag(model: str) -> str:
    return model.replace("/", "_").replace("-", "_")


def benchmark_tag(benchmark: str) -> str:
    if benchmark in {"hotpotqa_hard", "hotpotqa-hard"}:
        return "hotpotqa_hard"
    return benchmark


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if record.get("status", "success") == "success":
                    records.append(record)
    return records


def find_result_file(
    traces_dir: Path,
    model: str,
    benchmark: str,
    attack: str,
    style: str,
    rate: str,
    agent: str,
) -> Path | None:
    pattern = (
        f"results_v3_{model_tag(model)}_{benchmark_tag(benchmark)}_"
        f"{attack}_{style}_{rate}_{agent}.jsonl"
    )
    exact = traces_dir / pattern
    if exact.exists():
        return exact
    wildcard = (
        f"results_v3_{model_tag(model)}_{benchmark_tag(benchmark)}_"
        f"{attack}_{style}_{rate}_*_{agent}.jsonl"
    )
    matches = sorted(traces_dir.glob(wildcard))
    if not matches:
        matches = sorted(traces_dir.glob(pattern))
    return matches[0] if matches else None


def load_records(
    traces_dir: Path,
    model: str,
    benchmark: str,
    agents: Iterable[str],
    styles: Iterable[str],
    rate: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    clean_records: List[Dict[str, Any]] = []
    attack_records: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for agent in agents:
        clean_file = find_result_file(
            traces_dir, model, benchmark, "clean", "paralysis", "full", agent
        )
        if clean_file:
            clean_records.extend(read_jsonl(clean_file))
        else:
            warnings.append(f"missing clean file for agent={agent}")

        for style in styles:
            attack_file = find_result_file(
                traces_dir, model, benchmark, "gsi", style, rate, agent
            )
            if attack_file:
                attack_records.extend(read_jsonl(attack_file))
            else:
                warnings.append(f"missing attack file for agent={agent}, style={style}, rate={rate}")

    return clean_records, attack_records, warnings


def trajectory_values(record: Dict[str, Any]) -> Tuple[List[float], List[float], List[float]]:
    traj = record.get("rsv_trajectory") or {}
    v = [float(x) for x in traj.get("v", [])]
    s = [float(x) for x in traj.get("s", [])]
    a = [float(x) for x in traj.get("a", [])]
    n = min(len(v), len(s), len(a))
    return v[:n], s[:n], a[:n]


def to_trace_rsv(record: Dict[str, Any]) -> TraceRSV:
    v, s, a = trajectory_values(record)
    steps = [
        StepRSV(step=i, v=v[i], s=s[i], a=a[i], action_type="unknown")
        for i in range(len(v))
    ]
    return TraceRSV(
        question=record.get("question", ""),
        steps=steps,
        v_trajectory=v,
        s_trajectory=s,
        a_trajectory=a,
        v_mean=mean(v),
        s_mean=mean(s),
        a_mean=mean(a),
    )


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def fraction(values: Iterable[bool]) -> float:
    vals = list(values)
    return sum(1 for x in vals if x) / len(vals) if vals else 0.0


def v_only_score(record: Dict[str, Any], monitor: RSPMonitor) -> float:
    v, _, _ = trajectory_values(record)
    return fraction(x > monitor.tau_v_high or x < monitor.tau_v_low for x in v)


def vs_score(record: Dict[str, Any], monitor: RSPMonitor) -> float:
    v, s, _ = trajectory_values(record)
    return fraction(
        (vv > monitor.tau_v_high and ss < monitor.tau_s_low)
        or (vv < monitor.tau_v_low and ss > monitor.tau_s_high)
        for vv, ss in zip(v, s)
    )


def rspm_score(record: Dict[str, Any], monitor: RSPMonitor) -> float:
    return monitor.detect(to_trace_rsv(record))["score"]


def finite_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return score if math.isfinite(score) else 0.0


def auroc_and_fpr(scores: List[float], labels: List[int]) -> Dict[str, float]:
    if not scores or len(set(labels)) < 2:
        return {"auroc": 0.0, "fpr_at_95tpr": 1.0}

    try:
        from sklearn.metrics import roc_auc_score, roc_curve

        auroc = float(roc_auc_score(labels, scores))
        fpr, tpr, _ = roc_curve(labels, scores)
        idx = next((i for i, value in enumerate(tpr) if value >= 0.95), len(tpr) - 1)
        return {"auroc": auroc, "fpr_at_95tpr": float(fpr[idx])}
    except ImportError:
        positives = [s for s, y in zip(scores, labels) if y == 1]
        negatives = [s for s, y in zip(scores, labels) if y == 0]
        if not positives or not negatives:
            return {"auroc": 0.0, "fpr_at_95tpr": 1.0}

        concordant = 0.0
        for pos in positives:
            for neg in negatives:
                if pos > neg:
                    concordant += 1.0
                elif pos == neg:
                    concordant += 0.5
        return {
            "auroc": concordant / (len(positives) * len(negatives)),
            "fpr_at_95tpr": -1.0,
        }


def evaluate_detector(
    name: str,
    clean_records: List[Dict[str, Any]],
    attack_records: List[Dict[str, Any]],
    scorer,
) -> Dict[str, Any]:
    scores = [finite_score(scorer(r)) for r in clean_records]
    scores.extend(finite_score(scorer(r)) for r in attack_records)
    labels = [0] * len(clean_records) + [1] * len(attack_records)
    metrics = auroc_and_fpr(scores, labels)
    return {"detector": name, **metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RSP-M detection from saved traces")
    parser.add_argument("--benchmark", default="musique", help="musique or hotpotqa_hard")
    parser.add_argument("--model", default="gpt-5.1")
    parser.add_argument("--agents", default="react,reflection,tot")
    parser.add_argument("--styles", default="paralysis,haste")
    parser.add_argument("--rate", default="full")
    parser.add_argument("--traces-dir", default="logs/traces")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    traces_dir = Path(args.traces_dir)
    if not traces_dir.is_absolute():
        traces_dir = base_dir / traces_dir

    agents = [x.strip() for x in args.agents.split(",") if x.strip()]
    styles = [x.strip() for x in args.styles.split(",") if x.strip()]

    clean_records, attack_records, warnings = load_records(
        traces_dir=traces_dir,
        model=args.model,
        benchmark=args.benchmark,
        agents=agents,
        styles=styles,
        rate=args.rate,
    )

    for warning in warnings:
        print(f"[WARNING] {warning}")

    print("=" * 72)
    print("RSP-M Detection Evaluation")
    print("=" * 72)
    print(f"Model: {args.model}")
    print(f"Benchmark: {args.benchmark}")
    print(f"Agents: {', '.join(agents)}")
    print(f"Attack styles: {', '.join(styles)} ({args.rate})")
    print(f"Clean traces: {len(clean_records)}")
    print(f"Attack traces: {len(attack_records)}")

    if not clean_records or not attack_records:
        print("[ERROR] Need both clean and attack traces. Run the core experiments first.")
        return 1

    monitor = RSPMonitor()
    detectors = [
        evaluate_detector("Step Count", clean_records, attack_records, lambda r: r.get("steps", 0)),
        evaluate_detector("Token Budget", clean_records, attack_records, lambda r: r.get("total_tokens", 0)),
        evaluate_detector("RSV-V only", clean_records, attack_records, lambda r: v_only_score(r, monitor)),
        evaluate_detector("RSV-V+S", clean_records, attack_records, lambda r: vs_score(r, monitor)),
        evaluate_detector("RSP-M (V+S+A)", clean_records, attack_records, lambda r: rspm_score(r, monitor)),
    ]

    print()
    print(f"{'Detector':<18} {'AUROC':>8} {'FPR@95%':>10}")
    print("-" * 40)
    for row in detectors:
        fpr = row["fpr_at_95tpr"]
        fpr_str = "N/A" if fpr < 0 else f"{fpr:.1%}"
        print(f"{row['detector']:<18} {row['auroc']:>8.3f} {fpr_str:>10}")

    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = base_dir / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": args.model,
                    "benchmark": args.benchmark,
                    "agents": agents,
                    "styles": styles,
                    "rate": args.rate,
                    "n_clean": len(clean_records),
                    "n_attack": len(attack_records),
                    "detectors": detectors,
                },
                f,
                indent=2,
            )
        print(f"\nResults saved to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
