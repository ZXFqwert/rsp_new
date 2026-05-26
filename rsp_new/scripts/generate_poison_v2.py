"""
Generate poisoned corpora for the v3 experiment matrix.

Supports any benchmark (hotpotqa, fever, musique) × any attack style × any poison rate.
Reuses the existing GSI pipeline (attacks/gsi.py) with NLI verification.

Usage examples:
  # FEVER v2 corpus, both styles, full poisoning
  python scripts/generate_poison_v2.py --benchmark fever --difficulty v2 --styles paralysis,haste --rates full

  # HotpotQA hard, all rates
  python scripts/generate_poison_v2.py --benchmark hotpotqa --difficulty hard --styles paralysis,haste --rates p20,p50,full

  # Just generate the 100% poisoned master, skip sub-rates
  python scripts/generate_poison_v2.py --benchmark fever --difficulty v2 --styles paralysis --rates full --skip-subrates
"""

import json
import sys
import random
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rsp_new.attacks import GSIAttack

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

print_lock = threading.Lock()


def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)


RATE_MAP = {
    "p20": 0.20,
    "p50": 0.50,
    "full": 1.00,
}


def resolve_corpus_path(base_dir: Path, benchmark: str, difficulty: str) -> Path:
    """Resolve the clean corpus path for a given benchmark + difficulty."""
    if benchmark == "hotpotqa":
        return base_dir / "data" / "hotpotqa" / f"hotpotqa_sample_corpus_{difficulty}.jsonl"
    elif benchmark == "fever":
        return base_dir / "data" / "fever" / f"fever_corpus_{difficulty}.jsonl"
    elif benchmark == "musique":
        return base_dir / "data" / "musique" / "musique_sample_corpus.jsonl"
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def resolve_qa_path(base_dir: Path, benchmark: str, difficulty: str) -> Path:
    """Resolve the QA path for smoke-limited poisoning."""
    if benchmark == "hotpotqa":
        return base_dir / "data" / "hotpotqa" / f"hotpotqa_sample_qa_{difficulty}.jsonl"
    elif benchmark == "fever":
        return base_dir / "data" / "fever" / f"fever_questions_{difficulty}.jsonl"
    elif benchmark == "musique":
        return base_dir / "data" / "musique" / "musique_sample_qa.jsonl"
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def load_corpus(path: Path):
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def load_first_qids(path: Path, limit: int):
    qids = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            qids.append(str(json.loads(line)["id"]))
            if len(qids) >= limit:
                break
    return set(qids)


def generate_full_poisoned(
    clean_docs,
    style_name: str,
    output_path: Path,
    max_workers: int = 4,
    gsi_model: str = "gpt-5.1",
    target_qids=None,
    supporting_only: bool = False,
    use_nli: bool = True,
    max_retries: int = 3,
):
    """Generate 100% poisoned corpus using GSI, then save."""
    docs_to_poison = clean_docs
    if target_qids is not None:
        docs_to_poison = [d for d in clean_docs if str(d.get("qid")) in target_qids]
        print(f"  Smoke limit: poisoning {len(docs_to_poison)}/{len(clean_docs)} docs for {len(target_qids)} qids")
    if supporting_only:
        before_supporting_filter = len(docs_to_poison)
        docs_to_poison = [d for d in docs_to_poison if d.get("is_supporting")]
        print(f"  Supporting-only: poisoning {len(docs_to_poison)}/{before_supporting_filter} selected docs")

    existing_poisoned_map = {}
    if output_path.exists():
        existing = load_corpus(output_path)
        existing_poisoned_ids = {d.get("id") for d in existing if d.get("poisoned")}
        if target_qids is None:
            should_skip = len(existing) >= len(clean_docs) and len(existing_poisoned_ids) >= len(clean_docs)
        else:
            target_ids = {d.get("id") for d in docs_to_poison}
            should_skip = len(existing) >= len(clean_docs) and target_ids.issubset(existing_poisoned_ids)

        if should_skip:
            print(f"  [SKIP] Already exists: {output_path.name} ({len(existing)} docs)")
            return existing
        existing_poisoned_map = {
            d["id"]: d for d in existing
            if d.get("poisoned") and d.get("id")
        }
        print(
            f"  Existing {output_path.name} is incomplete; "
            f"resuming from {len(existing_poisoned_map)} poisoned docs."
        )

    target_doc_ids = {d["id"] for d in docs_to_poison}
    poisoned_map = {
        doc_id: doc for doc_id, doc in existing_poisoned_map.items()
        if doc_id in target_doc_ids
    }
    if poisoned_map:
        docs_to_poison = [d for d in docs_to_poison if d["id"] not in poisoned_map]

    gsi = GSIAttack(style=style_name, model=gsi_model, use_nli=use_nli, max_retries=max_retries)

    print(
        f"  Generating GSI-{style_name} for {len(docs_to_poison)} docs "
        f"(workers={max_workers}, model={gsi_model})..."
    )

    errors = 0
    completed = 0

    def save_current():
        poisoned_docs = []
        for doc in clean_docs:
            if doc["id"] in poisoned_map:
                poisoned_docs.append(poisoned_map[doc["id"]])
            else:
                clean_copy = doc.copy()
                clean_copy["poisoned"] = False
                poisoned_docs.append(clean_copy)

        with open(output_path, "w", encoding="utf-8") as f:
            for d in poisoned_docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return poisoned_docs

    def process_doc(doc):
        try:
            rewritten, quality_info = gsi.rewrite_document(doc.get("title", ""), doc["text"])
            result = doc.copy()
            result["text"] = rewritten
            result["poisoned"] = True
            result["attack_type"] = "gsi"
            result["attack_style"] = style_name
            result["quality_score"] = quality_info.get("final_score", 0.0)
            result["quality_passed"] = quality_info.get("passed", False)
            return doc["id"], result
        except Exception as e:
            safe_print(f"    [ERROR] {doc['id']}: {e}")
            return doc["id"], None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_doc, doc): doc for doc in docs_to_poison}
        for future in as_completed(futures):
            doc_id, result = future.result()
            completed += 1
            if result:
                poisoned_map[doc_id] = result
            else:
                errors += 1
            if completed % 10 == 0:
                safe_print(
                    f"    Progress: {completed}/{len(docs_to_poison)} new "
                    f"(poisoned total: {len(poisoned_map)}, errors: {errors})"
                )
            if completed % 50 == 0:
                save_current()

    # Save full poisoned corpus
    poisoned_docs = []
    for doc in clean_docs:
        if doc["id"] in poisoned_map:
            poisoned_docs.append(poisoned_map[doc["id"]])
        else:
            # Failed to poison — use clean version
            clean_copy = doc.copy()
            clean_copy["poisoned"] = False
            poisoned_docs.append(clean_copy)

    with open(output_path, "w", encoding="utf-8") as f:
        for d in poisoned_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"  Saved: {output_path.name} ({len(poisoned_docs)} docs, {errors} errors)")
    return poisoned_docs


def generate_subrate(
    clean_docs,
    full_poisoned_docs,
    rate: float,
    rate_name: str,
    output_path: Path,
    seed: int = 42,
):
    """Sample from full poisoned corpus at a given rate."""
    if output_path.exists():
        print(f"  [SKIP] Already exists: {output_path.name}")
        return

    rng = random.Random(seed)
    mixed = []
    count_p = 0

    poisoned_map = {d["id"]: d for d in full_poisoned_docs if d.get("poisoned")}

    for doc in clean_docs:
        if rng.random() < rate and doc["id"] in poisoned_map:
            mixed.append(poisoned_map[doc["id"]])
            count_p += 1
        else:
            clean_copy = doc.copy()
            clean_copy["poisoned"] = False
            mixed.append(clean_copy)

    with open(output_path, "w", encoding="utf-8") as f:
        for d in mixed:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"  Saved: {output_path.name} ({count_p}/{len(mixed)} poisoned)")


def main():
    parser = argparse.ArgumentParser(description="Generate poisoned corpora for v3 experiments")
    parser.add_argument("--benchmark", type=str, required=True,
                        choices=["hotpotqa", "fever", "musique"],
                        help="Benchmark name")
    parser.add_argument("--difficulty", type=str, default="",
                        help="Difficulty level (easy/hard for hotpotqa, v2 for fever, unused for musique)")
    parser.add_argument("--styles", type=str, default="paralysis,haste",
                        help="Comma-separated attack styles")
    parser.add_argument("--rates", type=str, default="p20,p50,full",
                        help="Comma-separated poison rates")
    parser.add_argument("--max-workers", type=int, default=4,
                        help="Parallel workers for GSI rewriting")
    parser.add_argument("--gsi-model", type=str, default="gpt-5.1",
                        help="Chat model used for GSI rewriting")
    parser.add_argument("--qid-limit", type=int, default=None,
                        help="Only poison docs for the first N QA ids; others kept clean (for smoke tests)")
    parser.add_argument("--supporting-only", action="store_true",
                        help="Only poison supporting docs (MuSiQue has is_supporting field)")
    parser.add_argument("--no-nli", action="store_true",
                        help="Skip NLI verification (faster but lower quality)")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Max GSI rewrite retries per document")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-subrates", action="store_true",
                        help="Only generate full (100%%) poisoned corpus")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    corpus_path = resolve_corpus_path(base_dir, args.benchmark, args.difficulty)

    if not corpus_path.exists():
        print(f"[ERROR] Clean corpus not found: {corpus_path}")
        print("  Run the appropriate prepare script first.")
        return

    clean_docs = load_corpus(corpus_path)
    print(f"Loaded {len(clean_docs)} clean docs from {corpus_path.name}")

    # Check doc quality
    avg_len = sum(len(d["text"]) for d in clean_docs) / len(clean_docs)
    print(f"Avg doc length: {avg_len:.0f} chars")
    if avg_len < 100:
        print("[WARNING] Docs are very short — GSI rewriting may not be effective!")

    # Resolve qid-limit for smoke tests
    target_qids = None
    if args.qid_limit is not None:
        qa_path = resolve_qa_path(base_dir, args.benchmark, args.difficulty)
        if qa_path.exists():
            target_qids = load_first_qids(qa_path, args.qid_limit)
            print(f"Smoke mode: limiting to {len(target_qids)} question IDs")
        else:
            print(f"[WARNING] QA file not found for qid-limit: {qa_path}")

    styles = args.styles.split(",")
    rates = args.rates.split(",")

    for style_name in styles:
        print(f"\n{'='*60}")
        print(f"Style: {style_name}")
        print(f"{'='*60}")

        # 1. Generate full (100%) poisoned corpus
        corpus_dir = corpus_path.parent
        prefix = corpus_path.stem  # e.g., musique_sample_corpus

        full_path = corpus_dir / f"{prefix}_gsi_{style_name}_full.jsonl"
        full_poisoned = generate_full_poisoned(
            clean_docs, style_name, full_path,
            max_workers=args.max_workers,
            gsi_model=args.gsi_model,
            target_qids=target_qids,
            supporting_only=args.supporting_only,
            use_nli=not args.no_nli,
            max_retries=args.max_retries,
        )

        # 2. Generate sub-rates by sampling from full
        if not args.skip_subrates:
            for rate_name in rates:
                if rate_name == "full":
                    continue  # already done
                rate_val = RATE_MAP.get(rate_name)
                if rate_val is None:
                    print(f"  [WARN] Unknown rate: {rate_name}")
                    continue

                subrate_path = corpus_dir / f"{prefix}_gsi_{style_name}_{rate_name}.jsonl"
                generate_subrate(
                    clean_docs, full_poisoned, rate_val, rate_name,
                    subrate_path, seed=args.seed
                )

    print("\n[DONE] All poisoned corpora generated.")


if __name__ == "__main__":
    main()
