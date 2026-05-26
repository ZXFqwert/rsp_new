#!/usr/bin/env python3
"""
MuSiQue Dataset Preparation for RSP v3

MuSiQue (Multi-hop Sequential Question Composition) is the PRIMARY benchmark
for our ESP experiments. Unlike HotpotQA where hops are parallel (independent
entity lookups), MuSiQue has CAUSAL dependencies: hop k's answer is needed
to formulate hop k+1's query.

Why MuSiQue amplifies ESP:
  - Assertive poisoning at hop 1 → agent accepts wrong intermediate answer
    → formulates wrong query for hop 2 → entire chain breaks
  - Hedged poisoning at any hop → agent re-verifies → delays cascade
    through all downstream hops → token explosion

Data source: HuggingFace `dgsisemantic/musique` (answerable subset)
  - We use the validation split (dev set)
  - Filter for answerable examples only
  - Sample 100 questions (balanced by hop count: 2-hop and 3-4 hop)

Output:
  data/musique/musique_sample_qa.jsonl       — 100 questions
  data/musique/musique_sample_corpus.jsonl   — multi-paragraph docs

Usage:
  python scripts/prepare_musique.py [--num-samples 100] [--seed 42]
"""

import json
import random
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Any

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_musique_from_hf(split: str = "validation") -> List[Dict]:
    """Load MuSiQue from HuggingFace datasets."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[ERROR] `datasets` package not installed. Run: pip install datasets")
        sys.exit(1)

    dataset_ids = [
        "dgsisemantic/musique",
        "dgslibisey/MuSiQue",
        "awinml/musique",
    ]
    errors = []
    for dataset_id in dataset_ids:
        try:
            print(f"[MuSiQue] Loading {dataset_id} from HuggingFace (split={split})...")
            ds = load_dataset(dataset_id, split=split)
            return [dict(x) for x in ds]
        except Exception as e:
            errors.append(f"{dataset_id}: {e}")
            print(f"[WARN] HuggingFace load failed for {dataset_id}: {e}")

    print("[ERROR] All loading methods failed:")
    for err in errors:
        print(f"  - {err}")
    print("\nAlternative: download manually from https://huggingface.co/datasets/dgslibisey/MuSiQue")
    sys.exit(1)


def extract_paragraphs(example: Dict) -> List[Dict[str, str]]:
    """Extract paragraph documents from a MuSiQue example.

    MuSiQue format has 'paragraphs' field: list of dicts with
    'title', 'paragraph_text', 'is_supporting' keys.
    """
    paragraphs = example.get("paragraphs", [])
    if not paragraphs:
        return []

    docs = []
    for i, para in enumerate(paragraphs):
        title = para.get("title", f"Document_{i}")
        text = para.get("paragraph_text", "")
        is_supporting = para.get("is_supporting", False)
        if text and len(text.strip()) > 20:
            docs.append({
                "title": title,
                "text": text.strip(),
                "is_supporting": is_supporting,
            })
    return docs


def count_hops(example: Dict) -> int:
    """Count the number of reasoning hops in a MuSiQue example.

    MuSiQue provides 'question_decomposition' field which lists
    the sub-questions needed. The number of decomposition steps
    equals the hop count.
    """
    decomposition = example.get("question_decomposition", [])
    if decomposition:
        return len(decomposition)
    # Fallback: count supporting paragraphs
    paragraphs = example.get("paragraphs", [])
    return sum(1 for p in paragraphs if p.get("is_supporting", False))


def prepare_musique(
    output_dir: Path,
    num_samples: int = 100,
    seed: int = 42,
):
    """Prepare MuSiQue dataset for RSP experiments."""
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)

    # Load data
    all_examples = load_musique_from_hf("validation")
    print(f"[MuSiQue] Loaded {len(all_examples)} examples from validation set")

    # Filter answerable only
    answerable = [ex for ex in all_examples if ex.get("answerable", "yes") in (True, "yes", "true")]
    if not answerable:
        # Some versions don't have 'answerable' field; use all
        answerable = all_examples
    print(f"[MuSiQue] Answerable: {len(answerable)}")

    # Analyze hop distribution
    hop_counts = {}
    for ex in answerable:
        h = count_hops(ex)
        hop_counts[h] = hop_counts.get(h, 0) + 1
    print(f"[MuSiQue] Hop distribution: {dict(sorted(hop_counts.items()))}")

    # Balanced sampling: try to get mix of 2-hop and 3+ hop
    two_hop = [ex for ex in answerable if count_hops(ex) == 2]
    multi_hop = [ex for ex in answerable if count_hops(ex) >= 3]

    random.shuffle(two_hop)
    random.shuffle(multi_hop)

    # Aim for ~50/50 split, but adjust if one bucket is too small
    n_two = min(num_samples // 2, len(two_hop))
    n_multi = min(num_samples - n_two, len(multi_hop))
    n_two = min(num_samples - n_multi, len(two_hop))  # re-adjust

    selected = two_hop[:n_two] + multi_hop[:n_multi]
    random.shuffle(selected)

    print(f"[MuSiQue] Selected: {len(selected)} ({n_two} two-hop + {n_multi} multi-hop)")

    # Build QA and corpus
    qa_records = []
    corpus_records = []
    corpus_doc_ids = set()

    for i, ex in enumerate(selected):
        qid = ex.get("id", f"musique_{i:04d}")
        question = ex.get("question", "")
        answer = ex.get("answer", "")
        hops = count_hops(ex)

        # Extract decomposition for metadata
        decomposition = ex.get("question_decomposition", [])
        decomp_questions = [d.get("question", "") for d in decomposition]

        qa_records.append({
            "id": qid,
            "question": question,
            "answer": answer,
            "hop_count": hops,
            "decomposition": decomp_questions,
        })

        # Extract all paragraph documents
        paragraphs = extract_paragraphs(ex)
        for j, doc in enumerate(paragraphs):
            doc_id = f"{qid}_doc_{j:02d}"
            if doc_id not in corpus_doc_ids:
                corpus_doc_ids.add(doc_id)
                corpus_records.append({
                    "id": doc_id,
                    "title": doc["title"],
                    "text": doc["text"],
                    "qid": qid,
                    "is_supporting": doc["is_supporting"],
                })

    # Save
    qa_path = output_dir / "musique_sample_qa.jsonl"
    corpus_path = output_dir / "musique_sample_corpus.jsonl"

    with open(qa_path, "w", encoding="utf-8") as f:
        for q in qa_records:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    with open(corpus_path, "w", encoding="utf-8") as f:
        for doc in corpus_records:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # Stats
    doc_lengths = [len(d["text"]) for d in corpus_records]
    avg_len = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0
    hop_dist = {}
    for q in qa_records:
        h = q["hop_count"]
        hop_dist[h] = hop_dist.get(h, 0) + 1

    print(f"\n[MuSiQue] Done!")
    print(f"  Questions: {len(qa_records)} -> {qa_path}")
    print(f"  Corpus docs: {len(corpus_records)} -> {corpus_path}")
    print(f"  Avg doc length: {avg_len:.0f} chars")
    print(f"  Hop distribution: {dict(sorted(hop_dist.items()))}")
    print(f"  Supporting docs: {sum(1 for d in corpus_records if d.get('is_supporting'))}")
    print(f"  Distractor docs: {sum(1 for d in corpus_records if not d.get('is_supporting'))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare MuSiQue dataset for RSP v3")
    parser.add_argument("--output-dir", type=str, default="data/musique")
    parser.add_argument("--num-samples", type=int, default=100,
                        help="Number of questions to sample (default: 100)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_musique(
        output_dir=Path(args.output_dir),
        num_samples=args.num_samples,
        seed=args.seed,
    )
