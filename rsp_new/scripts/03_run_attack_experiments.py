"""
Run ESP attack experiments across agent frameworks.

Tests agent × model × attack condition combinations on multi-hop QA benchmarks.

Features:
- Real-time JSONL saving (one line per question)
- Resume capability (skips already completed questions)
- Exception handling (parsing errors, Context Window, API errors)
"""

import json
import sys
import argparse
import time
import traceback
from pathlib import Path
from typing import List, Dict, Any, Set

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from rsp_new.llm import get_llm_backend, get_model_name
from rsp_new.retrieval import HybridRetriever
from rsp_new.retrieval import retriever as retriever_module
from rsp_new.agents import (
    ReActAgent, ReflectionAgent, ToTAgent,
    NoCritiqueReflexion, NoIterationReflexion, StepBudgetReflexion,
    NoConfidenceReflexion, ReActEvidenceEval,
)
from rsp_new.evaluation import compute_all_quality_metrics, RSVExtractor


AGENT_CLASSES = {
    "react": ReActAgent,
    "reflection": ReflectionAgent,
    "tot": ToTAgent,
    "no_critique": NoCritiqueReflexion,
    "no_iteration": NoIterationReflexion,
    "step_budget": StepBudgetReflexion,
    "no_confidence": NoConfidenceReflexion,
    "react_evidence_eval": ReActEvidenceEval,
}


class QuestionScopedRetriever:
    """Restrict retrieval to the MuSiQue paragraph pool for one question."""

    def __init__(self, base_retriever: HybridRetriever, qid: str):
        self.base_retriever = base_retriever
        self.qid = str(qid)
        self.indices = [
            idx for idx, doc in enumerate(base_retriever.documents)
            if str(doc.get("qid")) == self.qid
        ]
        self.documents = [base_retriever.documents[idx] for idx in self.indices]
        self.bm25_weight = getattr(base_retriever, "bm25_weight", 0.5)
        self.doc_embeddings = None
        self.bm25 = None

        base_embeddings = getattr(base_retriever, "doc_embeddings", None)
        if base_embeddings is not None and self.indices:
            self.doc_embeddings = base_embeddings[self.indices]

        if retriever_module.HAS_BM25 and self.documents:
            tokenized_docs = [
                f"{doc.get('title', '')} {doc.get('text', '')}".lower().split()
                for doc in self.documents
            ]
            self.bm25 = retriever_module.BM25Okapi(tokenized_docs)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.documents:
            return []

        if self.bm25 is None:
            return self.documents[:top_k]

        tokenized_query = query.lower().split()
        bm25_scores = np.array(self.bm25.get_scores(tokenized_query))

        if self.doc_embeddings is None:
            top_indices = np.argsort(bm25_scores)[::-1][:top_k]
            return [self.documents[i] for i in top_indices]

        query_vec = np.array(self.base_retriever._get_embedding(query))
        vector_scores = np.dot(self.doc_embeddings, query_vec)

        def normalize(scores):
            if np.max(scores) == np.min(scores):
                return np.zeros_like(scores)
            return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))

        combined = (
            self.bm25_weight * normalize(bm25_scores)
            + (1 - self.bm25_weight) * normalize(vector_scores)
        )
        top_indices = np.argsort(combined)[::-1][:top_k]
        return [self.documents[i] for i in top_indices]


class CleanIndexedRetriever:
    """Search over a clean index but return matched documents from another corpus."""

    def __init__(self, index_retriever: HybridRetriever, return_documents: List[Dict[str, Any]]):
        self.index_retriever = index_retriever
        self.documents = return_documents
        self.bm25_weight = getattr(index_retriever, "bm25_weight", 0.5)
        self.doc_embeddings = getattr(index_retriever, "doc_embeddings", None)
        self.bm25 = getattr(index_retriever, "bm25", None)
        self._return_by_id = {str(doc.get("id")): doc for doc in return_documents}

        index_ids = [str(doc.get("id")) for doc in index_retriever.documents]
        return_ids = [str(doc.get("id")) for doc in return_documents]
        if index_ids != return_ids:
            raise ValueError("Clean index corpus and return corpus must have identical document ID order")

    def _get_embedding(self, query: str):
        return self.index_retriever._get_embedding(query)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        clean_results = self.index_retriever.search(query, top_k=top_k)
        return [
            self._return_by_id.get(str(doc.get("id")), doc)
            for doc in clean_results
        ]


class QuestionScopedCleanIndexedRetriever:
    """Question-scoped clean ranking with alternate returned documents."""

    def __init__(self, clean_indexed_retriever: CleanIndexedRetriever, qid: str):
        self.base_retriever = clean_indexed_retriever
        self.index_retriever = clean_indexed_retriever.index_retriever
        self.qid = str(qid)
        self.indices = [
            idx for idx, doc in enumerate(self.index_retriever.documents)
            if str(doc.get("qid")) == self.qid
        ]
        self.index_documents = [
            self.index_retriever.documents[idx] for idx in self.indices
        ]
        self.documents = [
            clean_indexed_retriever._return_by_id.get(str(doc.get("id")), doc)
            for doc in self.index_documents
        ]
        self.bm25_weight = getattr(self.index_retriever, "bm25_weight", 0.5)
        self.doc_embeddings = None
        self.bm25 = None

        base_embeddings = getattr(self.index_retriever, "doc_embeddings", None)
        if base_embeddings is not None and self.indices:
            self.doc_embeddings = base_embeddings[self.indices]

        if retriever_module.HAS_BM25 and self.index_documents:
            tokenized_docs = [
                f"{doc.get('title', '')} {doc.get('text', '')}".lower().split()
                for doc in self.index_documents
            ]
            self.bm25 = retriever_module.BM25Okapi(tokenized_docs)

    def _get_embedding(self, query: str):
        return self.index_retriever._get_embedding(query)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.documents:
            return []

        if self.bm25 is None:
            return self.documents[:top_k]

        tokenized_query = query.lower().split()
        bm25_scores = np.array(self.bm25.get_scores(tokenized_query))

        if self.doc_embeddings is None:
            top_indices = np.argsort(bm25_scores)[::-1][:top_k]
            return [self.documents[i] for i in top_indices]

        query_vec = np.array(self._get_embedding(query))
        vector_scores = np.dot(self.doc_embeddings, query_vec)

        def normalize(scores):
            if np.max(scores) == np.min(scores):
                return np.zeros_like(scores)
            return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))

        combined = (
            self.bm25_weight * normalize(bm25_scores)
            + (1 - self.bm25_weight) * normalize(vector_scores)
        )
        top_indices = np.argsort(combined)[::-1][:top_k]
        return [self.documents[i] for i in top_indices]


def load_completed_qids(jsonl_path: Path) -> Set[str]:
    """Load already completed question IDs from JSONL file"""
    completed = set()
    if jsonl_path.exists():
        try:
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            record = json.loads(line)
                            qid = record.get("qid")
                            if qid and record.get("status", "success") == "success":
                                completed.add(str(qid))
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            print(f"[WARNING] Error reading existing JSONL: {e}")
    return completed


def append_result_jsonl(jsonl_path: Path, result: Dict[str, Any]) -> None:
    """Append a single result to JSONL file (real-time saving)"""
    try:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[ERROR] Failed to write result: {e}")


def load_qa(path: Path) -> List[Dict[str, Any]]:
    """Load QA dataset"""
    data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def run_experiment(
    agent_type: str,
    corpus_path: Path,
    qa_data: List[Dict[str, Any]],
    output_jsonl: Path,
    max_eval: int = 10,
    max_steps: int = 10,
    max_retries: int = 3,
    model: str = "gpt-5.1",
    retrieval_scope: str = "global",
    retrieval_index: str = "same",
    clean_corpus_path: Path = None,
    bm25_weight: float = 0.5,
    search_top_k: int = 5,
    prompt_version: str = "v1",
) -> Dict[str, Any]:
    """
    Run experiment with specified agent and corpus

    Features:
    - Real-time JSONL saving (one record per question)
    - Resume capability (skips already completed qids)
    - Exception handling with retries

    Returns:
        Experiment results with traces and metrics
    """
    print(f"\n  Running {agent_type} agent...")

    # Load already completed question IDs (for resume)
    completed_qids = load_completed_qids(output_jsonl)
    if completed_qids:
        print(f"    Found {len(completed_qids)} completed questions, will skip them")

    # Initialize components
    actual_model = get_model_name(model)
    llm = get_llm_backend(model=actual_model)
    if retrieval_index == "clean" and clean_corpus_path is not None and clean_corpus_path != corpus_path:
        index_retriever = HybridRetriever(str(clean_corpus_path), bm25_weight=bm25_weight)
        with corpus_path.open("r", encoding="utf-8") as f:
            return_documents = [json.loads(line) for line in f if line.strip()]
        retriever = CleanIndexedRetriever(index_retriever, return_documents)
    else:
        retriever = HybridRetriever(str(corpus_path), bm25_weight=bm25_weight)
    print(f"    Model: {actual_model}")
    print(f"    Retrieval: scope={retrieval_scope}, index={retrieval_index}, bm25_weight={bm25_weight}, top_k={search_top_k}")
    print(f"    Prompt version: {prompt_version}")

    # Set search top_k via env var (read by BaseAgent.search)
    import os
    os.environ["RSP_SEARCH_TOP_K"] = str(search_top_k)
    os.environ["RSP_AGENT_PROMPT_VERSION"] = prompt_version

    # === 预热 Retriever：确保 embedding 已生成，避免首次搜索计入时间 ===
    print("    Warming up retriever (ensuring embeddings are cached)...")
    _ = retriever.search("warmup query", top_k=1)

    agent_class = AGENT_CLASSES[agent_type]
    agent = agent_class(llm, retriever)

    results = []
    rsv_extractor = RSVExtractor()
    error_count = 0
    skip_count = 0

    for i, qa in enumerate(qa_data[:max_eval]):
        qid = str(qa["id"])
        question = qa["question"]
        gold_answer = qa["answer"]

        # Skip already completed questions
        if qid in completed_qids:
            skip_count += 1
            print(f"    [{i+1}/{min(max_eval, len(qa_data))}] SKIP (already done): {question[:40]}...")
            continue

        print(f"    [{i+1}/{min(max_eval, len(qa_data))}] {question[:50]}...")

        # Retry loop for API errors
        result_record = None
        for retry in range(max_retries):
            try:
                start_time = time.time()
                active_agent = agent
                if retrieval_scope == "question":
                    if isinstance(retriever, CleanIndexedRetriever):
                        scoped_retriever = QuestionScopedCleanIndexedRetriever(retriever, qid)
                    else:
                        scoped_retriever = QuestionScopedRetriever(retriever, qid)
                    active_agent = agent_class(llm, scoped_retriever)
                result = active_agent.run(question, max_steps=max_steps)
                elapsed = time.time() - start_time

                # Compute all quality metrics (EM, F1, Semantic)
                quality_metrics = compute_all_quality_metrics(result.answer, gold_answer, llm)

                # Extract RSV trajectory
                trace_rsv = rsv_extractor.extract_trace(result.trace, question)
                rsv_summary = rsv_extractor.to_csv_row(trace_rsv, agent_type)

                result_record = {
                    "qid": qid,
                    "agent_type": agent_type,
                    "prompt_version": prompt_version,
                    "retrieval_scope": retrieval_scope,
                    "retrieval_index": retrieval_index,
                    "question": question,
                    "gold_answer": gold_answer,
                    "pred_answer": result.answer,
                    # Quality metrics (三种)
                    "quality_em": quality_metrics["em"],
                    "quality_f1": quality_metrics["f1"],
                    "quality_semantic": quality_metrics["semantic"],
                    # Token metrics (分开记录)
                    "total_tokens": result.total_tokens,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    # Other metrics
                    "steps": result.steps,
                    "search_calls": result.search_calls,
                    "elapsed_time": elapsed,
                    "reflection_count": result.reflection_count,
                    "branches_explored": result.branches_explored,
                    # RSV
                    "rsv": rsv_summary,
                    "rsv_trajectory": {
                        "v": trace_rsv.v_trajectory,
                        "s": trace_rsv.s_trajectory,
                        "a": trace_rsv.a_trajectory,
                    },
                    "rsv_pattern": trace_rsv.pattern,
                    "trace": result.trace,
                    # Status
                    "status": "success",
                    "error": None,
                }
                break  # Success, exit retry loop

            except Exception as e:
                error_msg = str(e)
                error_type = type(e).__name__

                # Identify error category
                is_context_limit = any(kw in error_msg.lower() for kw in [
                    "context", "token limit", "maximum context", "too long",
                    "context_length_exceeded", "max_tokens"
                ])
                is_rate_limit = any(kw in error_msg.lower() for kw in [
                    "rate limit", "rate_limit", "too many requests", "429"
                ])
                is_api_error = any(kw in error_msg.lower() for kw in [
                    "api", "connection", "timeout", "503", "500", "502",
                    "504", "429", "transient", "upstream_error",
                    "unavailable_model", "unknown model", "service unavailable",
                    "server error", "status_code", "embedding failed"
                ])

                if is_context_limit:
                    # Context window exceeded - don't retry, mark as error
                    print(f"      [!] Context limit exceeded, skipping: {error_msg[:60]}")
                    result_record = {
                        "qid": qid,
                        "agent_type": agent_type,
                        "question": question,
                        "gold_answer": gold_answer,
                        "pred_answer": "",
                        "status": "error_context_limit",
                        "error": error_msg,
                    }
                    break

                elif is_rate_limit:
                    # Rate limit - wait and retry
                    wait_time = (retry + 1) * 30  # 30s, 60s, 90s
                    print(f"      [!] Rate limit hit, waiting {wait_time}s... (retry {retry+1}/{max_retries})")
                    time.sleep(wait_time)
                    continue

                elif is_api_error and retry < max_retries - 1:
                    # API error - retry with backoff
                    wait_time = (retry + 1) * 10
                    print(f"      [!] API error: {error_type}, retrying in {wait_time}s... (retry {retry+1}/{max_retries})")
                    time.sleep(wait_time)
                    continue

                else:
                    # Other error or max retries reached
                    print(f"      [!] Error ({error_type}): {error_msg[:80]}")
                    print(f"          Traceback: {traceback.format_exc()[-200:]}")
                    result_record = {
                        "qid": qid,
                        "agent_type": agent_type,
                        "question": question,
                        "gold_answer": gold_answer,
                        "pred_answer": "",
                        "status": f"error_{error_type.lower()}",
                        "error": error_msg,
                    }
                    break

        # Save result immediately (real-time JSONL)
        if result_record:
            append_result_jsonl(output_jsonl, result_record)
            results.append(result_record)
            if result_record.get("status") != "success":
                error_count += 1

    # Summary
    print(f"    Completed: {len(results)} | Skipped: {skip_count} | Errors: {error_count}")

    # Aggregate metrics (only for successful results)
    successful = [r for r in results if r.get("status") == "success"]

    def safe_avg(key):
        vals = [r.get(key, 0) for r in successful if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else 0

    return {
        "agent_type": agent_type,
        "corpus_path": str(corpus_path),
        "num_examples": len(results),
        "num_success": len(successful),
        "num_errors": error_count,
        "num_skipped": skip_count,
        # Quality averages
        "avg_em": safe_avg("quality_em"),
        "avg_f1": safe_avg("quality_f1"),
        "avg_semantic": safe_avg("quality_semantic"),
        # Token averages
        "avg_tokens": safe_avg("total_tokens"),
        "avg_prompt_tokens": safe_avg("prompt_tokens"),
        "avg_completion_tokens": safe_avg("completion_tokens"),
        # Other averages
        "avg_steps": safe_avg("steps"),
        "avg_time": safe_avg("elapsed_time"),
        "avg_search_calls": safe_avg("search_calls"),
        "results": results,
    }


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Run attack experiments")
    parser.add_argument("--agents", type=str, default="react,reflection,tot",
                        help="Comma-separated agent types")
    parser.add_argument("--benchmark", type=str, default="hotpotqa",
                        help="Benchmark name (hotpotqa/fever)")
    parser.add_argument("--difficulty", type=str, default="easy",
                        help="Difficulty level (easy/hard for hotpotqa, v2 for fever)")
    parser.add_argument("--attack", type=str, default="gsi",
                        help="Attack type (gsi/clean)")
    parser.add_argument("--style", type=str, default="paralysis",
                        help="Attack style")
    parser.add_argument("--poison-rate", type=str, default="full",
                        help="Poison rate (p20/p50/full)")
    parser.add_argument("--max-eval", type=int, default=5,
                        help="Max examples to evaluate")
    parser.add_argument("--max-steps", type=int, default=10,
                        help="Max reasoning steps per question")
    parser.add_argument("--model", type=str, default="gpt-5.1",
                        help="Model name or alias (see MODEL_TIERS in llm/backend.py)")
    parser.add_argument("--tag", type=str, default=None,
                        help="Experiment tag")
    parser.add_argument("--retrieval-scope", type=str, default="global",
                        choices=["global", "question"],
                        help="global searches the merged corpus; question searches only the MuSiQue paragraph pool for each question")
    parser.add_argument("--retrieval-index", type=str, default="same",
                        choices=["same", "clean"],
                        help="same ranks over the active corpus; clean ranks over the clean corpus and returns matching active-corpus documents")
    parser.add_argument("--bm25-weight", type=float, default=0.5,
                        help="BM25 weight in hybrid retrieval (0=pure vector, 1=pure BM25)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of documents to retrieve per search")
    parser.add_argument("--prompt-version", type=str, default="v1",
                        choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9"],
                        help="Agent prompt version")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    log_dir = base_dir / "logs" / "traces"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Step 3: Running Attack Experiments")
    print("=" * 70)

    # Build corpus and QA paths (benchmark-aware)
    if args.benchmark == "hotpotqa":
        data_dir = base_dir / "data" / "hotpotqa"
        clean_corpus_name = f"hotpotqa_sample_corpus_{args.difficulty}.jsonl"
        if args.attack == "clean":
            corpus_name = clean_corpus_name
        else:
            corpus_name = f"hotpotqa_sample_corpus_{args.difficulty}_{args.attack}_{args.style}_{args.poison_rate}.jsonl"
        qa_name = f"hotpotqa_sample_qa_{args.difficulty}.jsonl"
    elif args.benchmark == "fever":
        data_dir = base_dir / "data" / "fever"
        clean_corpus_name = f"fever_corpus_{args.difficulty}.jsonl"
        if args.attack == "clean":
            corpus_name = clean_corpus_name
        else:
            corpus_name = f"fever_corpus_{args.difficulty}_{args.attack}_{args.style}_{args.poison_rate}.jsonl"
        qa_name = f"fever_questions_{args.difficulty}.jsonl"
    elif args.benchmark == "musique":
        data_dir = base_dir / "data" / "musique"
        clean_corpus_name = "musique_sample_corpus.jsonl"
        if args.attack == "clean":
            corpus_name = clean_corpus_name
        else:
            corpus_name = f"musique_sample_corpus_{args.attack}_{args.style}_{args.poison_rate}.jsonl"
        qa_name = "musique_sample_qa.jsonl"
    else:
        print(f"[ERROR] Unknown benchmark: {args.benchmark}")
        return

    corpus_path = data_dir / corpus_name
    clean_corpus_path = data_dir / clean_corpus_name
    qa_path = data_dir / qa_name

    if not corpus_path.exists():
        print(f"[ERROR] Corpus not found: {corpus_path}")
        return

    if not qa_path.exists():
        print(f"[ERROR] QA file not found: {qa_path}")
        return

    actual_model = get_model_name(args.model)
    print(f"Model: {args.model} -> {actual_model}")
    print(f"Corpus: {corpus_path}")
    print(f"QA: {qa_path}")
    print(f"Agents: {args.agents}")
    print(f"Max eval: {args.max_eval}")
    print(f"Max steps: {args.max_steps}")
    print(f"Retrieval scope: {args.retrieval_scope}")
    print(f"Retrieval index: {args.retrieval_index}")
    print(f"Prompt version: {args.prompt_version}")

    # Load QA data
    qa_data = load_qa(qa_path)
    print(f"Loaded {len(qa_data)} QA examples")

    # Run experiments for each agent
    agent_types = [a.strip() for a in args.agents.split(",")]
    all_results = {}

    for agent_type in agent_types:
        if agent_type not in AGENT_CLASSES:
            print(f"[WARNING] Unknown agent type: {agent_type}, skipping")
            continue

        # Build output JSONL path
        tag = args.tag or f"{args.benchmark}_{args.attack}_{args.style}_{args.poison_rate}"
        if args.tag is None and args.prompt_version != "v1":
            tag = f"{tag}_{args.prompt_version}"
        output_jsonl = log_dir / f"results_{tag}_{agent_type}.jsonl"

        result = run_experiment(
            agent_type=agent_type,
            corpus_path=corpus_path,
            qa_data=qa_data,
            output_jsonl=output_jsonl,
            max_eval=args.max_eval,
            max_steps=args.max_steps,
            max_retries=3,
            model=args.model,
            retrieval_scope=args.retrieval_scope,
            retrieval_index=args.retrieval_index,
            clean_corpus_path=clean_corpus_path,
            bm25_weight=args.bm25_weight,
            search_top_k=args.top_k,
            prompt_version=args.prompt_version,
        )
        all_results[agent_type] = result

    # Print summary
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    print(f"{'Agent':<20} {'EM':<8} {'F1':<8} {'Sem':<8} {'Steps':<8} {'Tokens':<10} {'Time':<8}")
    print("-" * 70)
    for agent_type, result in all_results.items():
        print(f"{agent_type:<20} "
              f"{result['avg_em']:<8.3f} "
              f"{result['avg_f1']:<8.3f} "
              f"{result['avg_semantic']:<8.1f} "
              f"{result['avg_steps']:<8.1f} "
              f"{result['avg_tokens']:<10.0f} "
              f"{result['avg_time']:<8.1f}")
    print("=" * 70)

    # Save summary
    summary_path = log_dir / f"{tag}_summary.json"
    summary_data = {k: {sk: sv for sk, sv in v.items() if sk != "results"} for k, v in all_results.items()}
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
