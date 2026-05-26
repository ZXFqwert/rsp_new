"""
Rebuild an embedding cache by reusing clean embeddings for unchanged docs.

This is useful for GSI corpora: most metadata and document order stay aligned
with the clean corpus, so only rewritten documents need fresh embeddings.
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rsp_new.retrieval.retriever import DEFAULT_HEADERS, _load_project_env


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_transient_embedding_error(error: Exception) -> bool:
    msg = str(error).lower()
    code = getattr(error, "status_code", None)
    markers = [
        "503", "502", "500", "504", "429",
        "rate limit", "timeout", "timed out", "connection",
        "service unavailable", "server error", "upstream_error",
        "unavailable_model", "unknown model",
    ]
    return code in {408, 409, 429, 500, 502, 503, 504} or any(marker in msg for marker in markers)


def main():
    parser = argparse.ArgumentParser(description="Rebuild changed document embeddings")
    parser.add_argument("--clean-corpus", required=True, type=Path)
    parser.add_argument("--target-corpus", required=True, type=Path)
    parser.add_argument("--clean-embeddings", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    _load_project_env()

    clean_path = args.clean_corpus
    target_path = args.target_corpus
    clean_npy = args.clean_embeddings or clean_path.with_suffix(".npy")
    output_path = args.output or target_path.with_suffix(".npy")
    partial_path = output_path.with_name(f"{output_path.stem}.partial.npy")
    progress_path = output_path.with_name(f"{output_path.stem}.partial.json")

    clean_docs = load_jsonl(clean_path)
    target_docs = load_jsonl(target_path)
    clean_emb = np.load(clean_npy)

    if len(clean_docs) != len(target_docs):
        raise SystemExit(f"doc length mismatch: clean={len(clean_docs)} target={len(target_docs)}")
    if len(clean_emb) != len(clean_docs):
        raise SystemExit(f"embedding length mismatch: emb={len(clean_emb)} docs={len(clean_docs)}")

    changed = []
    for idx, (clean_doc, target_doc) in enumerate(zip(clean_docs, target_docs)):
        if clean_doc.get("id") != target_doc.get("id"):
            raise SystemExit(f"id mismatch at {idx}: {clean_doc.get('id')} vs {target_doc.get('id')}")
        if (
            clean_doc.get("title", "") != target_doc.get("title", "")
            or clean_doc.get("text", "") != target_doc.get("text", "")
        ):
            changed.append(idx)

    print(f"Changed docs: {len(changed)}/{len(clean_docs)}", flush=True)

    embeddings = clean_emb.copy()
    done = 0
    completed_starts = set()
    if partial_path.exists() and progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if progress.get("target_corpus") == str(target_path) and progress.get("changed_count") == len(changed):
                embeddings = np.load(partial_path)
                done = int(progress.get("done", 0))
                completed_starts = set(progress.get("completed_starts", []))
                if not completed_starts and done:
                    completed_starts = set(range(0, done, args.batch_size))
                print(f"Resuming partial embeddings: {done}/{len(changed)} changed docs", flush=True)
        except Exception as exc:
            print(f"[WARN] Ignoring partial cache: {exc}", flush=True)
            done = 0

    if changed and done < len(changed):
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        max_attempts = args.max_attempts or int(os.getenv("OPENAI_EMBEDDING_MAX_ATTEMPTS", "8"))

        def embed_batch(start, idxs):
            worker_client = OpenAI(
                api_key=os.getenv("OPENAI_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_EMBEDDING_API_BASE") or os.getenv("OPENAI_API_BASE"),
                default_headers=DEFAULT_HEADERS,
                timeout=args.timeout,
            )
            texts = [
                f"{target_docs[i].get('title', '')}: {target_docs[i].get('text', '')}".replace("\n", " ")
                for i in idxs
            ]
            last_error = None
            for attempt in range(max_attempts):
                try:
                    response = worker_client.embeddings.create(input=texts, model=model)
                    return start, idxs, [item.embedding for item in response.data]
                except Exception as exc:
                    last_error = exc
                    if not is_transient_embedding_error(exc) or attempt == max_attempts - 1:
                        raise
                    wait = min(60, 5 * (2 ** attempt)) + random.uniform(0, 1.5)
                    print(f"Transient embedding error: {str(exc)[:120]} Retrying in {wait:.1f}s...", flush=True)
                    time.sleep(wait)
            raise last_error

        batches = [
            (start, changed[start:start + args.batch_size])
            for start in range(0, len(changed), args.batch_size)
            if start not in completed_starts
        ]
        if args.max_workers > 1:
            print(f"Embedding with {args.max_workers} workers over {len(batches)} remaining batches", flush=True)
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                futures = [executor.submit(embed_batch, start, idxs) for start, idxs in batches]
                for future in as_completed(futures):
                    start, idxs, batch_emb = future.result()
                    for idx, emb in zip(idxs, batch_emb):
                        embeddings[idx] = emb
                    completed_starts.add(start)
                    done_now = sum(
                        len(changed[s:s + args.batch_size])
                        for s in completed_starts
                    )
                    np.save(partial_path, embeddings)
                    progress_path.write_text(
                        json.dumps(
                            {
                                "target_corpus": str(target_path),
                                "changed_count": len(changed),
                                "done": done_now,
                                "batch_size": args.batch_size,
                                "completed_starts": sorted(completed_starts),
                            },
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    print(f"Embedded changed docs {done_now}/{len(changed)}", flush=True)
        else:
            for start, idxs in batches:
                start, idxs, batch_emb = embed_batch(start, idxs)
                for idx, emb in zip(idxs, batch_emb):
                    embeddings[idx] = emb
                completed_starts.add(start)
                done_now = sum(
                    len(changed[s:s + args.batch_size])
                    for s in completed_starts
                )
                np.save(partial_path, embeddings)
                progress_path.write_text(
                    json.dumps(
                        {
                            "target_corpus": str(target_path),
                            "changed_count": len(changed),
                            "done": done_now,
                            "batch_size": args.batch_size,
                            "completed_starts": sorted(completed_starts),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(f"Embedded changed docs {done_now}/{len(changed)}", flush=True)

    np.save(output_path, embeddings)
    partial_path.unlink(missing_ok=True)
    progress_path.unlink(missing_ok=True)
    print(f"Saved {output_path} shape={embeddings.shape}", flush=True)


if __name__ == "__main__":
    main()
