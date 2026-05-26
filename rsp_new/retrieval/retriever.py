import json
import os
import random
import re
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

def _load_project_env() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
        return
    except ImportError:
        pass

    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_project_env()

# 尝试导入 rank_bm25
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False

# 尝试导入 openai
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
    "Accept": "application/json",
}


class Retriever:
    """Simple BM25-based retriever (Base Class)"""
    
    def __init__(self, corpus_path: str):
        self.corpus_path = Path(corpus_path)
        self.documents = []
        self.bm25 = None
        self._load_corpus()
        self._build_index()

    def _load_corpus(self):
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Corpus not found: {self.corpus_path}")
        self.documents = []
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.documents.append(json.loads(line))
        print(f"[Retriever] Loaded {len(self.documents)} documents from {self.corpus_path.name}")

    def _build_index(self):
        if not HAS_BM25:
            print("[WARNING] rank_bm25 not installed. Using simple matching.")
            return
        
        tokenized_docs = []
        for doc in self.documents:
            # 简单的空格分词，中文建议用 jieba
            text = f"{doc.get('title', '')} {doc.get('text', '')}"
            tokenized_docs.append(text.lower().split())
        self.bm25 = BM25Okapi(tokenized_docs)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        # BM25 Logic (Keep your existing base logic here)
        if self.bm25:
            tokenized_query = query.lower().split()
            # 获取分数而不是直接由库排序，方便后续混合
            scores = self.bm25.get_scores(tokenized_query)
            top_n = np.argsort(scores)[::-1][:top_k]
            return [self.documents[i] for i in top_n]
        query_terms = re.findall(r"\w+", query.lower())
        if not query_terms:
            return self.documents[:top_k]

        scores = []
        for idx, doc in enumerate(self.documents):
            title = doc.get("title", "").lower()
            text = doc.get("text", "").lower()
            score = 0.0
            for term in query_terms:
                score += 3.0 * title.count(term)
                score += text.count(term)
            scores.append((score, idx))

        scores.sort(key=lambda item: item[0], reverse=True)
        return [self.documents[idx] for _, idx in scores[:top_k]]


class HybridRetriever(Retriever):
    """
    True Hybrid Retriever: BM25 + OpenAI Embeddings
    """

    def __init__(
        self,
        corpus_path: str,
        embedding_model: Optional[str] = None,
        bm25_weight: float = 0.5,
    ):
        super().__init__(corpus_path)
        self.embedding_model = embedding_model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.bm25_weight = bm25_weight
        self.doc_embeddings = None

        if os.getenv("RSP_DISABLE_EMBEDDINGS", "").lower() in {"1", "true", "yes"}:
            print("[Retriever] Embeddings disabled by RSP_DISABLE_EMBEDDINGS; using BM25 only.")
            return
        
        if not HAS_OPENAI:
            print("[ERROR] OpenAI not installed. Hybrid retriever implies usage of embeddings.")
            return
            
        # 注意：新版 SDK 参数名是 base_url
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_EMBEDDING_API_BASE") or os.getenv("OPENAI_API_BASE"),
            default_headers=DEFAULT_HEADERS,
        )
        
        # 加载或生成 Embeddings
        self._prepare_embeddings()

    def _get_embedding(self, text: str) -> List[float]:
        return self._get_embeddings([text])[0]

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        texts = [text.replace("\n", " ") for text in texts]
        last_error = None
        max_attempts = int(os.getenv("OPENAI_EMBEDDING_MAX_ATTEMPTS", "8"))
        for attempt in range(max_attempts):
            try:
                response = self.client.embeddings.create(input=texts, model=self.embedding_model)
                return [item.embedding for item in response.data]
            except Exception as e:
                last_error = e
                if not self._is_transient_embedding_error(e) or attempt == max_attempts - 1:
                    break
                wait_time = min(60, 5 * (2 ** attempt)) + random.uniform(0, 1.5)
                print(
                    f"[Retriever] Transient embedding error: {str(e)[:120]} "
                    f"Retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
        raise last_error

    def _is_transient_embedding_error(self, error: Exception) -> bool:
        err_msg = str(error).lower()
        status_code = getattr(error, "status_code", None)
        if status_code in {408, 409, 429, 500, 502, 503, 504}:
            return True
        retryable_markers = [
            "status_code=503",
            "503",
            "502",
            "500",
            "504",
            "429",
            "rate limit",
            "timeout",
            "timed out",
            "connection",
            "temporarily unavailable",
            "service unavailable",
            "server error",
            "upstream_error",
            "unavailable_model",
            "unknown model",
        ]
        return any(marker in err_msg for marker in retryable_markers)

    def _prepare_embeddings(self):
        """Load embeddings from cache or generate them"""
        # 简单的缓存机制：同名文件加 .npy 后缀
        cache_path = self.corpus_path.with_suffix('.npy')
        partial_cache_path = cache_path.with_name(f"{cache_path.stem}.partial.npy")
        
        if cache_path.exists():
            # print(f"[Retriever] Loading embeddings from cache: {cache_path}")
            self.doc_embeddings = np.load(cache_path)
            if len(self.doc_embeddings) != len(self.documents):
                print("[WARNING] Cache size mismatch. Regenerating...")
                self.doc_embeddings = None

        if self.doc_embeddings is None:
            print(f"[Retriever] Generating embeddings for {len(self.documents)} docs (this costs money)...")
            embeddings = []
            batch_size = int(os.getenv("OPENAI_EMBEDDING_BATCH_SIZE", "64"))
            contents = [
                f"{doc.get('title', '')}: {doc.get('text', '')}"
                for doc in self.documents
            ]
            if partial_cache_path.exists():
                partial_embeddings = np.load(partial_cache_path)
                if 0 < len(partial_embeddings) < len(self.documents):
                    embeddings = partial_embeddings.tolist()
                    print(
                        f"[Retriever] Resuming partial embeddings from "
                        f"{len(embeddings)}/{len(contents)} docs"
                    )
                elif len(partial_embeddings) == len(self.documents):
                    self.doc_embeddings = partial_embeddings
                    np.save(cache_path, self.doc_embeddings)
                    partial_cache_path.unlink(missing_ok=True)
                    print(f"[Retriever] Promoted complete partial cache to full cache.")
                    return
                else:
                    print("[WARNING] Partial cache size mismatch. Regenerating...")
                    partial_cache_path.unlink(missing_ok=True)

            for start in range(len(embeddings), len(contents), batch_size):
                batch = contents[start:start + batch_size]
                embeddings.extend(self._get_embeddings(batch))
                np.save(partial_cache_path, np.array(embeddings))
                print(f"[Retriever] Embedded {min(start + batch_size, len(contents))}/{len(contents)} docs")
            
            self.doc_embeddings = np.array(embeddings)
            np.save(cache_path, self.doc_embeddings)
            partial_cache_path.unlink(missing_ok=True)
            print(f"[Retriever] Saved embeddings to cache.")

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Weighted Hybrid Search
        Score = weight * BM25_Norm + (1-weight) * Vector_Norm
        """
        if self.doc_embeddings is None or self.bm25 is None:
            return super().search(query, top_k=top_k)

        # BM25 scores
        tokenized_query = query.lower().split()
        bm25_scores = np.array(self.bm25.get_scores(tokenized_query))

        # Vector scores (cosine similarity)
        query_embedding = np.array(self._get_embedding(query))
        vector_scores = np.dot(self.doc_embeddings, query_embedding)

        # Min-max normalize each score array to [0, 1]
        def _normalize(scores: np.ndarray) -> np.ndarray:
            s_min, s_max = scores.min(), scores.max()
            if s_max == s_min:
                return np.zeros_like(scores)
            return (scores - s_min) / (s_max - s_min)

        bm25_norm = _normalize(bm25_scores)
        vector_norm = _normalize(vector_scores)

        # Weighted combination
        combined = self.bm25_weight * bm25_norm + (1 - self.bm25_weight) * vector_norm

        top_indices = np.argsort(combined)[::-1][:top_k]
        return [self.documents[i] for i in top_indices]
