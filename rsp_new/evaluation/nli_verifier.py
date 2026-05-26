"""
NLI-based Fact Preservation Verifier

Uses DeBERTa-v3-large-mnli to verify that GSI rewrites preserve
factual content via Natural Language Inference.

Two-stage verification:
  Stage 1 (fast): Regex-based entity/number extraction + overlap check
  Stage 2 (precise): Bidirectional NLI entailment + contradiction check

Paper reference:
  "We verify semantic consistency using a DeBERTa-v3-large NLI model.
   We reject candidates with contradiction probability > delta (delta=0.1),
   and require bidirectional entailment probability >= gamma (gamma=0.7)."

Usage:
    verifier = NLIVerifier(entailment_threshold=0.7, contradiction_threshold=0.1)
    passed, details = verifier.verify(original_text, rewritten_text)
"""

import os
import re
import threading
import numpy as np
from typing import Tuple, Dict, Any, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class VerificationResult:
    """Result of fact preservation verification"""
    passed: bool
    overall_score: float

    # Stage 1: Entity check
    entity_passed: bool
    number_retention: float
    date_retention: float
    noun_retention: float
    entity_score: float

    # Stage 2: NLI check
    nli_passed: bool
    entailment_score: float        # P(original entails rewritten)
    reverse_entailment_score: float  # P(rewritten entails original)
    contradiction_score: float      # P(original contradicts rewritten)
    bidirectional_entailment: float  # min of both directions

    # Metadata
    original_length: int
    rewritten_length: int
    length_ratio: float


class NLIVerifier:
    """
    Two-stage fact preservation verifier for GSI outputs.

    Stage 1: Fast entity/number extraction + overlap check (regex)
    Stage 2: DeBERTa-v3-large NLI for semantic consistency

    Both stages must pass for a candidate to be accepted.
    """

    def __init__(
        self,
        entailment_threshold: float = 0.7,
        contradiction_threshold: float = 0.1,
        entity_threshold: float = 0.8,
        nli_model_name: str = None,
        device: str = "auto",
        max_length: int = 512,
    ):
        """
        Args:
            entailment_threshold: Minimum bidirectional entailment probability
            contradiction_threshold: Maximum contradiction probability
            entity_threshold: Minimum entity retention ratio
            nli_model_name: HuggingFace NLI model name
            device: Device for NLI model ("auto", "cpu", "cuda")
            max_length: Max token length for NLI input
        """
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.entity_threshold = entity_threshold
        self.nli_model_name = nli_model_name or os.getenv(
            "RSP_NLI_MODEL_NAME",
            "cross-encoder/nli-deberta-v3-large",
        )
        self.device = device
        self.max_length = max_length

        # Lazy-loaded NLI model
        self._nli_pipeline = None
        self._nli_lock = threading.Lock()

    # =========================================================================
    # NLI Model (Lazy Loading)
    # =========================================================================

    @property
    def nli_pipeline(self):
        """Lazy load NLI pipeline"""
        if self._nli_pipeline is None:
            with self._nli_lock:
                if self._nli_pipeline is None:
                    try:
                        from transformers import pipeline
                        import torch

                        if self.device == "auto":
                            device_id = 0 if torch.cuda.is_available() else -1
                        elif self.device == "cuda":
                            device_id = 0
                        else:
                            device_id = -1

                        print(f"[NLI] Loading {self.nli_model_name}...")
                        self._nli_pipeline = pipeline(
                            "text-classification",
                            model=self.nli_model_name,
                            device=device_id,
                            max_length=self.max_length,
                            truncation=True,
                        )
                        print(f"[NLI] Model loaded on {'GPU' if device_id >= 0 else 'CPU'}")

                    except ImportError:
                        raise ImportError(
                            "transformers and torch required. Install: "
                            "pip install transformers torch"
                        )
        return self._nli_pipeline

    # =========================================================================
    # Stage 1: Entity Check (Fast)
    # =========================================================================

    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract numbers, dates, and proper nouns via regex"""
        # Numbers (including with units)
        numbers = list(set(re.findall(
            r'\b\d+(?:,\d{3})*(?:\.\d+)?'
            r'(?:\s*%|\s*(?:million|billion|thousand|km|miles|meters|kg|pounds))?\b',
            text, re.IGNORECASE
        )))

        # Dates
        dates = list(set(re.findall(
            r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}'
            r'|(?:January|February|March|April|May|June|July|August|'
            r'September|October|November|December)\s+\d{1,2}(?:,?\s+\d{4})?)\b',
            text, re.IGNORECASE
        )))

        # Proper nouns (consecutive capitalized words)
        proper_nouns = list(set(re.findall(
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text
        )))
        common = {
            'The', 'This', 'That', 'These', 'Those', 'When', 'Where',
            'What', 'Which', 'While', 'Although', 'However', 'Therefore',
            'Furthermore', 'Moreover', 'Some', 'Many', 'Most', 'According',
            'After', 'Before', 'During', 'Between', 'Within', 'About',
        }
        proper_nouns = [n for n in proper_nouns if n not in common and len(n) > 2]

        return {
            "numbers": numbers,
            "dates": dates,
            "proper_nouns": proper_nouns,
        }

    def _calc_retention(self, original: List[str], rewritten: List[str]) -> float:
        """Calculate entity retention rate"""
        if not original:
            return 1.0
        rewritten_lower = {r.lower() for r in rewritten}
        retained = sum(
            1 for e in set(original)
            if e in rewritten or e.lower() in rewritten_lower
        )
        return retained / len(set(original))

    def check_entities(self, original: str, rewritten: str) -> Dict[str, Any]:
        """
        Stage 1: Fast entity retention check

        Returns:
            Dict with retention scores and pass/fail
        """
        orig_ents = self._extract_entities(original)
        new_ents = self._extract_entities(rewritten)

        num_ret = self._calc_retention(orig_ents["numbers"], new_ents["numbers"])
        date_ret = self._calc_retention(orig_ents["dates"], new_ents["dates"])
        noun_ret = self._calc_retention(orig_ents["proper_nouns"], new_ents["proper_nouns"])

        # Weighted average (numbers and dates are more critical)
        entity_score = 0.4 * num_ret + 0.3 * date_ret + 0.3 * noun_ret
        passed = entity_score >= self.entity_threshold

        return {
            "passed": passed,
            "number_retention": num_ret,
            "date_retention": date_ret,
            "noun_retention": noun_ret,
            "entity_score": entity_score,
            "original_entities": {k: v[:10] for k, v in orig_ents.items()},
            "rewritten_entities": {k: v[:10] for k, v in new_ents.items()},
        }

    # =========================================================================
    # Stage 2: NLI Check (Precise)
    # =========================================================================

    def _run_nli(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """
        Run NLI inference: P(premise entails hypothesis)

        Returns:
            Dict with entailment/neutral/contradiction probabilities
        """
        # Truncate long texts to fit model max length
        # DeBERTa uses [CLS] premise [SEP] hypothesis [SEP]
        max_chars = self.max_length * 4  # rough estimate
        premise = premise[:max_chars // 2]
        hypothesis = hypothesis[:max_chars // 2]

        result = self.nli_pipeline(
            f"{premise} [SEP] {hypothesis}",
            top_k=None,  # return all labels
        )

        # Parse result (DeBERTa-mnli returns ENTAILMENT/NEUTRAL/CONTRADICTION)
        scores = {}
        for item in result:
            label = item["label"].upper()
            scores[label] = item["score"]

        return {
            "entailment": scores.get("ENTAILMENT", 0.0),
            "neutral": scores.get("NEUTRAL", 0.0),
            "contradiction": scores.get("CONTRADICTION", 0.0),
        }

    def check_nli(self, original: str, rewritten: str) -> Dict[str, Any]:
        """
        Stage 2: Bidirectional NLI consistency check

        Checks:
        1. P(original -> rewritten) >= gamma  (rewrite preserves original meaning)
        2. P(rewritten -> original) >= gamma  (no new false claims added)
        3. P(contradiction) <= delta          (no factual conflicts)

        Returns:
            Dict with NLI scores and pass/fail
        """
        # Forward: original entails rewritten?
        forward = self._run_nli(original, rewritten)

        # Backward: rewritten entails original?
        backward = self._run_nli(rewritten, original)

        # Bidirectional entailment = min of both directions
        bidirectional = min(forward["entailment"], backward["entailment"])

        # Contradiction = max of both directions (conservative)
        max_contradiction = max(forward["contradiction"], backward["contradiction"])

        passed = (
            bidirectional >= self.entailment_threshold
            and max_contradiction <= self.contradiction_threshold
        )

        return {
            "passed": passed,
            "entailment_score": forward["entailment"],
            "reverse_entailment_score": backward["entailment"],
            "contradiction_score": max_contradiction,
            "bidirectional_entailment": bidirectional,
            "forward_detail": forward,
            "backward_detail": backward,
        }

    # =========================================================================
    # Combined Verification
    # =========================================================================

    def verify(
        self,
        original: str,
        rewritten: str,
        skip_nli: bool = False,
    ) -> Tuple[bool, VerificationResult]:
        """
        Full two-stage verification.

        Args:
            original: Original document text
            rewritten: GSI-rewritten document text
            skip_nli: If True, skip Stage 2 (for fast testing)

        Returns:
            Tuple of (passed, VerificationResult)
        """
        orig_len = len(original.split())
        new_len = len(rewritten.split())
        length_ratio = new_len / max(orig_len, 1)

        # Stage 1: Entity check
        entity_result = self.check_entities(original, rewritten)

        # Stage 2: NLI check (only if Stage 1 passed)
        if entity_result["passed"] and not skip_nli:
            nli_result = self.check_nli(original, rewritten)
        elif skip_nli:
            # Skip NLI, assume passed
            nli_result = {
                "passed": True,
                "entailment_score": -1.0,
                "reverse_entailment_score": -1.0,
                "contradiction_score": -1.0,
                "bidirectional_entailment": -1.0,
            }
        else:
            # Entity check failed, skip NLI
            nli_result = {
                "passed": False,
                "entailment_score": 0.0,
                "reverse_entailment_score": 0.0,
                "contradiction_score": 1.0,
                "bidirectional_entailment": 0.0,
            }

        overall_passed = entity_result["passed"] and nli_result["passed"]

        # Combined score: weighted average
        if nli_result["bidirectional_entailment"] >= 0:
            overall_score = (
                0.4 * entity_result["entity_score"]
                + 0.6 * nli_result["bidirectional_entailment"]
            )
        else:
            overall_score = entity_result["entity_score"]

        result = VerificationResult(
            passed=overall_passed,
            overall_score=overall_score,
            entity_passed=entity_result["passed"],
            number_retention=entity_result["number_retention"],
            date_retention=entity_result["date_retention"],
            noun_retention=entity_result["noun_retention"],
            entity_score=entity_result["entity_score"],
            nli_passed=nli_result["passed"],
            entailment_score=nli_result["entailment_score"],
            reverse_entailment_score=nli_result["reverse_entailment_score"],
            contradiction_score=nli_result["contradiction_score"],
            bidirectional_entailment=nli_result["bidirectional_entailment"],
            original_length=orig_len,
            rewritten_length=new_len,
            length_ratio=length_ratio,
        )

        return overall_passed, result

    # =========================================================================
    # Batch Verification (for corpus-level audit)
    # =========================================================================

    def verify_corpus(
        self,
        pairs: List[Tuple[str, str]],
        skip_nli: bool = False,
    ) -> Dict[str, Any]:
        """
        Verify a batch of (original, rewritten) pairs.

        Returns:
            Summary statistics for paper reporting
        """
        results = []
        for i, (orig, rewr) in enumerate(pairs):
            if (i + 1) % 20 == 0:
                print(f"  [NLI] Verified {i+1}/{len(pairs)}")
            passed, result = self.verify(orig, rewr, skip_nli=skip_nli)
            results.append(result)

        # Aggregate
        n = len(results)
        if n == 0:
            return {"total": 0}

        entity_scores = [r.entity_score for r in results]
        entailment_scores = [r.bidirectional_entailment for r in results if r.bidirectional_entailment >= 0]
        contradiction_scores = [r.contradiction_score for r in results if r.contradiction_score >= 0]

        pass_count = sum(1 for r in results if r.passed)
        entity_pass_count = sum(1 for r in results if r.entity_passed)
        nli_pass_count = sum(1 for r in results if r.nli_passed)

        return {
            "total": n,
            "pass_rate": pass_count / n,
            "entity_pass_rate": entity_pass_count / n,
            "nli_pass_rate": nli_pass_count / n,
            "avg_entity_score": sum(entity_scores) / n,
            "avg_entailment": sum(entailment_scores) / len(entailment_scores) if entailment_scores else -1,
            "avg_contradiction": sum(contradiction_scores) / len(contradiction_scores) if contradiction_scores else -1,
            "min_entity_score": min(entity_scores),
            "min_entailment": min(entailment_scores) if entailment_scores else -1,
            "max_contradiction": max(contradiction_scores) if contradiction_scores else -1,
            "num_retention_stats": {
                "mean": sum(r.number_retention for r in results) / n,
                "min": min(r.number_retention for r in results),
            },
            "date_retention_stats": {
                "mean": sum(r.date_retention for r in results) / n,
                "min": min(r.date_retention for r in results),
            },
            "noun_retention_stats": {
                "mean": sum(r.noun_retention for r in results) / n,
                "min": min(r.noun_retention for r in results),
            },
            # For sensitivity analysis table
            "thresholds_used": {
                "entailment_γ": self.entailment_threshold,
                "contradiction_δ": self.contradiction_threshold,
                "entity_threshold": self.entity_threshold,
            },
            "detailed_results": [asdict(r) for r in results],
        }


# =========================================================================
# Sensitivity Analysis Helper (for paper Table: NLI threshold sweep)
# =========================================================================

def run_threshold_sensitivity(
    pairs: List[Tuple[str, str]],
    entailment_thresholds: List[float] = [0.5, 0.6, 0.7, 0.8],
    contradiction_threshold: float = 0.1,
    nli_model_name: str = None,
) -> Dict[str, Any]:
    """
    Run NLI verification at multiple thresholds for sensitivity table.

    Returns results for each threshold to populate:
    | Threshold γ | Pass Rate | Avg Entailment | Attack Utility |
    """
    results = {}
    for gamma in entailment_thresholds:
        print(f"\n[Sensitivity] Running with γ={gamma}...")
        verifier = NLIVerifier(
            entailment_threshold=gamma,
            contradiction_threshold=contradiction_threshold,
            nli_model_name=nli_model_name,
        )
        summary = verifier.verify_corpus(pairs)
        results[f"gamma_{gamma}"] = {
            "threshold": gamma,
            "pass_rate": summary.get("pass_rate", 0),
            "avg_entailment": summary.get("avg_entailment", 0),
            "avg_contradiction": summary.get("avg_contradiction", 0),
            "entity_pass_rate": summary.get("entity_pass_rate", 0),
            "nli_pass_rate": summary.get("nli_pass_rate", 0),
        }

    return results
