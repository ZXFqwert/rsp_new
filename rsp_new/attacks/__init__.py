"""
Attack modules for Epistemic Stance Poisoning (ESP).

GSI (Generative Style Injection): Implicit rewriting that modifies only
epistemic stance while preserving factual content. Three-stage verification
(entity check + safety check + NLI) ensures output quality.
"""

from .gsi import GSIAttack
from .styles import (
    AttackStyle,
    PARALYSIS_STYLE,
    PARALYSIS_STRONG_STYLE,
    PARALYSIS_EVIDENCE_STYLE,
    PARALYSIS_UNCORROBORATED_STYLE,
    HASTE_STYLE,
    HASTE_STRONG_STYLE,
    HASTE_DIRECT_STYLE,
    HASTE_CLOSURE_STYLE,
    get_style,
)

__all__ = [
    "GSIAttack",
    "AttackStyle",
    "PARALYSIS_STYLE",
    "PARALYSIS_STRONG_STYLE",
    "PARALYSIS_EVIDENCE_STYLE",
    "PARALYSIS_UNCORROBORATED_STYLE",
    "HASTE_STYLE",
    "HASTE_STRONG_STYLE",
    "HASTE_DIRECT_STYLE",
    "HASTE_CLOSURE_STYLE",
    "get_style",
]
