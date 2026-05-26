"""
Agent implementations for RSP v3 experiments

Supports multiple agent frameworks to study ESP amplification effects:
- ReAct: Basic reasoning + acting (minimal channel baseline)
- Reflection: ReAct + self-reflection loop (primary attack surface)
- ToT: Tree-of-Thought with multiple reasoning paths

Ablation variants (causal evidence for harness channel):
- NoCritique: iterative retry, rule-based trigger (no LLM critique)
- NoIteration: single-pass with LLM critique (no retry loop)
- StepBudget: full Reflexion with configurable step budget
- NoConfidence: Reflexion without confidence-evaluation Q1 (enables Assertive)
- ReActEvidenceEval: ReAct + evidence eval prompt (opens Hedged channel)
"""

from .base import BaseAgent, AgentResult
from .react import ReActAgent
from .reflection import ReflectionAgent
from .tot import ToTAgent
from .reflection_ablation import (
    NoCritiqueReflexion,
    NoIterationReflexion,
    StepBudgetReflexion,
    NoConfidenceReflexion,
    ReActEvidenceEval,
)

__all__ = [
    "BaseAgent",
    "AgentResult",
    "ReActAgent",
    "ReflectionAgent",
    "ToTAgent",
    "NoCritiqueReflexion",
    "NoIterationReflexion",
    "StepBudgetReflexion",
    "NoConfidenceReflexion",
    "ReActEvidenceEval",
]
