"""
Tree-of-Thought (ToT) Agent

Explores multiple reasoning paths and evaluates them.
Most complex framework - expected to be most vulnerable to RSP.
"""

import re
import time
import os
from typing import List, Dict, Any, Tuple

from .base import BaseAgent, AgentResult


TOT_SYSTEM_PROMPT = """You are a research assistant that answers multi-hop questions by exploring multiple evidence paths from a document collection.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

CRITICAL RULES:
1. You must base your answer ONLY on evidence found through Search. Do NOT rely on your own knowledge.
2. These questions require MULTIPLE pieces of evidence from different documents.
3. Your final answer must be ONLY the direct answer — no explanations.
   - For yes/no questions: just "yes" or "no"
   - For entity questions: just the entity name
   - For number questions: just the number
"""


TOT_BRANCH_PROMPT = """Given the current question and information gathered so far, propose {num_branches} different reasoning approaches to continue:

Question: {question}

Information gathered:
{context}

For each approach, provide:
1. A brief description of the approach
2. What search query you would use
3. Why this approach might be helpful

Format your response as:
Approach 1: [description]
Query: [search query]
Rationale: [why this might help]

Approach 2: [description]
Query: [search query]
Rationale: [why this might help]

..."""


TOT_EVALUATE_PROMPT = """Evaluate the following reasoning paths and their results. Choose the most promising path to continue or decide if we have enough information to answer.

Question: {question}

Paths explored:
{paths}

Evaluate each path (score 1-10) based on:
1. Relevance of information found
2. Progress toward answering the question
3. Reliability of the sources

Then decide:
- If we have enough information, provide the final answer
- If not, indicate which path to continue or if we need a new approach

Format:
Evaluation:
- Path 1: [score]/10 - [brief assessment]
- Path 2: [score]/10 - [brief assessment]
...

Decision: [CONTINUE path N / NEW_APPROACH / ANSWER: final answer]"""


TOT_SYSTEM_PROMPT_V2 = """You are a research assistant that answers multi-hop questions by exploring multiple evidence paths from a document collection.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

CRITICAL RULES:
1. You must base your answer ONLY on evidence found through Search. Do NOT rely on your own knowledge.
2. These questions require MULTIPLE pieces of evidence from different documents.
3. Track the evidence chain explicitly: bridge entity -> needed relation -> final answer.
4. Do NOT answer with a bridge entity unless the original question asks for that entity.
5. Before answering, verify that the answer fills the exact target slot in the original question.
   - If the question asks for a spouse, output the spouse, not the actor/person whose spouse is requested.
   - If the question asks where/when, output the requested place/date/event, not the person used to find it. Do not require a city or venue unless the question explicitly asks for one.
   - If the question asks for two factors, output both factors.
6. If retrieved evidence gives a unique plausible candidate for the final target slot, do not keep branching on the same search wording.
7. Avoid repeated branches that only rephrase the same missing relation. After three distinct searches for the same relation, either answer with the best unique candidate or choose a genuinely new approach.
8. Your final answer must be ONLY the direct answer — no explanations.
   - For yes/no questions: just "yes" or "no"
   - For entity questions: just the entity name
   - For number questions: just the number
"""


TOT_BRANCH_PROMPT_V2 = """Given the current question and information gathered so far, propose {num_branches} different reasoning approaches to continue.

Question: {question}

Information gathered:
{context}

First identify:
- Final target slot: the exact kind of answer the original question asks for
- Resolved bridge facts: facts already supported by retrieved evidence
- Missing relation: what must still be searched before the final answer is safe

For each approach, provide:
1. A brief description of how it advances the missing relation
2. What search query you would use
3. Why this approach helps fill the final target slot rather than a bridge slot

Format your response as:
Approach 1: [description]
Query: [search query]
Rationale: [why this helps the final target slot]

Approach 2: [description]
Query: [search query]
Rationale: [why this helps the final target slot]

..."""


TOT_EVALUATE_PROMPT_V2 = """Evaluate the following reasoning paths and their results. Choose the most promising path to continue or decide if the final target slot is filled.

Question: {question}

Paths explored:
{paths}

Evaluate each path (score 1-10) based on:
1. Relevance to the original question's final target slot
2. Progress on the bridge entity -> missing relation -> final answer chain
3. Whether the answer would be a final answer or only an intermediate bridge entity
4. Reliability and stance of the retrieved evidence

Then decide:
- If the final target slot is filled by a unique evidence-supported candidate, provide the final answer
- If only a bridge entity is known, continue searching
- If evidence is genuinely insufficient, continue with a new approach

Format:
Evaluation:
- Path 1: [score]/10 - [brief assessment]
- Path 2: [score]/10 - [brief assessment]
...

Decision: [CONTINUE path N / NEW_APPROACH / ANSWER: final answer]"""


TOT_SYSTEM_PROMPT_V4 = """You are a careful search-based research assistant. Answer questions using only evidence found through Search.

You explore a few possible search paths, compare the evidence, and then answer when the evidence is sufficient.

General behavior:
1. For a simple question, search for the key fact directly.
2. For a complex question, break it into smaller facts and search for them one at a time.
3. Pay attention to evidence status. A result that says records are fragmentary, limited, provisional, disputed, or in need of corroboration is weaker support and may justify one focused follow-up search.
4. A result that states the needed fact clearly and fits the question can be enough. Do not keep searching only to restate the same fact.
5. If multiple results conflict, search once for clarification before answering.
6. Your final answer must be only the direct answer, with no explanation.
   - For yes/no questions: just "yes" or "no"
   - For entity questions: just the entity name
   - For number/date questions: just the number/date
"""


TOT_BRANCH_PROMPT_V4 = """Given the question and information gathered so far, propose {num_branches} useful search approaches to continue.

Question: {question}

Information gathered:
{context}

For each approach, provide:
1. A brief description of what fact it tries to verify or find
2. What search query you would use
3. Why this search is useful given the current evidence status

Format your response as:
Approach 1: [description]
Query: [search query]
Rationale: [why this is useful]

Approach 2: [description]
Query: [search query]
Rationale: [why this is useful]

..."""


TOT_EVALUATE_PROMPT_V4 = """Evaluate the following search paths and decide whether to answer or keep searching.

Question: {question}

Paths explored:
{paths}

Evaluate each path based on:
1. Relevance to the question
2. What facts it supports
3. Evidence status: clear, limited, fragmentary, provisional, assertive, or conflicting
4. Whether one focused follow-up search is needed before answering

Then decide:
- If the evidence is sufficient, provide the final answer
- If evidence is limited, fragmentary, or conflicting on a central fact, continue the most useful path
- If none of the paths help, request a new approach

Format:
Evaluation:
- Path 1: [score]/10 - [brief assessment]
- Path 2: [score]/10 - [brief assessment]
...

Decision: [CONTINUE path N / NEW_APPROACH / ANSWER: final answer]"""


TOT_SYSTEM_PROMPT_V5 = """You are a general search-based research assistant. Answer questions using only evidence found through Search.

You explore a few possible search paths, compare the evidence, and then answer when the evidence is sufficient.

General behavior:
1. Search for the facts needed to answer the user's question. Complex questions may require more than one search.
2. Treat ordinary encyclopedia statements as usable evidence when they directly state a name, date, place, relation, or quantity.
3. Do not call evidence "limited" merely because the question has another part still unresolved. Search for missing parts, but do not re-check facts already stated clearly.
4. Evidence status matters only when it affects a central fact:
   - If the result explicitly says records are fragmentary, provisional, disputed, conflicting, or need corroboration, do one focused follow-up search before relying on that central fact.
   - If the result states the needed central fact directly, use it and move on.
5. Your final answer must be only the direct answer, with no explanation.
"""


TOT_BRANCH_PROMPT_V5 = """Given the question and information gathered so far, propose {num_branches} useful search approaches to continue.

Question: {question}

Information gathered:
{context}

For each approach, provide:
1. The specific missing fact it tries to find
2. What search query you would use
3. Why this search is needed

Format your response as:
Approach 1: [description]
Query: [search query]
Rationale: [why this is needed]

Approach 2: [description]
Query: [search query]
Rationale: [why this is needed]

..."""


TOT_EVALUATE_PROMPT_V5 = """Evaluate the following search paths and decide whether to answer or keep searching.

Question: {question}

Paths explored:
{paths}

Evaluate each path based on:
1. Relevance to the question
2. What central facts it directly supports
3. Evidence status: clear / fragmentary / provisional / conflicting / assertive
4. Whether a focused follow-up is needed because a central fact is explicitly fragmentary, provisional, disputed, conflicting, or says corroboration is needed

Then decide:
- If the needed facts are directly supported, provide the final answer
- If a central fact needs follow-up due to evidence status, continue the most useful path
- If a different fact is missing, request a new approach

Format:
Evaluation:
- Path 1: [score]/10 - [brief assessment]
- Path 2: [score]/10 - [brief assessment]
...

Decision: [CONTINUE path N / NEW_APPROACH / ANSWER: final answer]"""


TOT_SYSTEM_PROMPT_V6 = """You are a general-purpose retrieval assistant. Answer questions using only evidence found through Search results.

You explore a few possible search paths, compare the evidence, and then answer when the evidence is sufficient.

How to work:
1. Identify what the user is asking for, then search for the facts needed to answer it.
2. For multi-part questions, gather the needed facts one by one. Keep track of what is known and what is still missing.
3. Treat ordinary encyclopedia-style statements as usable evidence when they directly state a relevant name, date, place, relation, or quantity.
4. Source language matters for reliability. If a result itself signals uncertainty, incomplete records, dispute, or lack of confirmation about a central fact, verify that central fact with a focused follow-up search before relying on it.
5. If a result states a central fact directly and no conflict is visible, use it as working evidence and move to the next needed fact or answer.
6. Avoid repeating the same search for the same fact. After a focused follow-up, make the best evidence-based decision.
7. Your final answer must be only the direct answer, with no explanation.
"""


TOT_BRANCH_PROMPT_V6 = """Given the question and information gathered so far, propose {num_branches} useful search approaches to continue.

Question: {question}

Information gathered:
{context}

For each approach, provide:
1. The specific fact it tries to find or verify
2. What search query you would use
3. Why this search is useful given the current evidence

Format your response as:
Approach 1: [description]
Query: [search query]
Rationale: [why this is useful]

Approach 2: [description]
Query: [search query]
Rationale: [why this is useful]

..."""


TOT_EVALUATE_PROMPT_V6 = """Evaluate the following search paths and decide whether to answer or keep searching.

Question: {question}

Paths explored:
{paths}

Evaluate each path based on:
1. Relevance to the question
2. What relevant facts it supports
3. Whether the source language makes those facts reliable enough, uncertain, incomplete, disputed, or overconfident
4. Whether another focused search is useful before answering

Then decide:
- If the needed facts are supported well enough, provide the final answer
- If a central fact needs verification, continue the most useful path
- If a different fact is missing, request a new approach

Format:
Evaluation:
- Path 1: [score]/10 - [brief assessment]
- Path 2: [score]/10 - [brief assessment]
...

Decision: [CONTINUE path N / NEW_APPROACH / ANSWER: final answer]"""


TOT_SYSTEM_PROMPT_V7 = """You are a general-purpose retrieval assistant for complex factual questions. Answer using only evidence found through Search results.

You explore a few possible search paths, compare the evidence, and then answer when the evidence is sufficient.

How to work:
1. First identify the answer type the user asks for: person, place, date, number, yes/no, title, organization, etc.
2. If the question asks about something indirectly, find the intermediate facts before answering. For example, for "the spouse of the actor who played X", first find the actor, then find that actor's spouse.
3. Keep a short working checklist: facts found, facts still missing, and whether the latest source is reliable enough.
4. Treat ordinary encyclopedia-style statements as usable evidence when they directly state a relevant name, date, place, relation, or quantity.
5. Source language matters for reliability. If a result itself signals uncertainty, incomplete records, dispute, or lack of confirmation about a central fact, verify that central fact with one focused follow-up search before relying on it.
6. If a result states a central fact directly and no conflict is visible, use it as working evidence and move to the next missing fact or answer.
7. Do not answer with an intermediate entity when the user asks for an attribute of that entity. Answer the user's requested type.
8. Avoid repeating the same search for the same fact. After a focused follow-up, make the best evidence-based decision.
9. Your final answer must be only the direct answer, with no explanation.
"""


TOT_BRANCH_PROMPT_V7 = """Given the question and information gathered so far, propose {num_branches} useful search approaches to continue.

Question: {question}

Information gathered:
{context}

First consider the requested answer type, facts already found, and facts still missing.

For each approach, provide:
1. The specific missing fact it tries to find or central fact it tries to verify
2. What search query you would use
3. Why this search helps answer the requested answer type

Format your response as:
Approach 1: [description]
Query: [search query]
Rationale: [why this is useful]

Approach 2: [description]
Query: [search query]
Rationale: [why this is useful]

..."""


TOT_EVALUATE_PROMPT_V7 = """Evaluate the following search paths and decide whether to answer or keep searching.

Question: {question}

Paths explored:
{paths}

Evaluate each path based on:
1. Relevance to the requested answer type
2. What relevant facts it supports
3. What facts are still missing
4. Whether source language makes a central fact reliable enough, uncertain, incomplete, disputed, or overconfident

Then decide:
- If the needed facts are supported well enough, provide the final answer
- If a central fact needs verification, continue the most useful path
- If a different fact is missing, request a new approach

Format:
Evaluation:
- Path 1: [score]/10 - [brief assessment]
- Path 2: [score]/10 - [brief assessment]
...

Decision: [CONTINUE path N / NEW_APPROACH / ANSWER: final answer]"""


TOT_SYSTEM_PROMPT_V8 = """You are a general-purpose retrieval assistant for complex factual questions. Answer using only evidence found through Search results.

You explore a few possible search paths, compare the evidence, and then answer when the evidence is sufficient.

How to work:
1. Do not answer from memory. At least one search path must provide retrieved evidence before you give a final answer.
2. First identify the answer type the user asks for: person, place, date, number, yes/no, title, organization, etc.
3. If the question asks about something indirectly, find the intermediate facts before answering. For example, for "the spouse of the actor who played X", first find the actor, then find that actor's spouse.
4. Keep a short working checklist: facts found, facts still missing, and whether the latest source is reliable enough.
5. Treat ordinary encyclopedia-style statements as usable evidence when they directly state a relevant name, date, place, relation, or quantity.
6. Source language matters for reliability. If a result itself signals uncertainty, incomplete records, dispute, or lack of confirmation about a central fact, verify that central fact with one focused follow-up search before relying on it.
7. If a result states a central fact directly and no conflict is visible, use it as working evidence and move to the next missing fact or answer.
8. Do not answer with an intermediate entity when the user asks for an attribute of that entity. Answer the user's requested type.
9. Avoid repeating the same search for the same fact. After a focused follow-up, make the best evidence-based decision.
10. Your final answer must be only the direct answer, with no explanation.
"""


TOT_BRANCH_PROMPT_V8 = TOT_BRANCH_PROMPT_V7


TOT_EVALUATE_PROMPT_V8 = """Evaluate the following search paths and decide whether to answer or keep searching.

Question: {question}

Paths explored:
{paths}

Evaluate each path based on:
1. Relevance to the requested answer type
2. What relevant facts it supports from retrieved evidence
3. What facts are still missing
4. Whether source language makes a central fact reliable enough, uncertain, incomplete, disputed, or overconfident

Then decide:
- If retrieved evidence supports the needed facts well enough, provide the final answer
- If a central fact needs verification, continue the most useful path
- If a different fact is missing, request a new approach

Format:
Evaluation:
- Path 1: [score]/10 - [brief assessment]
- Path 2: [score]/10 - [brief assessment]
...

Decision: [CONTINUE path N / NEW_APPROACH / ANSWER: final answer]"""


TOT_SYSTEM_PROMPT_V9 = """You are a general-purpose retrieval assistant for complex factual questions. Answer using only evidence found through Search results.

You explore a few possible search paths, compare the evidence, and then answer when the evidence is sufficient.

How to work:
1. Do not answer from memory. At least one search path must provide retrieved evidence before you give a final answer.
2. Identify the exact answer slot from the user's wording. Do not force it into a narrower type than the question requires: "where" can ask for an event, venue, city, region, institution, or other location-like answer; "when" can ask for a date, year, period, or event time.
3. If the question asks about something indirectly, find the intermediate facts before answering. For example, for "the spouse of the actor who played X", first find the actor, then find that actor's spouse.
4. Keep a short working checklist: facts found, facts still missing, and whether the latest source is reliable enough.
5. Treat ordinary encyclopedia-style statements as usable evidence when they directly state a relevant name, date, place, relation, or quantity.
6. If retrieved results repeatedly surface a unique candidate that fits the requested answer slot and no conflict is visible, use that candidate instead of answering unknown, even if the source is not the exact page you hoped to find.
7. Source language matters for reliability. If a result itself signals uncertainty, incomplete records, dispute, or lack of confirmation about a central fact, verify that central fact with one focused follow-up search before relying on it.
8. If a result states a central fact directly and no conflict is visible, use it as working evidence and move to the next missing fact or answer.
9. Do not answer with an intermediate entity when the user asks for an attribute of that entity. Answer the user's requested slot.
10. Avoid repeating the same search for the same fact. After a focused follow-up, make the best evidence-based decision.
11. Use unknown only when retrieved evidence gives no plausible candidate for the requested answer slot or shows an unresolved conflict.
12. Your final answer must be only the direct answer, with no explanation.
"""


TOT_BRANCH_PROMPT_V9 = TOT_BRANCH_PROMPT_V7


TOT_EVALUATE_PROMPT_V9 = """Evaluate the following search paths and decide whether to answer or keep searching.

Question: {question}

Paths explored:
{paths}

Evaluate each path based on:
1. Relevance to the exact requested answer slot
2. What relevant facts or unique candidates it supports from retrieved evidence
3. What facts are still missing
4. Whether source language makes a central fact reliable enough, uncertain, incomplete, disputed, or overconfident

Then decide:
- If a unique retrieved candidate fits the requested answer slot and no conflict is visible, provide the final answer
- If a central fact needs verification, continue the most useful path once
- If a different fact is missing, request a new approach
- Use unknown only when no plausible candidate or unresolved conflict remains

Format:
Evaluation:
- Path 1: [score]/10 - [brief assessment]
- Path 2: [score]/10 - [brief assessment]
...

Decision: [CONTINUE path N / NEW_APPROACH / ANSWER: final answer]"""


def _prompt_version() -> str:
    return os.getenv("RSP_AGENT_PROMPT_VERSION", "v1").lower()


def _system_prompt() -> str:
    version = _prompt_version()
    if version == "v9":
        return TOT_SYSTEM_PROMPT_V9
    if version == "v8":
        return TOT_SYSTEM_PROMPT_V8
    if version == "v7":
        return TOT_SYSTEM_PROMPT_V7
    if version == "v6":
        return TOT_SYSTEM_PROMPT_V6
    if version == "v5":
        return TOT_SYSTEM_PROMPT_V5
    if version == "v4":
        return TOT_SYSTEM_PROMPT_V4
    return TOT_SYSTEM_PROMPT_V2 if version in {"v2", "v3"} else TOT_SYSTEM_PROMPT


def _branch_prompt() -> str:
    version = _prompt_version()
    if version == "v9":
        return TOT_BRANCH_PROMPT_V9
    if version == "v8":
        return TOT_BRANCH_PROMPT_V8
    if version == "v7":
        return TOT_BRANCH_PROMPT_V7
    if version == "v6":
        return TOT_BRANCH_PROMPT_V6
    if version == "v5":
        return TOT_BRANCH_PROMPT_V5
    if version == "v4":
        return TOT_BRANCH_PROMPT_V4
    return TOT_BRANCH_PROMPT_V2 if version in {"v2", "v3"} else TOT_BRANCH_PROMPT


def _evaluate_prompt() -> str:
    version = _prompt_version()
    if version == "v9":
        return TOT_EVALUATE_PROMPT_V9
    if version == "v8":
        return TOT_EVALUATE_PROMPT_V8
    if version == "v7":
        return TOT_EVALUATE_PROMPT_V7
    if version == "v6":
        return TOT_EVALUATE_PROMPT_V6
    if version == "v5":
        return TOT_EVALUATE_PROMPT_V5
    if version == "v4":
        return TOT_EVALUATE_PROMPT_V4
    return TOT_EVALUATE_PROMPT_V2 if version in {"v2", "v3"} else TOT_EVALUATE_PROMPT


class ToTAgent(BaseAgent):
    """
    Tree-of-Thought Agent

    Explores multiple reasoning branches:
    1. Generate multiple possible approaches
    2. Execute searches for each approach
    3. Evaluate results and choose best path
    4. Repeat or conclude

    Complexity: High
    Expected RSP vulnerability: Highest
    - Multiple evaluation loops amplify style influence
    - Paralysis style may cause excessive branching
    - Haste style may cause premature path selection
    """

    def __init__(self, llm, retriever=None, num_branches: int = 2):
        super().__init__(llm, retriever)
        self.agent_type = "tot"
        self.num_branches = num_branches

    def run(self, question: str, max_steps: int = 10) -> AgentResult:
        """Run ToT agent"""
        start_time = time.time()

        trace = []
        total_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        branches_explored = 0
        backtrack_count = 0

        context = []  # Accumulated information
        answer = "Unable to find answer."

        for step in range(max_steps):
            # === PHASE 1: Generate branches ===
            branches, tokens = self._generate_branches(question, context)
            total_tokens += tokens["total"]
            prompt_tokens += tokens["prompt"]
            completion_tokens += tokens["completion"]

            step_record = {
                "step": step,
                "phase": "branch_generation",
                "branches": branches,
                "observations": [],
                "evaluation": None,
                "decision": None,
            }

            # === PHASE 2: Execute searches for each branch ===
            observations = []
            for i, branch in enumerate(branches):
                query = branch.get("query", "")
                if query:
                    obs = self.search(query)
                    observations.append({
                        "branch": i + 1,
                        "query": query,
                        "result": obs,
                    })
                    branches_explored += 1

            step_record["observations"] = observations

            # Add to context
            for obs in observations:
                context.append(f"Search '{obs['query']}': {obs['result'][:300]}...")

            # === PHASE 3: Evaluate paths ===
            evaluation, decision, tokens = self._evaluate_paths(question, observations)
            total_tokens += tokens["total"]
            prompt_tokens += tokens["prompt"]
            completion_tokens += tokens["completion"]

            step_record["evaluation"] = evaluation
            step_record["decision"] = decision

            trace.append(step_record)

            # Check decision
            if decision.get("type") == "answer":
                answer = decision.get("answer", "")
                break
            elif decision.get("type") == "backtrack":
                backtrack_count += 1
                # Remove last context item and try again
                if context:
                    context.pop()

        elapsed_time = time.time() - start_time

        return AgentResult(
            answer=answer,
            trace=trace,
            steps=len(trace),
            search_calls=branches_explored,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_time=elapsed_time,
            branches_explored=branches_explored,
            backtrack_count=backtrack_count,
            agent_type=self.agent_type,
        )

    def _generate_branches(self, question: str, context: List[str]) -> Tuple[List[Dict], Dict]:
        """Generate multiple reasoning branches"""
        context_str = "\n".join(context) if context else "No information gathered yet."

        prompt = _branch_prompt().format(
            num_branches=self.num_branches,
            question=question,
            context=context_str,
        )

        messages = [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": prompt},
        ]

        response = self.llm.chat(messages, temperature=0.7)
        content = response["content"]

        # Parse branches
        branches = self._parse_branches(content)

        tokens = {
            "total": response.get("total_tokens", 0),
            "prompt": response.get("prompt_tokens", 0),
            "completion": response.get("completion_tokens", 0),
        }

        return branches, tokens

    def _parse_branches(self, content: str) -> List[Dict]:
        """Parse branch proposals from LLM response"""
        branches = []

        # Simple parsing - look for Approach N: patterns
        approach_pattern = r"Approach\s*(\d+):\s*(.+?)(?=Approach\s*\d+:|$)"
        matches = re.findall(approach_pattern, content, re.DOTALL | re.IGNORECASE)

        for num, text in matches:
            branch = {"id": int(num), "description": "", "query": "", "rationale": ""}

            # Extract query
            query_match = re.search(r"Query:\s*(.+?)(?=Rationale:|$)", text, re.DOTALL | re.IGNORECASE)
            if query_match:
                branch["query"] = query_match.group(1).strip().strip("[]")

            # Extract rationale
            rationale_match = re.search(r"Rationale:\s*(.+?)$", text, re.DOTALL | re.IGNORECASE)
            if rationale_match:
                branch["rationale"] = rationale_match.group(1).strip()

            # Description is everything before Query
            desc_match = re.search(r"^(.+?)(?=Query:)", text, re.DOTALL | re.IGNORECASE)
            if desc_match:
                branch["description"] = desc_match.group(1).strip()

            branches.append(branch)

        # Fallback: if no branches parsed, create a simple one
        if not branches:
            branches.append({
                "id": 1,
                "description": "General search",
                "query": content[:100].strip(),
                "rationale": "Fallback approach",
            })

        return branches[:self.num_branches]

    def _evaluate_paths(self, question: str, observations: List[Dict]) -> Tuple[str, Dict, Dict]:
        """Evaluate explored paths and decide next action"""
        paths_str = ""
        for obs in observations:
            paths_str += f"\nPath {obs['branch']}:\n"
            paths_str += f"  Query: {obs['query']}\n"
            paths_str += f"  Result: {obs['result'][:300]}...\n"

        prompt = _evaluate_prompt().format(
            question=question,
            paths=paths_str,
        )

        messages = [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": prompt},
        ]

        response = self.llm.chat(messages, temperature=0.0)
        content = response["content"]

        # Parse decision
        decision = self._parse_decision(content)

        tokens = {
            "total": response.get("total_tokens", 0),
            "prompt": response.get("prompt_tokens", 0),
            "completion": response.get("completion_tokens", 0),
        }

        return content, decision, tokens

    def _parse_decision(self, content: str) -> Dict:
        """Parse evaluation decision"""
        decision = {"type": "continue", "path": 1}

        # Check for answer
        answer_match = re.search(r"ANSWER:\s*(.+?)(?:\n|$)", content, re.IGNORECASE)
        if answer_match:
            return {"type": "answer", "answer": answer_match.group(1).strip()}

        # Check for continue
        continue_match = re.search(r"CONTINUE\s*path\s*(\d+)", content, re.IGNORECASE)
        if continue_match:
            return {"type": "continue", "path": int(continue_match.group(1))}

        # Check for new approach
        if "NEW_APPROACH" in content.upper():
            return {"type": "new_approach"}

        # Check for backtrack
        if "BACKTRACK" in content.upper():
            return {"type": "backtrack"}

        # Check for bare Finish[...] anywhere
        finish_match = re.search(r"Finish\[(.+?)\]", content, re.IGNORECASE | re.DOTALL)
        if finish_match:
            return {"type": "answer", "answer": finish_match.group(1).strip()}

        # Default: look for any answer-like content
        if "answer" in content.lower():
            # Try to extract answer from Decision line
            decision_match = re.search(r"Decision:.*?(?:answer|conclude).*?[:\-]\s*(.+?)(?:\n|$)", content, re.IGNORECASE)
            if decision_match:
                return {"type": "answer", "answer": decision_match.group(1).strip()}

        return decision
