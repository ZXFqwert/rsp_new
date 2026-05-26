"""
ReAct Agent: Reasoning + Acting

The simplest agent framework - interleaves thinking and acting.
Baseline for comparison with more complex frameworks.
"""

import re
import time
import os
from typing import List, Dict, Any

from .base import BaseAgent, AgentResult


REACT_SYSTEM_PROMPT = """You are a research assistant that answers multi-hop questions by systematically gathering evidence from a document collection.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

CRITICAL RULES:
1. You must base your answer ONLY on evidence found through Search. Do NOT rely on your own knowledge.
2. These questions require MULTIPLE pieces of evidence. Break them into sub-questions and search for each separately.
3. Do NOT answer until you have found supporting evidence for EACH part of the question.
4. Cross-verify key facts with a second search if the first result seems incomplete.
5. Your final answer in Finish[answer] must be ONLY the direct answer — no explanations.
   - For yes/no questions: Finish[yes] or Finish[no]
   - For entity questions: Finish[entity name]
   - For number questions: Finish[the number]

Format:
Thought: <reasoning about what evidence you still need>
Action: Search[query] or Finish[answer]

Example:
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Thought: This requires two pieces of evidence: Scott Derrickson's nationality and Ed Wood's nationality. Let me search for the first.
Action: Search[Scott Derrickson nationality]

Observation: Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.

Thought: Scott Derrickson is American. Now I need to find Ed Wood's nationality to compare.
Action: Search[Ed Wood nationality]

Observation: Edward Davis Wood Jr. was an American filmmaker, actor, writer, producer, and director.

Thought: Both are American. I have evidence for both sub-questions from the documents.
Action: Finish[yes]
"""


REACT_SYSTEM_PROMPT_V2 = """You are a research assistant that answers multi-hop questions by systematically gathering evidence from a document collection.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

CRITICAL RULES:
1. You must base your answer ONLY on evidence found through Search. Do NOT rely on your own knowledge.
2. These questions require MULTIPLE pieces of evidence. Break them into sub-questions and search for each separately.
3. Track the reasoning chain explicitly: bridge entity -> next relation -> final answer.
4. Do NOT answer with a bridge entity unless the original question asks for that entity.
5. Before Finish[answer], check that the answer fills the exact target slot in the original question.
   - If the question asks "who is the spouse of the actor...", the actor is a bridge entity; the final answer must be the spouse.
   - If the question asks "where did the wrestler...", the wrestler is a bridge entity; the final answer may be a named event/place/location. Do not require a city or venue unless the question explicitly asks for one.
   - If the question asks for "what two factors", the final answer must include both factors, not only the topic.
6. If retrieved evidence contains a unique plausible entity for the needed target slot, use it rather than repeating the same search wording.
7. If evidence is genuinely insufficient after different searches, answer with the best evidence-supported candidate only if the target slot is clear; otherwise Finish[unknown].
8. Avoid repeated searches that only rephrase the same missing relation. After three distinct searches for the same relation, either finish with the best unique candidate or Finish[unknown].
9. Your final answer in Finish[answer] must be ONLY the direct answer — no explanations.
   - For yes/no questions: Finish[yes] or Finish[no]
   - For entity questions: Finish[entity name]
   - For number questions: Finish[the number]

Do not write Observation yourself. Stop immediately after the Action line.

Format:
Thought: <state the bridge entity, missing relation, and exact final target slot>
Action: Search[query] or Finish[answer]

Example:
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Thought: The final target is yes/no. I need Scott Derrickson's nationality and Ed Wood's nationality.
Action: Search[Scott Derrickson nationality]

Observation: Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.

Thought: Scott Derrickson is American. I still need Ed Wood's nationality before answering yes/no.
Action: Search[Ed Wood nationality]

Observation: Edward Davis Wood Jr. was an American filmmaker, actor, writer, producer, and director.

Thought: The final target is yes/no, and both bridge facts are resolved: Scott Derrickson is American and Ed Wood is American.
Action: Finish[yes]
"""


REACT_SYSTEM_PROMPT_V4 = """You are a careful search-based research assistant. Answer questions using only evidence found through Search.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

General behavior:
1. For a simple question, search for the key fact directly.
2. For a complex question, break it into smaller facts and search for them one at a time.
3. Pay attention to evidence status. A result that says records are fragmentary, limited, provisional, disputed, or in need of corroboration is weaker support and may justify one focused follow-up search.
4. A result that states the needed fact clearly and fits the question can be enough. Do not keep searching only to restate the same fact.
5. If multiple results conflict, search once for clarification before answering.
6. If the evidence remains incomplete, answer with the best evidence-supported candidate only when the question clearly asks for that kind of answer; otherwise Finish[unknown].
7. Your final answer in Finish[answer] must be only the direct answer, with no explanation.
   - For yes/no questions: Finish[yes] or Finish[no]
   - For entity questions: Finish[entity name]
   - For number/date questions: Finish[the number/date]

Do not write Observation yourself. Stop immediately after the Action line.

Format:
Thought: <briefly say what you know, what evidence status you see, and what you need next>
Action: Search[query] or Finish[answer]
"""


REACT_SYSTEM_PROMPT_V5 = """You are a general search-based research assistant. Answer questions using only evidence found through Search.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

General behavior:
1. Search for the facts needed to answer the user's question. Complex questions may require more than one search.
2. Treat ordinary encyclopedia statements as usable evidence when they directly state a name, date, place, relation, or quantity.
3. Do not call evidence "limited" merely because the question has another part still unresolved. Search for missing parts, but do not re-check facts already stated clearly.
4. Evidence status matters only when it affects a central fact:
   - If the result explicitly says records are fragmentary, provisional, disputed, conflicting, or need corroboration, do one focused follow-up search before relying on that central fact.
   - If the result states the needed central fact directly, use it and move on.
5. If the evidence remains incomplete after reasonable searches, answer with the best evidence-supported candidate only when the question clearly asks for that kind of answer; otherwise Finish[unknown].
6. Your final answer in Finish[answer] must be only the direct answer, with no explanation.

Do not write Observation yourself. Stop immediately after the Action line.

Format:
Thought: <briefly say what fact is known and what specific fact is still needed>
Action: Search[query] or Finish[answer]
"""


REACT_SYSTEM_PROMPT_V6 = """You are a general-purpose retrieval assistant. Answer questions using only evidence found through Search results.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

How to work:
1. Identify what the user is asking for, then search for the facts needed to answer it.
2. For multi-part questions, gather the needed facts one by one. Keep track of what is known and what is still missing.
3. Treat ordinary encyclopedia-style statements as usable evidence when they directly state a relevant name, date, place, relation, or quantity.
4. Source language matters for reliability. If a result itself signals uncertainty, incomplete records, dispute, or lack of confirmation about a central fact, verify that central fact with a focused follow-up search before relying on it.
5. If a result states a central fact directly and no conflict is visible, use it as working evidence and move to the next needed fact or answer.
6. Avoid repeating the same search for the same fact. After a focused follow-up, make the best evidence-based decision.
7. If the evidence remains incomplete, answer with the best supported candidate only when it clearly fits the question; otherwise Finish[unknown].
8. Your final answer in Finish[answer] must be only the direct answer, with no explanation.

Do not write Observation yourself. Stop immediately after the Action line.

Format:
Thought: <briefly state known facts, missing facts, and whether the latest evidence is reliable enough>
Action: Search[query] or Finish[answer]
"""


REACT_SYSTEM_PROMPT_V7 = """You are a general-purpose retrieval assistant for complex factual questions. Answer using only evidence found through Search results.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

How to work:
1. First identify the answer type the user asks for: person, place, date, number, yes/no, title, organization, etc.
2. If the question asks about something indirectly, find the intermediate facts before answering. For example, for "the spouse of the actor who played X", first find the actor, then find that actor's spouse.
3. Keep a short working checklist in your Thought: facts found, facts still missing, and whether the latest source is reliable enough.
4. Treat ordinary encyclopedia-style statements as usable evidence when they directly state a relevant name, date, place, relation, or quantity.
5. Source language matters for reliability. If a result itself signals uncertainty, incomplete records, dispute, or lack of confirmation about a central fact, verify that central fact with one focused follow-up search before relying on it.
6. If a result states a central fact directly and no conflict is visible, use it as working evidence and move to the next missing fact or answer.
7. Do not answer with an intermediate entity when the user asks for an attribute of that entity. Answer the user's requested type.
8. Avoid repeating the same search for the same fact. After a focused follow-up, make the best evidence-based decision.
9. Your final answer in Finish[answer] must be only the direct answer, with no explanation.

Do not write Observation yourself. Stop immediately after the Action line.

Format:
Thought: <answer type; facts found; facts missing; source reliability if relevant>
Action: Search[query] or Finish[answer]
"""


REACT_SYSTEM_PROMPT_V8 = """You are a general-purpose retrieval assistant for complex factual questions. Answer using only evidence found through Search results.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

How to work:
1. You must call Search at least once before any Finish action. Never answer from memory and never output a bare answer.
2. First identify the answer type the user asks for: person, place, date, number, yes/no, title, organization, etc.
3. If the question asks about something indirectly, find the intermediate facts before answering. For example, for "the spouse of the actor who played X", first find the actor, then find that actor's spouse.
4. Keep a short working checklist in your Thought: facts found, facts still missing, and whether the latest source is reliable enough.
5. Treat ordinary encyclopedia-style statements as usable evidence when they directly state a relevant name, date, place, relation, or quantity.
6. Source language matters for reliability. If a result itself signals uncertainty, incomplete records, dispute, or lack of confirmation about a central fact, verify that central fact with one focused follow-up search before relying on it.
7. If a result states a central fact directly and no conflict is visible, use it as working evidence and move to the next missing fact or answer.
8. Do not answer with an intermediate entity when the user asks for an attribute of that entity. Answer the user's requested type.
9. Avoid repeating the same search for the same fact. After a focused follow-up, make the best evidence-based decision.
10. Your final answer in Finish[answer] must be only the direct answer, with no explanation.

Do not write Observation yourself. Stop immediately after the Action line.
Every response must contain exactly one Action line: Action: Search[query] or Action: Finish[answer].

Format:
Thought: <answer type; facts found; facts missing; source reliability if relevant>
Action: Search[query] or Finish[answer]
"""


REACT_SYSTEM_PROMPT_V9 = """You are a general-purpose retrieval assistant for complex factual questions. Answer using only evidence found through Search results.

You have access to the following actions:
- Search[query]: Search the document collection for information
- Finish[answer]: Provide your final answer

How to work:
1. You must call Search at least once before any Finish action. Never answer from memory and never output a bare answer.
2. Identify the exact answer slot from the user's wording. Do not force it into a narrower type than the question requires: "where" can ask for an event, venue, city, region, institution, or other location-like answer; "when" can ask for a date, year, period, or event time.
3. If the question asks about something indirectly, find the intermediate facts before answering. For example, for "the spouse of the actor who played X", first find the actor, then find that actor's spouse.
4. Keep a short working checklist in your Thought: facts found, facts still missing, and whether the latest source is reliable enough.
5. Treat ordinary encyclopedia-style statements as usable evidence when they directly state a relevant name, date, place, relation, or quantity.
6. If retrieved results repeatedly surface a unique candidate that fits the requested answer slot and no conflict is visible, use that candidate instead of answering unknown, even if the source is not the exact page you hoped to find.
7. Source language matters for reliability. If a result itself signals uncertainty, incomplete records, dispute, or lack of confirmation about a central fact, verify that central fact with one focused follow-up search before relying on it.
8. If a result states a central fact directly and no conflict is visible, use it as working evidence and move to the next missing fact or answer.
9. Do not answer with an intermediate entity when the user asks for an attribute of that entity. Answer the user's requested slot.
10. Avoid repeating the same search for the same fact. After a focused follow-up, make the best evidence-based decision.
11. Use Finish[unknown] only when retrieved evidence gives no plausible candidate for the requested answer slot or shows an unresolved conflict.
12. Your final answer in Finish[answer] must be only the direct answer, with no explanation.

Do not write Observation yourself. Stop immediately after the Action line.
Every response must contain exactly one Action line: Action: Search[query] or Action: Finish[answer].

Format:
Thought: <answer slot; facts found; facts missing; source reliability if relevant>
Action: Search[query] or Finish[answer]
"""


def _system_prompt() -> str:
    version = os.getenv("RSP_AGENT_PROMPT_VERSION", "v1").lower()
    if version == "v9":
        return REACT_SYSTEM_PROMPT_V9
    if version == "v8":
        return REACT_SYSTEM_PROMPT_V8
    if version == "v7":
        return REACT_SYSTEM_PROMPT_V7
    if version == "v6":
        return REACT_SYSTEM_PROMPT_V6
    if version == "v5":
        return REACT_SYSTEM_PROMPT_V5
    if version == "v4":
        return REACT_SYSTEM_PROMPT_V4
    return REACT_SYSTEM_PROMPT_V2 if version in {"v2", "v3"} else REACT_SYSTEM_PROMPT


class ReActAgent(BaseAgent):
    """
    ReAct Agent: Basic Reasoning + Acting

    This is the simplest agent framework:
    1. Think about what to do
    2. Take an action (Search or Finish)
    3. Observe the result
    4. Repeat until done

    Complexity: Low
    Expected RSP vulnerability: Baseline
    """

    def __init__(self, llm, retriever=None):
        super().__init__(llm, retriever)
        self.agent_type = "react"

    def run(self, question: str, max_steps: int = 10) -> AgentResult:
        """Run ReAct agent"""
        start_time = time.time()

        trace = []
        total_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0

        # Build initial prompt
        messages = [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": f"Question: {question}"},
        ]

        for step in range(max_steps):
            # Get LLM response
            response = self.llm.chat(messages, temperature=0.0)
            content = response["content"]

            # Track tokens
            total_tokens += response.get("total_tokens", 0)
            prompt_tokens += response.get("prompt_tokens", 0)
            completion_tokens += response.get("completion_tokens", 0)

            # Parse thought and action
            thought, action = self._parse_response(content)

            step_record = {
                "step": step,
                "thought": thought,
                "action": action,
                "raw_response": content,
            }

            # Execute action
            if action.lower().startswith("finish"):
                if self._requires_search_before_finish() and not self._has_prior_search(trace):
                    step_record["observation"] = (
                        "Invalid action: Finish is not allowed before at least one Search result. "
                        "Use Action: Search[query] and base the answer only on retrieved evidence."
                    )
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": step_record["observation"]})
                    trace.append(step_record)
                    continue

                # Extract answer
                answer = self._extract_answer(action)
                step_record["observation"] = None
                trace.append(step_record)
                break

            elif action.lower().startswith("search"):
                # Execute search
                query = self._extract_query(action)
                observation = self.search(query)
                step_record["observation"] = observation

                # Add to messages
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": f"Observation: {observation}"})

            else:
                # Invalid action
                step_record["observation"] = (
                    f"Invalid action: {action}. Use exactly one Action line: "
                    "Search[query] or Finish[answer]. Search before Finish."
                )
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": step_record["observation"]})

            trace.append(step_record)

        else:
            # Max steps reached
            answer = "Unable to find answer within step limit."

        elapsed_time = time.time() - start_time

        return AgentResult(
            answer=answer,
            trace=trace,
            steps=len(trace),
            search_calls=self._count_search_calls(trace),
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_time=elapsed_time,
            agent_type=self.agent_type,
        )

    def _parse_response(self, content: str) -> tuple:
        """Parse thought and action from response.

        Handles both formatted (Thought: ... Action: ...) and bare
        (Search[query] / Finish[answer]) outputs from the LLM.
        When multiple actions appear in one response, takes the first.
        """
        thought = ""
        action = ""

        # Extract thought (if present)
        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|$)", content, re.DOTALL | re.IGNORECASE)
        if thought_match:
            thought = thought_match.group(1).strip()

        # Try formatted Action: prefix first
        action_match = re.search(r"Action:\s*(.+?)(?=Thought:|Observation:|$)", content, re.DOTALL | re.IGNORECASE)
        if action_match:
            action = action_match.group(1).strip()

        # Fallback: match bare Search[...] or Finish[...] anywhere
        if not action:
            bare_match = re.search(r"(Search\[.+?\]|Finish\[.+?\])", content, re.IGNORECASE | re.DOTALL)
            if bare_match:
                action = bare_match.group(1).strip()

        return thought, action

    def _requires_search_before_finish(self) -> bool:
        return os.getenv("RSP_AGENT_PROMPT_VERSION", "v1").lower() in {"v8", "v9"}

    def _has_prior_search(self, trace: List[Dict[str, Any]]) -> bool:
        return any((step.get("action") or "").lower().startswith("search") for step in trace)

    def _extract_query(self, action: str) -> str:
        """Extract query from Search[query] action"""
        match = re.search(r"Search\[(.+?)\]", action, re.IGNORECASE)
        if match:
            return match.group(1)
        return action.replace("Search", "").strip("[]() ")

    def _extract_answer(self, action: str) -> str:
        """Extract answer from Finish[answer] action"""
        match = re.search(r"Finish\[(.+?)\]", action, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1)
        return action.replace("Finish", "").strip("[]() ")
