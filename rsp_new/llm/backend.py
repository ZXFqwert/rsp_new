"""
LLM backend for ESP experiments.

Provides a unified chat interface supporting both the ``openai`` SDK and a
stdlib-only HTTP fallback.  Transient upstream errors (503, 429, timeouts) are
retried automatically with exponential back-off.
"""

import os
import random
import time
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Model tier aliases — maps short names used in CLI to actual model IDs
# ---------------------------------------------------------------------------

MODEL_TIERS: Dict[str, str] = {
    # Strong tier
    "gpt-5.1":       "gpt-5.1",
    "strong":        "gpt-5.1",
    # Mid tier
    "gpt-4o-mini":   "gpt-4o-mini",
    "mid":           "gpt-4o-mini",
    # Weak tier
    "gpt-4.1-nano":  "gpt-4.1-nano",
    "weak":          "gpt-4.1-nano",
    # Smoke test (cheap)
    "gpt-5.4-mini":  "gpt-5.4-mini",
    "smoke":         "gpt-5.4-mini",
}


def get_model_name(alias: str) -> str:
    """Resolve a model alias (e.g. 'strong') to an actual model name."""
    return MODEL_TIERS.get(alias, alias)


# ---------------------------------------------------------------------------
# .env loader (no external dependency)
# ---------------------------------------------------------------------------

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

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
    "Accept": "application/json",
}


def _uses_openclaudecode(model: str) -> bool:
    return model in {"gpt-5.4-mini"}


# ---------------------------------------------------------------------------
# LLMBackend
# ---------------------------------------------------------------------------

class LLMBackend:
    """OpenAI-compatible chat backend with automatic retry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 120,
    ):
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.1")
        if _uses_openclaudecode(self.model):
            self.api_key = api_key or os.getenv("OPENCLAUDECODE_API_KEY") or os.getenv("OPENAI_API_KEY")
            self.api_base = api_base or os.getenv("OPENCLAUDECODE_API_BASE") or os.getenv("OPENAI_API_BASE")
        else:
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            self.api_base = api_base or os.getenv("OPENAI_API_BASE")
        self.timeout = timeout

        if not self.api_key:
            raise ValueError("API key not found. Set OPENAI_API_KEY environment variable.")

        try:
            from openai import OpenAI
            if self.api_base:
                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.api_base,
                    timeout=self.timeout,
                    default_headers=DEFAULT_HEADERS,
                )
            else:
                self.client = OpenAI(
                    api_key=self.api_key,
                    timeout=self.timeout,
                    default_headers=DEFAULT_HEADERS,
                )
        except ImportError:
            self.client = None

    # ---- transient-error handling ----------------------------------------

    def _is_transient_error(self, error: Exception) -> bool:
        err_msg = str(error).lower()
        status_code = getattr(error, "status_code", None)
        if status_code in {408, 409, 429, 500, 502, 503, 504}:
            return True
        retryable_markers = [
            "503", "502", "500", "504", "429",
            "rate limit", "timeout", "timed out", "connection",
            "temporarily unavailable", "service unavailable",
            "server error", "upstream_error", "unavailable_model",
            "unknown model", "empty llm response",
        ]
        return any(m in err_msg for m in retryable_markers)

    def _sleep_before_retry(self, attempt: int, reason: str) -> None:
        wait_time = min(60, 5 * (2 ** attempt)) + random.uniform(0, 1.5)
        print(f"  [WARNING] {reason}. Retrying in {wait_time:.1f}s...")
        time.sleep(wait_time)

    # ---- stdlib HTTP fallback --------------------------------------------

    def _chat_http(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        retries: int,
        **kwargs,
    ) -> Dict[str, Any]:
        if not self.api_base:
            raise ImportError("openai package not installed and OPENAI_API_BASE is not set.")

        url = f"{self.api_base.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }

        for attempt in range(retries):
            try:
                request = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        **DEFAULT_HEADERS,
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))

                content = data["choices"][0]["message"].get("content")
                if content is None:
                    raise RuntimeError("Empty LLM response content")
                usage = data.get("usage") or {}
                return {
                    "content": content,
                    "total_tokens": usage.get("total_tokens", 0),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "model": model,
                }
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                if self._is_transient_error(e) or self._is_transient_error(Exception(err_body)):
                    if attempt < retries - 1:
                        self._sleep_before_retry(attempt, f"Transient LLM HTTP error: {e.code}")
                        continue
                raise RuntimeError(f"LLM HTTP error {e.code}: {err_body[:500]}") from e
            except Exception as e:
                if self._is_transient_error(e) and attempt < retries - 1:
                    self._sleep_before_retry(attempt, f"Transient LLM error: {str(e)[:120]}")
                    continue
                if attempt == retries - 1:
                    raise

        return {"content": "Error: Max retries exceeded.", "total_tokens": 0}

    # ---- main chat method ------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        retries: int = 6,
        **kwargs,
    ) -> Dict[str, Any]:
        """Send a chat completion request with retry handling."""
        model = model or self.model

        if self.client is None:
            return self._chat_http(messages, model, temperature, max_tokens, retries, **kwargs)

        import openai

        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
                content = response.choices[0].message.content
                if content is None:
                    raise RuntimeError("Empty LLM response content")

                usage = response.usage
                return {
                    "content": content,
                    "total_tokens": usage.total_tokens if usage else 0,
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    "model": model,
                }
            except Exception as e:
                if self._is_transient_error(e) and attempt < retries - 1:
                    self._sleep_before_retry(attempt, f"Transient LLM SDK error: {str(e)[:120]}")
                    continue
                if attempt == retries - 1:
                    raise

        return {"content": "Error: Max retries exceeded.", "total_tokens": 0}


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def get_llm_backend(model: Optional[str] = None, **kwargs) -> LLMBackend:
    """Create an LLMBackend instance with the given model."""
    return LLMBackend(model=model, **kwargs)
