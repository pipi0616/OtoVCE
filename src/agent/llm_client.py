"""DeepSeek LLM client — thin wrapper around OpenAI-compatible API.

Uses the OpenAI SDK (DeepSeek is OpenAI-API-compatible).
Reads DEEPSEEK_API_KEY from environment or .env.
"""

from __future__ import annotations
import json
import os
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

# Load .env once at import time
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"   # alias for DeepSeek V3.2 chat


class LLMClient:
    """Tiny client. Use call_json() for structured outputs."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY not set. "
                "Put it in .env or export it."
            )
        self.client = OpenAI(api_key=self.api_key, base_url=DEEPSEEK_BASE_URL)

    def call(self, system: str, user: str,
             temperature: float = 0.1,
             max_tokens: int = 1024) -> str:
        """Plain text completion."""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()

    def call_json(self, system: str, user: str,
                  temperature: float = 0.1,
                  max_tokens: int = 1024,
                  retries: int = 2) -> dict:
        """Completion with JSON output enforcement.

        Retries if the LLM doesn't return valid JSON.
        """
        system_json = system + "\n\nRespond ONLY with valid JSON. No markdown, no prose."
        last_err = None
        for attempt in range(retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_json},
                        {"role": "user",   "content": user},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                raw = resp.choices[0].message.content.strip()
                return json.loads(raw)
            except Exception as e:
                last_err = e
                if attempt < retries:
                    time.sleep(2 ** attempt)
                    continue
        return {"error": f"{type(last_err).__name__}: {str(last_err)[:200]}"}


# ─────────────────────────────────────────────────────────────────────
# Smoke test if run directly
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    client = LLMClient()
    print("Testing DeepSeek connection...")
    out = client.call(
        system="You are a helpful assistant.",
        user="Say 'hello world' in 5 languages, one per line.",
        max_tokens=100,
    )
    print("Response:\n" + out)
