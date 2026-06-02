"""Optional LLM setup for Gemini or OpenAI.

The project remains demoable without keys. If a key is present, agents try the
LLM path; otherwise they use local rules.
"""

from __future__ import annotations

import os
from typing import Any


def get_chat_model() -> Any | None:
    provider = os.getenv("LLM_PROVIDER", "fallback").strip().lower()

    try:
        if provider == "gemini" and os.getenv("GOOGLE_API_KEY"):
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2)

        if provider == "openai" and os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    except Exception:
        return None

    return None
