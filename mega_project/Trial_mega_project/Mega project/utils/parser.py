"""Small parsing helpers for LLM and fallback outputs."""

from __future__ import annotations

import json
import re
from typing import Any

import yaml


def extract_json(text: str, default: Any) -> Any:
    """Parse JSON from a model response, including fenced blocks."""
    if not text:
        return default

    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\[.*\]|\{.*\})", cleaned, re.DOTALL)
        if not match:
            return default
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return default


def to_yaml(data: Any) -> str:
    """Convert Python data to readable YAML."""
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=False)


def from_yaml(text: str) -> Any:
    """Parse YAML with a safe fallback."""
    try:
        return yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return {}
