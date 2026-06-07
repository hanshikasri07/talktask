"""
utils.py
--------
Utility helpers for the Voice-to-Workflow suite:
  • transcribe_audio()  – OpenAI Whisper speech-to-text
  • format_json_output() – pretty-print JSON for UI display
  • extract_json_block() – pull a JSON block out of LLM free-text
  • sanitise_filename()  – safe filenames for temp files
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Audio transcription via OpenAI Whisper
# ---------------------------------------------------------------------------

def transcribe_audio(file_bytes: bytes, api_key: str, language: str = "en") -> str:
    """
    Transcribe raw audio bytes using OpenAI Whisper (whisper-1).

    Parameters
    ----------
    file_bytes : Raw bytes from Streamlit's audio recorder or file_uploader.
    api_key    : OpenAI API key.
    language   : BCP-47 language hint (default: 'en').

    Returns
    -------
    Transcribed text string.

    Raises
    ------
    RuntimeError  if the API call fails after retries.
    ValueError    if file_bytes is empty.
    """
    if not file_bytes:
        raise ValueError("audio file_bytes is empty – nothing to transcribe.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "openai package not installed. Run: pip install openai"
        ) from exc

    client = OpenAI(api_key=api_key)

    # Write bytes to a temporary WAV/WebM file so the SDK can read it
    suffix = ".webm"  # Streamlit audio recorder produces webm by default
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    max_retries = 3
    last_error: Optional[Exception] = None

    try:
        for attempt in range(1, max_retries + 1):
            try:
                with open(tmp_path, "rb") as audio_file:
                    response = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=audio_file,
                        language=language,
                        response_format="text",
                    )
                # The SDK returns a plain string when response_format="text"
                return str(response).strip()

            except Exception as exc:
                last_error = exc
                if attempt < max_retries:
                    wait = 2 ** attempt  # exponential back-off
                    time.sleep(wait)
    finally:
        # Always clean up the temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    raise RuntimeError(
        f"Whisper transcription failed after {max_retries} attempts. "
        f"Last error: {last_error}"
    ) from last_error


# ---------------------------------------------------------------------------
# JSON utilities
# ---------------------------------------------------------------------------

def extract_json_block(text: str) -> Optional[dict | list]:
    """
    Attempt to extract a JSON object or array from free-form LLM output.
    Handles fenced code blocks (```json … ```) and bare JSON.

    Returns
    -------
    Parsed Python object, or None if no valid JSON was found.
    """
    # 1) Try fenced JSON block first
    fence_pattern = re.compile(
        r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```",
        re.DOTALL | re.IGNORECASE,
    )
    match = fence_pattern.search(text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # 2) Try the first {...} blob in the text
    brace_pattern = re.compile(r"\{.*\}", re.DOTALL)
    match = brace_pattern.search(text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # 3) Try parsing the whole string as JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def format_json_output(data: Any, indent: int = 2) -> str:
    """
    Return a pretty-printed JSON string from *data*.
    Falls back to str(data) if serialisation fails.
    """
    try:
        if isinstance(data, str):
            parsed = json.loads(data)
            return json.dumps(parsed, indent=indent, ensure_ascii=False)
        return json.dumps(data, indent=indent, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return str(data)


# ---------------------------------------------------------------------------
# Text & display helpers
# ---------------------------------------------------------------------------

def sanitise_filename(name: str, max_length: int = 80) -> str:
    """
    Strip characters that are unsafe in filenames and truncate.
    """
    name = re.sub(r"[^\w\s\-.]", "", name)
    name = re.sub(r"\s+", "_", name).strip("_.")
    return name[:max_length] or "unnamed"


def truncate_text(text: str, max_chars: int = 300, ellipsis: str = "…") -> str:
    """Return *text* truncated to *max_chars*, adding *ellipsis* if cut."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + ellipsis


def build_prompt_context(passages: list[dict]) -> str:
    """
    Convert a list of RAG passages (from query_context) into a single
    formatted string suitable for inclusion in an LLM prompt.
    """
    if not passages:
        return "No additional document context was retrieved."

    lines = ["## Retrieved Document Context\n"]
    for i, p in enumerate(passages, 1):
        score_pct = int(p.get("score", 0) * 100)
        source    = p.get("source", "unknown")
        text      = p.get("text", "").strip()
        lines.append(
            f"### Passage {i}  |  Source: {source}  |  Relevance: {score_pct}%\n"
            f"{text}\n"
        )
    return "\n".join(lines)


def parse_action_items(raw_text: str) -> list[str]:
    """
    Heuristically extract bullet / numbered action items from raw agent output.
    Returns a list of clean strings.
    """
    lines = raw_text.splitlines()
    items: list[str] = []
    pattern = re.compile(r"^[\s]*(?:[-•*]|\d+[.):])\s+(.+)")
    for line in lines:
        m = pattern.match(line)
        if m:
            items.append(m.group(1).strip())
    return items


def timestamp_label() -> str:
    """Return a human-friendly timestamp string like '2024-06-15 14:32:07'."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
