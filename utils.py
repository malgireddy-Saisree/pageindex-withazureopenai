"""
utils.py — Azure OpenAI helpers for PageIndex.
Loads credentials from .env file automatically.
"""

import json
import os
import re
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load .env file at import time
load_dotenv()


def _get_client() -> AzureOpenAI:
    api_key    = os.getenv("AZURE_OPENAI_API_KEY")
    endpoint   = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")

    if not api_key:
        raise EnvironmentError("AZURE_OPENAI_API_KEY is missing from .env")
    if not endpoint:
        raise EnvironmentError("AZURE_OPENAI_ENDPOINT is missing from .env")

    return AzureOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
    )


def call_azure_openai(
    model: str,
    prompt: str,
    system: str = "You are a helpful assistant.",
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> str:
    client = _get_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def count_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.encoding_for_model("gpt-4o")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def extract_json_from_response(raw: str):
    # Strip markdown fences
    raw = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    for start_char, end_char in [("{", "}"), ("[", "]")]:
        idx = raw.find(start_char)
        if idx == -1:
            continue
        depth = 0
        in_string = False
        escape = False
        for i, ch in enumerate(raw[idx:], start=idx):
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
            if not in_string:
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(raw[idx: i + 1])
                        except json.JSONDecodeError:
                            break
    return raw