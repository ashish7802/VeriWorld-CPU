"""Best-effort $0 failover router for VeriWorld synthesis."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import httpx


@dataclass(frozen=True, slots=True)
class RouterResponse:
    text: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def propose_patches(
    prompt: str,
    n: int = 4,
    mode: Literal["free_api", "local_lfm3", "local_bitnet"] = "free_api",
) -> list[RouterResponse]:
    """Try providers in priority order and return up to n bounded patch responses."""
    del n
    if mode == "local_lfm3":
        return _openai_compatible(
            "http://127.0.0.1:9931/v1",
            os.getenv("LOCAL_LFM3_MODEL", "LFM3"),
            prompt,
            "local_lfm3",
        )
    if mode == "local_bitnet":
        return _openai_compatible(
            "http://127.0.0.1:8888/v1",
            os.getenv("LOCAL_BITNET_MODEL", "BitNet"),
            prompt,
            "local_bitnet",
        )

    google_key = os.getenv("GEMINI_API_KEY")
    if google_key:
        try:
            from google import genai

            client = genai.Client(api_key=google_key)
            result = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
                config={"thinking_level": "low"},
            )
            return [RouterResponse(result.text or "", "gemini-3.8-flash")]
        except Exception:
            pass

    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            from groq import Groq

            response = Groq(api_key=groq_key).chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            usage = getattr(response, "usage", None)
            return [
                RouterResponse(
                    response.choices[0].message.content or "",
                    "groq:qwen/qwen3.8-27b",
                    getattr(usage, "prompt_tokens", 0),
                    getattr(usage, "completion_tokens", 0),
                )
            ]
        except Exception:
            pass

    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if openrouter_key:
        try:
            response = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {openrouter_key}"},
                json={
                    "model": "google/gemma-4-31b-it:free",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            text = data["choices"][0]["message"]["content"]
            return [RouterResponse(text, "openrouter:google/gemma-4-31b-it:free")]
        except Exception:
            pass

    return _openai_compatible("http://127.0.0.1:9931/v1", "LFM3", prompt, "local_lfm3")


def _openai_compatible(
    base_url: str, model: str, prompt: str, provider: str
) -> list[RouterResponse]:
    try:
        from openai import OpenAI

        response = OpenAI(base_url=base_url, api_key="not-needed").chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        usage = getattr(response, "usage", None)
        return [
            RouterResponse(
                response.choices[0].message.content or "",
                provider,
                getattr(usage, "prompt_tokens", 0),
                getattr(usage, "completion_tokens", 0),
            )
        ]
    except Exception:
        return []
