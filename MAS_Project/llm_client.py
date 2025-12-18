# llm_client.py
import os
import json
import re
from typing import Dict, Any, Tuple

try:
    from google import genai  # google-genai
except Exception:
    genai = None


def _safe_json_extract(text: str) -> Dict[str, Any]:
    """
    Tries to parse JSON even if the model wraps it in ```json ... ``` or adds whitespace.
    Returns {} if parsing fails.
    """
    if not text:
        return {}
    text = text.strip()

    # Strip code fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # Try extracting first JSON object substring
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}

    return {}


class LLMClient:
    """
    Shared LLM service for the environment:
    - headline -> {sentiment, risk, summary}
    - cached per headline to avoid repeated API calls
    """

    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name
        self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.active = bool(self.api_key) and (genai is not None)
        self._cache_signal: Dict[str, Dict[str, Any]] = {}

        if self.active:
            # Migration docs: key can be read from env or passed to client. :contentReference[oaicite:3]{index=3}
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None

    def headline_to_signal(self, headline: str) -> Dict[str, Any]:
        """
        Returns:
          sentiment: float in [-1, 1]
          risk: float in [0, 1]
          summary: short text
          source: "gemini" or "fallback"
        """
        if not headline or not isinstance(headline, str):
            return {"sentiment": 0.0, "risk": 0.5, "summary": "empty", "source": "fallback"}

        if headline in self._cache_signal:
            return self._cache_signal[headline]

        if not self.active:
            # Simple fallback heuristic (deterministic)
            h = headline.lower()
            pos = any(w in h for w in ["record", "surge", "beats", "profit", "upgrade", "raises", "growth"])
            neg = any(w in h for w in ["collapse", "bankruptcy", "fraud", "disaster", "downgrade", "misses", "loss"])
            sentiment = (1.0 if pos else 0.0) + (-1.0 if neg else 0.0)
            sentiment = max(-1.0, min(1.0, sentiment))
            out = {"sentiment": sentiment, "risk": 0.6, "summary": "fallback", "source": "fallback"}
            self._cache_signal[headline] = out
            return out

        prompt = f"""
Convert this financial headline into a market signal.

Headline:
{headline}

Return STRICT JSON only (no extra text):
{{
  "sentiment": -1.0 to 1.0,
  "risk": 0.0 to 1.0,
  "summary": "<=10 words"
}}
"""
        try:
            resp = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            data = _safe_json_extract((resp.text or "").strip())

            sentiment = float(data.get("sentiment", 0.0))
            risk = float(data.get("risk", 0.5))
            summary = str(data.get("summary", "n/a"))

            sentiment = max(-1.0, min(1.0, sentiment))
            risk = max(0.0, min(1.0, risk))

            out = {"sentiment": sentiment, "risk": risk, "summary": summary, "source": "gemini"}
            self._cache_signal[headline] = out
            return out

        except Exception:
            out = {"sentiment": 0.0, "risk": 0.5, "summary": "api error", "source": "fallback"}
            self._cache_signal[headline] = out
            return out
