"""LLM integration module using Google GenAI SDK with robust error handling and automatic model fallback."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

# Supported fallback list in order of preference
CANDIDATE_MODELS = [
    "gemini-3.6-flash",
    "gemini-flash-latest",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-1.5-flash",
]


class LLMError(Exception):
    """Base exception for LLM failures."""
    pass


class LLMConfigError(LLMError):
    """Raised when Gemini API key or environment is unconfigured."""
    pass


class LLMExecutionError(LLMError):
    """Raised when generation fails or times out."""
    pass


class GeminiClient:
    """Wrapper around google-genai SDK providing prompt refinement and answer generation."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self._api_key = api_key or os.getenv("GEMINI_API_KEY")
        self._model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        self._client = self._init_client()

    @property
    def is_available(self) -> bool:
        return self._client is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _init_client(self):
        if not self._api_key or self._api_key in ("your_api_key_here", "your-key", ""):
            return None
        try:
            from google import genai
            return genai.Client(api_key=self._api_key)
        except Exception:
            return None

    def _get_model_candidates(self) -> List[str]:
        """Returns candidate models to try in order."""
        models = [self._model_name]
        for m in CANDIDATE_MODELS:
            if m not in models:
                models.append(m)
        return models

    def refine_prompt(self, base_blueprint: str) -> str:
        """Refines a structured IDHP prompt blueprint using Gemini with fallback."""
        if not self.is_available:
            raise LLMConfigError("Gemini API key is not configured.")

        meta_instruction = (
            "You are an expert prompt engineer. You will receive a structured prompt blueprint. "
            "Improve and sharpen its clarity, tone, and technical precision while strictly PRESERVING "
            "all sections, XML tags (<user_task>, <source_context>), requirements, and constraints. "
            "Do NOT remove any sections. Return ONLY the refined prompt text without conversational preamble."
        )

        last_error = None
        for model in self._get_model_candidates():
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=f"{meta_instruction}\n\n{base_blueprint}",
                )
                text = response.text.strip() if (response and response.text) else ""
                if text:
                    self._model_name = model
                    return text
            except Exception as exc:
                last_error = exc
                continue

        if last_error:
            raise LLMExecutionError(f"Gemini prompt refinement failed: {str(last_error)}") from last_error
        return base_blueprint

    def generate_answer(self, prompt: str, system_instruction: Optional[str] = None) -> Dict[str, Any]:
        """
        Executes a prompt through Gemini to produce the final answer deliverable with fallback.
        """
        if not self.is_available:
            raise LLMConfigError("Gemini API is unavailable. Please set GEMINI_API_KEY in .env.")

        start_time = time.perf_counter()
        last_error = None

        for model in self._get_model_candidates():
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                )
                elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
                answer_text = response.text if (response and response.text) else ""

                if answer_text:
                    self._model_name = model
                    return {
                        "answer": answer_text,
                        "latency_ms": elapsed_ms,
                        "model": model,
                        "status": "success",
                    }
            except Exception as exc:
                last_error = exc
                continue

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        if last_error:
            raise LLMExecutionError(f"Generation failed: {str(last_error)}") from last_error
        raise LLMExecutionError("Gemini returned an empty response.")

    def compare_prompts(self, original_prompt: str, idhp_prompt: str) -> Dict[str, Any]:
        """
        Executes both the original and IDHP-optimized prompt to enable side-by-side comparison.
        """
        if not self.is_available:
            raise LLMConfigError("Gemini API is unavailable for comparison.")

        # 1. Generate original answer
        original_res = self.generate_answer(original_prompt)

        # 2. Generate IDHP answer
        idhp_res = self.generate_answer(idhp_prompt)

        return {
            "model": self._model_name,
            "original": {
                "prompt": original_prompt,
                "answer": original_res["answer"],
                "latency_ms": original_res["latency_ms"],
            },
            "idhp": {
                "prompt": idhp_prompt,
                "answer": idhp_res["answer"],
                "latency_ms": idhp_res["latency_ms"],
            },
        }
