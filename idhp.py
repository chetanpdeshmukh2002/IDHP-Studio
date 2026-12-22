"""Intent-Driven Hybrid Prompting top-level compatibility module.

This module re-exports the modular components from the `idhp` package.
"""
from __future__ import annotations

from idhp import (
    FORMATS,
    INTENTS,
    TONES,
    GeminiClient,
    HistoryStore,
    HybridRouter,
    IDHPEngine,
    LLMConfigError,
    LLMError,
    LLMExecutionError,
    OptimizationOptions,
    PromptSpec,
    PromptValidator,
    QualityCheck,
    ResearchEvaluator,
    RoutingResult,
    build_optimized_prompt,
    detect_domain,
    detect_output_format,
    extract_constraints,
    extract_length_spec,
    extract_prompt_spec,
)

__all__ = [
    "IDHPEngine",
    "PromptSpec",
    "OptimizationOptions",
    "HybridRouter",
    "RoutingResult",
    "GeminiClient",
    "HistoryStore",
    "ResearchEvaluator",
    "PromptValidator",
    "QualityCheck",
    "INTENTS",
    "FORMATS",
    "TONES",
    "detect_output_format",
    "detect_domain",
    "extract_constraints",
    "extract_length_spec",
    "extract_prompt_spec",
    "build_optimized_prompt",
    "LLMError",
    "LLMConfigError",
    "LLMExecutionError",
]
