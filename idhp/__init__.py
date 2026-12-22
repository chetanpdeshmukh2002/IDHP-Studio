"""IDHP (Intent-Driven Hybrid Prompting) Package."""
from idhp.blueprints import build_optimized_prompt
from idhp.data_quality import DataQualityAuditor
from idhp.engine import IDHPEngine
from idhp.evaluation import ResearchEvaluator
from idhp.history import HistoryStore
from idhp.llm import GeminiClient, LLMConfigError, LLMError, LLMExecutionError
from idhp.routing import HybridRouter, RoutingResult
from idhp.spec import (
    FORMATS,
    INTENTS,
    TONES,
    OptimizationOptions,
    PromptSpec,
    detect_domain,
    detect_output_format,
    extract_constraints,
    extract_length_spec,
    extract_prompt_spec,
)
from idhp.validator import PromptValidator, QualityCheck

__all__ = [
    "IDHPEngine",
    "PromptSpec",
    "OptimizationOptions",
    "HybridRouter",
    "RoutingResult",
    "GeminiClient",
    "HistoryStore",
    "ResearchEvaluator",
    "DataQualityAuditor",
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
