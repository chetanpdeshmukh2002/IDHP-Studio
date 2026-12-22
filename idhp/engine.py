"""Unified IDHP Engine orchestrating hybrid routing, specification extraction, blueprints, validation, generation, and history."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from idhp.blueprints import build_optimized_prompt
from idhp.data_quality import DataQualityAuditor
from idhp.evaluation import ResearchEvaluator
from idhp.history import HistoryStore
from idhp.llm import GeminiClient
from idhp.routing import HybridRouter
from idhp.spec import INTENTS, OptimizationOptions, PromptSpec, extract_prompt_spec
from idhp.validator import PromptValidator


class IDHPEngine:
    """Central orchestration facade for the IDHP Studio system."""

    def __init__(
        self,
        router: Optional[HybridRouter] = None,
        llm_client: Optional[GeminiClient] = None,
        history_store: Optional[HistoryStore] = None,
    ):
        self.router = router or HybridRouter()
        self.llm = llm_client or GeminiClient()
        self.history = history_store or HistoryStore()
        self.evaluator = ResearchEvaluator()
        self.auditor = DataQualityAuditor()

    @property
    def llm_available(self) -> bool:
        return self.llm.is_available

    @property
    def classifier_available(self) -> bool:
        return self.router.classifier_available

    @property
    def intent_catalog(self) -> List[Dict[str, str]]:
        return [{"id": k, "label": v["label"]} for k, v in INTENTS.items() if k != "general"]

    def optimize(
        self,
        prompt: str,
        options: Optional[OptimizationOptions] = None,
        session_id: Optional[str] = None,
        save_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes the full IDHP optimization pipeline:
        1. Hybrid Intent Routing (ML + Rules + Confidence)
        2. PromptSpec Extraction (Task, Audience, Format, Constraints, Context)
        3. Intent-Specific Blueprint Assembly
        4. Optional LLM Refinement (if requested & available)
        5. Quality & Safety Validation
        6. History Persistence
        """
        opts = options or OptimizationOptions()

        # Step 1: Hybrid Intent Routing
        routing_res = self.router.route(prompt, forced_intent=opts.intent)
        intent = routing_res.intent

        # Step 2: Extract structured PromptSpec
        spec = extract_prompt_spec(prompt, opts, detected_intent=intent)

        # Step 3: Build deterministic intent blueprint
        optimized = build_optimized_prompt(spec, intent)
        mode = "deterministic IDHP"

        # Step 4: Optional LLM Refinement
        if opts.use_llm and self.llm_available:
            try:
                optimized = self.llm.refine_prompt(optimized)
                mode = "IDHP + Gemini refinement"
            except Exception:
                # Retain deterministic blueprint gracefully if refinement fails
                mode = "deterministic IDHP (refinement skipped)"

        # Step 5: Structural & Safety Validation
        checks = PromptValidator.validate(optimized, spec, intent)
        quality_score = PromptValidator.calculate_score(checks)

        # Step 6: Local History Persistence
        history_id = None
        if save_history:
            try:
                history_id = self.history.save(
                    original_prompt=prompt,
                    optimized_prompt=optimized,
                    intent=intent,
                    spec=spec.to_dict(),
                    confidence=routing_res.confidence,
                    routing_source=routing_res.routing_source,
                    has_conflict=routing_res.has_conflict,
                    mode=mode,
                    options=opts.__dict__,
                    session_id=session_id,
                    model_name=self.llm.model_name if opts.use_llm else "deterministic",
                )
            except Exception:
                pass

        return {
            "history_id": history_id,
            "optimized_prompt": optimized,
            "intent": routing_res.to_dict(),
            "spec": spec.to_dict(),
            "quality_checks": [c.to_dict() for c in checks],
            "quality_score": quality_score,
            "pipeline": [
                "Hybrid intent detection & arbitration",
                "Structured PromptSpec extraction",
                f"Intent blueprint construction ({intent})",
                "Prompt injection isolation & formatting",
                "Structural & safety quality validation",
            ],
            "mode": mode,
            "llm_available": self.llm_available,
            "evidence": routing_res.evidence,
        }

    def generate(
        self,
        prompt: str,
        original_prompt: Optional[str] = None,
        history_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes answer generation via Gemini and links answer to history.
        """
        res = self.llm.generate_answer(prompt)
        if history_id:
            try:
                self.history.update_answer(
                    record_id=history_id,
                    generated_answer=res["answer"],
                    original_answer=None,
                    model_name=res["model"],
                )
            except Exception:
                pass
        return res

    def compare(
        self,
        original_prompt: str,
        options: Optional[OptimizationOptions] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Optimizes the prompt and runs both original and optimized prompts through Gemini.
        """
        opt_res = self.optimize(original_prompt, options, session_id=session_id, save_history=True)
        comparison = self.llm.compare_prompts(original_prompt, opt_res["optimized_prompt"])

        if opt_res.get("history_id"):
            try:
                self.history.update_answer(
                    record_id=opt_res["history_id"],
                    generated_answer=comparison["idhp"]["answer"],
                    original_answer=comparison["original"]["answer"],
                    model_name=comparison["model"],
                )
            except Exception:
                pass

        return {
            "history_id": opt_res.get("history_id"),
            "optimization": opt_res,
            "comparison": comparison,
        }
