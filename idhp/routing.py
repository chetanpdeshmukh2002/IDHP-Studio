"""Hybrid Intent Router combining Machine Learning with Rule-based heuristics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from idhp.spec import INTENTS


@dataclass
class IntentSuggestion:
    id: str
    label: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "label": self.label, "confidence": round(self.confidence, 4)}


@dataclass
class RoutingResult:
    intent: str
    label: str
    confidence: float
    confidence_tier: str  # "high", "medium", "low"
    routing_source: str  # "manual selection", "hybrid agreement", "trained classifier", "rule fallback"
    has_conflict: bool
    requires_confirmation: bool
    ml_winner: Optional[str]
    rule_winner: str
    top_suggestions: List[IntentSuggestion]
    evidence: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.intent,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "confidence_tier": self.confidence_tier,
            "detector": self.routing_source,
            "routing_source": self.routing_source,
            "has_conflict": self.has_conflict,
            "requires_confirmation": self.requires_confirmation,
            "ml_winner": self.ml_winner,
            "rule_winner": self.rule_winner,
            "suggestions": [s.to_dict() for s in self.top_suggestions],
            "evidence": self.evidence,
        }


class HybridRouter:
    """Combines TF-IDF + Logistic Regression ML classifier with rule-based heuristics."""

    def __init__(self, model_path: Optional[Path] = None):
        self._model_path = model_path or (Path(__file__).resolve().parents[1] / "models" / "intent_classifier.joblib")
        self._classifier = self._load_classifier()

    @property
    def classifier_available(self) -> bool:
        return self._classifier is not None

    def _load_classifier(self):
        if not self._model_path.exists():
            return None
        try:
            from joblib import load
            return load(self._model_path)
        except Exception:
            return None

    def evaluate_rules(self, prompt: str) -> Tuple[str, Dict[str, int]]:
        """Evaluates keyword matches across non-general intent profiles."""
        lower_text = prompt.lower()
        scores = {}
        for name, profile in INTENTS.items():
            if name == "general":
                continue
            matches = sum(1 for kw in profile["keywords"] if kw in lower_text)
            scores[name] = matches

        best_intent = max(scores, key=scores.get)
        rule_winner = best_intent if scores[best_intent] > 0 else "general"
        return rule_winner, scores

    def route(self, prompt: str, forced_intent: str = "auto") -> RoutingResult:
        """
        Executes hybrid intent routing with confidence calibration and conflict detection.
        """
        # 1. Evaluate Rule-based signal
        rule_winner, rule_scores = self.evaluate_rules(prompt)
        total_rule_matches = sum(rule_scores.values()) or 1

        # 2. Evaluate ML signal if available
        ml_winner: Optional[str] = None
        ml_confidence: float = 0.0
        ml_suggestions: List[IntentSuggestion] = []

        if self._classifier is not None:
            try:
                probabilities = self._classifier.predict_proba([prompt])[0]
                classes = [str(c) for c in self._classifier.classes_]
                sorted_indices = sorted(range(len(classes)), key=lambda i: probabilities[i], reverse=True)

                top_idx = sorted_indices[0]
                ml_winner = classes[top_idx]
                ml_confidence = float(probabilities[top_idx])

                for idx in sorted_indices[:3]:
                    c_name = classes[idx]
                    label = INTENTS.get(c_name, {}).get("label", c_name)
                    ml_suggestions.append(
                        IntentSuggestion(id=c_name, label=label, confidence=float(probabilities[idx]))
                    )
            except Exception:
                ml_winner = None
                ml_confidence = 0.0

        # 3. Arbitrate between ML, Rules, and Manual Override
        has_conflict = False
        if forced_intent != "auto" and forced_intent in INTENTS:
            winner = forced_intent
            confidence = 1.0
            routing_source = "manual selection"
        elif self._classifier is not None and ml_winner is not None:
            if rule_winner == ml_winner:
                winner = ml_winner
                confidence = max(ml_confidence, 0.88)
                routing_source = "hybrid agreement"
            elif rule_scores.get(rule_winner, 0) == 0:
                winner = ml_winner
                confidence = ml_confidence
                routing_source = "trained classifier"
            else:
                # Disagreement between strong rule match and ML
                has_conflict = True
                if ml_confidence >= 0.85:
                    winner = ml_winner
                    confidence = ml_confidence
                    routing_source = "trained classifier"
                else:
                    winner = rule_winner
                    confidence = min(0.80, 0.50 + (rule_scores.get(rule_winner, 0) / total_rule_matches) * 0.40)
                    routing_source = "rule fallback"
        else:
            # ML unavailable; rule fallback
            winner = rule_winner
            routing_source = "rule fallback"
            if rule_scores.get(rule_winner, 0) > 0:
                confidence = min(0.85, 0.55 + (rule_scores.get(rule_winner, 0) / total_rule_matches) * 0.35)
            else:
                confidence = 0.50  # General default

        # 4. Determine Confidence Tier
        if confidence >= 0.85:
            confidence_tier = "high"
            requires_confirmation = False
        elif confidence >= 0.60:
            confidence_tier = "medium"
            requires_confirmation = has_conflict
        else:
            confidence_tier = "low"
            requires_confirmation = True

        # If user explicitly forced intent, confirmation is never required
        if forced_intent != "auto":
            requires_confirmation = False
            confidence_tier = "high"

        # 5. Build suggestions if ML was not available
        if not ml_suggestions:
            for name, score in sorted(rule_scores.items(), key=lambda x: x[1], reverse=True)[:3]:
                if score > 0:
                    ml_suggestions.append(
                        IntentSuggestion(
                            id=name,
                            label=INTENTS[name]["label"],
                            confidence=round(score / total_rule_matches, 3),
                        )
                    )
            if not ml_suggestions:
                ml_suggestions.append(
                    IntentSuggestion(id="general", label=INTENTS["general"]["label"], confidence=0.5)
                )

        # 6. Evidence compilation for explainability
        evidence = []
        if ml_winner is not None:
            evidence.append({
                "intent": ml_winner,
                "label": "ML Classifier Prediction",
                "score": round(ml_confidence, 4),
            })
        for name, score in sorted(rule_scores.items(), key=lambda x: x[1], reverse=True)[:3]:
            if score > 0:
                evidence.append({
                    "intent": name,
                    "label": f"Keyword Match ({score} hits)",
                    "score": round(score / total_rule_matches, 3),
                })

        label = INTENTS.get(winner, {}).get("label", "General assistance")

        return RoutingResult(
            intent=winner,
            label=label,
            confidence=confidence,
            confidence_tier=confidence_tier,
            routing_source=routing_source,
            has_conflict=has_conflict,
            requires_confirmation=requires_confirmation,
            ml_winner=ml_winner,
            rule_winner=rule_winner,
            top_suggestions=ml_suggestions,
            evidence=evidence,
        )
