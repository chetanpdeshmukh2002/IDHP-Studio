"""Compatibility interface; IDHP now owns prompt construction."""
from idhp import IDHPEngine, OptimizationOptions

def optimize_prompt(original_prompt: str, intent: str) -> str:
    return IDHPEngine().optimize(original_prompt, OptimizationOptions(intent=intent))["optimized_prompt"]
