"""Flask application entry point for IDHP Studio with research evaluation & generation APIs."""
from __future__ import annotations

import os
from pathlib import Path
from flask import Flask, Response, jsonify, render_template, request
from dotenv import load_dotenv

from idhp import (
    IDHPEngine,
    LLMConfigError,
    LLMExecutionError,
    OptimizationOptions,
)

# Load local environment configuration
load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB limit for JSON payloads
engine = IDHPEngine()


# ---------------------------------------------------------------------------
# UI Views
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Core System & Intent Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "engine": "IDHP Studio v2.0 (Research Edition)",
        "llm_available": engine.llm_available,
        "llm_model": engine.llm.model_name if engine.llm_available else None,
        "classifier_available": engine.classifier_available,
        "database_connected": engine.history.db_path.exists(),
        "benchmark_available": engine.evaluator.benchmark_path.exists(),
    })


@app.get("/api/intents")
def intents():
    return jsonify({"intents": engine.intent_catalog})


# ---------------------------------------------------------------------------
# Optimization & Generation Pipeline
# ---------------------------------------------------------------------------

@app.post("/api/optimize")
def optimize():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid request body. Send a JSON object with a 'prompt' field."}), 400

    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Prompt cannot be empty. Please enter a prompt to optimize."}), 400

    if len(prompt) > 12_000:
        return jsonify({"error": "Prompt exceeds maximum limit of 12,000 characters."}), 400

    session_id = str(data.get("session_id", "")).strip() or None

    try:
        options = OptimizationOptions.from_payload(data.get("options", {}))
        result = engine.optimize(prompt, options, session_id=session_id, save_history=True)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("IDHP optimization failed unexpectedly")
        return jsonify({"error": "Optimization pipeline failed. Please try again."}), 500


@app.post("/api/generate")
def generate():
    """Generates the final answer deliverable for an optimized prompt using Gemini."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object with 'prompt'."}), 400

    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Prompt to generate cannot be empty."}), 400

    if not engine.llm_available:
        return jsonify({"error": "Gemini generation is unavailable. Please configure GEMINI_API_KEY."}), 503

    history_id = data.get("history_id")
    try:
        history_id = int(history_id) if history_id is not None else None
    except (ValueError, TypeError):
        history_id = None

    try:
        res = engine.generate(prompt, history_id=history_id)
        return jsonify(res)
    except LLMConfigError as exc:
        return jsonify({"error": str(exc)}), 503
    except LLMExecutionError as exc:
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:
        app.logger.exception("Generation error")
        return jsonify({"error": f"Answer generation failed: {str(exc)}"}), 500


@app.post("/api/compare")
def compare():
    """Executes side-by-side answer generation for both the original and IDHP-optimized prompt."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object with 'original_prompt'."}), 400

    original_prompt = str(data.get("original_prompt", "")).strip()
    if not original_prompt:
        return jsonify({"error": "Original prompt cannot be empty."}), 400

    if not engine.llm_available:
        return jsonify({"error": "Gemini comparison is unavailable. Please configure GEMINI_API_KEY."}), 503

    try:
        options = OptimizationOptions.from_payload(data.get("options", {}))
        session_id = str(data.get("session_id", "")).strip() or None
        comparison_res = engine.compare(original_prompt, options, session_id=session_id)
        return jsonify(comparison_res)
    except LLMConfigError as exc:
        return jsonify({"error": str(exc)}), 503
    except LLMExecutionError as exc:
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:
        app.logger.exception("Comparison failure")
        return jsonify({"error": f"Comparison generation failed: {str(exc)}"}), 500


@app.post("/api/feedback")
def feedback():
    """Records human evaluation feedback ('idhp_better', 'original_better', 'tie') for a session."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object with 'history_id' and 'feedback'."}), 400

    history_id = data.get("history_id")
    feedback_val = str(data.get("feedback", "")).strip().lower()
    notes = str(data.get("notes", "")).strip() or None

    if not history_id or feedback_val not in ("idhp_better", "original_better", "tie"):
        return jsonify({"error": "Valid 'history_id' and 'feedback' ('idhp_better'|'original_better'|'tie') required."}), 400

    try:
        updated = engine.history.update_feedback(int(history_id), feedback_val, notes=notes)
        if not updated:
            return jsonify({"error": f"Record #{history_id} not found."}), 404
        return jsonify({"status": "ok", "message": "Feedback recorded successfully."})
    except Exception as exc:
        return jsonify({"error": f"Failed to record feedback: {str(exc)}"}), 500


# ---------------------------------------------------------------------------
# History & Persistence Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/history")
def get_history():
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    intent_filter = request.args.get("intent", None, type=str)
    search = request.args.get("search", None, type=str)

    items = engine.history.list_recent(limit=limit, offset=offset, intent=intent_filter, search=search)
    return jsonify({"history": items, "count": len(items)})


@app.delete("/api/history/<int:record_id>")
def delete_history_item(record_id: int):
    deleted = engine.history.delete_by_id(record_id)
    if not deleted:
        return jsonify({"error": f"History item #{record_id} not found."}), 404
    return jsonify({"status": "ok", "message": f"Deleted item #{record_id}."})


@app.delete("/api/history")
def clear_history():
    count = engine.history.clear_all()
    return jsonify({"status": "ok", "message": f"Cleared {count} history items."})


@app.post("/api/history/correct")
def correct_intent():
    """Allows user to correct a detected intent and save it to SQLite history."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object with 'history_id' and 'corrected_intent'."}), 400

    history_id = data.get("history_id")
    corrected_intent = str(data.get("corrected_intent", "")).strip().lower()

    if not history_id or not corrected_intent:
        return jsonify({"error": "Both 'history_id' and 'corrected_intent' are required."}), 400

    try:
        updated = engine.history.correct_intent(int(history_id), corrected_intent)
        if not updated:
            return jsonify({"error": f"Record #{history_id} not found."}), 404
        return jsonify({"status": "ok", "message": "Intent correction saved."})
    except Exception as exc:
        return jsonify({"error": f"Failed to correct intent: {str(exc)}"}), 500


# ---------------------------------------------------------------------------
# Research Evaluation & Benchmark Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/evaluation/metrics")
def evaluation_metrics():
    """Returns saved classifier metrics and summary."""
    metrics_path = Path(__file__).resolve().parent / "models" / "intent_classifier_metrics.json"
    if not metrics_path.exists():
        return jsonify({"error": "Trained classifier metrics not found. Run scripts/train_idhp_classifier.py."}), 404
    try:
        import json
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        return jsonify(metrics)
    except Exception as exc:
        return jsonify({"error": f"Failed to load metrics: {str(exc)}"}), 500


@app.post("/api/evaluation/run-benchmark")
def run_benchmark():
    """Executes live benchmark evaluation on data/benchmark/idhp_benchmark_v1.jsonl."""
    try:
        res = engine.evaluator.evaluate_routing(engine.router)
        return jsonify(res)
    except Exception as exc:
        app.logger.exception("Benchmark evaluation failed")
        return jsonify({"error": f"Benchmark evaluation failed: {str(exc)}"}), 500


@app.post("/api/evaluation/run-ablation")
def run_ablation():
    """Executes live ablation studies across all 6 configurations."""
    try:
        res = engine.evaluator.run_ablation_study(engine.router, llm_client=engine.llm)
        return jsonify(res)
    except Exception as exc:
        app.logger.exception("Ablation study failed")
        return jsonify({"error": f"Ablation study execution failed: {str(exc)}"}), 500


@app.get("/api/evaluation/export")
def export_evaluation():
    """Exports benchmark evaluation as CSV or JSON."""
    fmt = request.args.get("format", "json").lower()
    try:
        metrics = engine.evaluator.evaluate_routing(engine.router)
        if fmt == "csv":
            csv_str = engine.evaluator.export_csv(metrics)
            return Response(
                csv_str,
                mimetype="text/csv",
                headers={"Content-Disposition": "attachment; filename=idhp_evaluation_metrics.csv"},
            )
        return jsonify(metrics)
    except Exception as exc:
        return jsonify({"error": f"Export failed: {str(exc)}"}), 500


@app.get("/api/data/quality")
def data_quality():
    """Returns dataset quality and cross-split duplicate leakage audit."""
    try:
        report = engine.auditor.audit()
        return jsonify(report)
    except Exception as exc:
        return jsonify({"error": f"Data quality audit failed: {str(exc)}"}), 500


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Request payload exceeds maximum allowed size."}), 413


@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API route not found."}), 404
    return render_template("index.html"), 404


@app.errorhandler(500)
def server_error(_error):
    return jsonify({"error": "Internal server error occurred."}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    print(f"\n[IDHP Studio] Starting server on http://127.0.0.1:{port} (debug={debug_mode})")
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
