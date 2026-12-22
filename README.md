# IDHP Studio — Intent-Driven Hybrid Prompting (Research Edition)

**IDHP Studio** is an inspectable prompt optimization engine and empirical research testbed. It transforms initial rough user prompts into structured, domain-tailored, and structurally validated prompt blueprints through a transparent 5-stage pipeline:

```text
                    IDHP STUDIO ARCHITECTURE
                                │
                                ▼
                        User's Raw Prompt
                                │
                                ▼
                       Hybrid Intent Routing
                           /         \
                 ML Classifier       Keyword Rules
                           \         /
                             Hybrid
                                │
                                ▼
                       Structured PromptSpec
                                │
                                ▼
                         Intent-Specific
                         Prompt Blueprint
                                │
                                ▼
                   Structural & Safety Validation
                                │
                       ┌────────┴────────┐
                       │                 │
                 Deterministic        Gemini
                     Core           Refinement
                       │                 │
                       ▼                 ▼
                Optimized Prompt    Refined Prompt
                                         │
                                         ▼
                                  Answer Generation
                                         │
                                         ▼
                             Original vs IDHP Compare
                                         │
                                         ▼
                               Feedback + SQLite History
                                         │
                                         ▼
                                Research Evaluation
```

---

## Key Features

1. **Deterministic Core**: Fully operational without external API keys or cloud dependencies.
2. **Hybrid Intent Routing**: Combines TF-IDF + Balanced Logistic Regression with rule-based heuristics across 6 intent categories (`coding`, `writing`, `analysis`, `summarization`, `learning`, `general`) with 3-tier confidence calibration and conflict detection.
3. **Structured Prompt Anatomy**: Extracts and isolates goal, context, target audience, domain, tone, length, constraints, and negative boundaries.
4. **Deep Intent Blueprints**: Tailored execution directives for each intent (e.g. error handling and runnable test snippets for coding; source fidelity and zero hallucinations for summarization).
5. **Prompt Injection Guardrails**: Strict XML delimitation (`<user_task>`, `<source_context>`) and defensive directives preventing prompt injection attacks.
6. **Gemini Answer Generation & Comparison Arena**: Optional generation and side-by-side empirical comparison (`Original Answer vs IDHP Deliverable`) using the modern `google-genai` SDK.
7. **Local SQLite Persistence**: Complete session tracking, ratings, and user intent corrections stored in `idhp_history.db`.
8. **Research Evaluation Module**: Live confusion matrix, precision/recall/F1 metrics, 6-mode ablation studies, and exportable CSV/JSON reports.
9. **Zero-Leakage Data Pipeline**: Verified 100% disjoint train/val/test splits across 19,088 samples from CLINC150, Dolly 15K, and coding seeds.

---

## Quickstart

### 1. Environment Setup

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure optional Gemini API Key (in .env or terminal)
$env:GEMINI_API_KEY = "your-gemini-api-key"
$env:GEMINI_MODEL = "gemini-2.5-flash"  # optional, defaults to gemini-2.5-flash

# 4. Start Flask web application
python app.py
```

Open `http://127.0.0.1:5000` in your web browser.

---

## Running Research CLI Tools

### 1. Run Automated Test Suite

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Run Dataset Quality & Leakage Audit

```powershell
python scripts/data_quality_report.py
```

### 3. Run Research Ablation Study Matrix

```powershell
python scripts/run_ablation_study.py
```

### 4. Retrain Classifier from Scratch

```powershell
python scripts/prepare_clinc150.py
python scripts/prepare_coding_seed.py
python scripts/train_idhp_classifier.py
```

---

## API Reference

### Core Endpoints

- `GET /api/health` — System status, classifier availability, and LLM connectivity.
- `GET /api/intents` — List of supported intent taxonomy profiles.
- `POST /api/optimize` — Optimizes a raw prompt into a structured IDHP blueprint.
- `POST /api/generate` — Executes an optimized prompt through Gemini.
- `POST /api/compare` — Executes original and optimized prompt side-by-side through Gemini.
- `POST /api/feedback` — Records human evaluation ratings (`idhp_better`, `original_better`, `tie`).
- `GET /api/history` — Queries stored optimization and generation history.
- `DELETE /api/history/<id>` — Deletes a single history record.
- `DELETE /api/history` — Clears all local history.
- `POST /api/history/correct` — Saves user ground truth intent corrections.
- `GET /api/evaluation/metrics` — Returns saved classifier metrics.
- `POST /api/evaluation/run-benchmark` — Runs live benchmark evaluation on 30 test prompts.
- `POST /api/evaluation/run-ablation` — Executes the 6-mode ablation matrix.
- `GET /api/evaluation/export?format=csv` — Downloads metrics CSV.
- `GET /api/data/quality` — Returns data leakage and class distribution audit report.

---

## Project Structure

```text
PromptOpti/
├── app.py                         # Production Flask application entry point
├── idhp.py                        # Top-level backward compatibility facade
├── optimizer.py                   # Legacy wrapper facade
├── requirements.txt               # Dependencies
├── .env                           # Local environment secrets (excluded by .gitignore)
├── .gitignore                     # Git secret and cache exclusion rules
├── idhp/                          # Core IDHP Package
│   ├── __init__.py                # Module exports
│   ├── spec.py                    # PromptSpec schema & feature extractors
│   ├── routing.py                 # Hybrid router (ML + Rules + 3-tier confidence)
│   ├── blueprints.py              # Intent prompt blueprints (6 categories)
│   ├── validator.py               # Structural & safety quality checks
│   ├── llm.py                     # Google GenAI client & comparison runner
│   ├── history.py                 # SQLite persistence layer
│   ├── evaluation.py              # Research benchmark & ablation engine
│   ├── data_quality.py            # Data leakage & provenance auditor
│   └── engine.py                  # Central IDHPEngine facade
├── models/
│   ├── intent_classifier.joblib   # Trained TF-IDF + Logistic Regression model
│   └── intent_classifier_metrics.json # Saved model performance report
├── data/
│   ├── raw/                       # CLINC150, Dolly15k, Coding Questions, Python Instructions
│   ├── processed/                 # Leakage-free train/val/test splits
│   └── benchmark/                 # Standard benchmark dataset (idhp_benchmark_v1.jsonl)
├── scripts/
│   ├── prepare_clinc150.py        # CLINC150 dataset extraction
│   ├── prepare_coding_seed.py     # Coding seed streaming sampler
│   ├── train_idhp_classifier.py   # Leakage-safe model training
│   ├── data_quality_report.py     # Data distribution & duplicate audit CLI
│   └── run_ablation_study.py      # Research ablation CLI runner
├── templates/
│   └── index.html                 # 4-view UI (Studio, Arena, History, Research Lab)
├── static/
│   ├── style.css                  # Modern responsive design system
│   └── app.js                     # Interactive client state manager
└── tests/                         # Complete unit & integration test suite
    ├── test_api.py
    ├── test_routing.py
    ├── test_spec.py
    ├── test_blueprints.py
    ├── test_history.py
    └── test_evaluation.py
```
