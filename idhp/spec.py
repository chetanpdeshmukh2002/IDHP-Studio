"""IDHP Prompt Specification schema and extraction engine."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

INTENTS = {
    "coding": {
        "label": "Software development",
        "keywords": [
            "code", "program", "python", "javascript", "java", "c++", "c#", "go", "rust",
            "api", "bug", "debug", "sql", "react", "function", "script", "database",
            "backend", "frontend", "algorithm", "class", "async", "docker", "git", "rest api"
        ],
        "deliverable": "complete, runnable code implementation with error handling and explanation",
        "domain": "Software Engineering"
    },
    "writing": {
        "label": "Writing & content",
        "keywords": [
            "write", "story", "article", "email", "post", "copy", "poem", "script",
            "rewrite", "tone", "blog", "newsletter", "essay", "draft", "dialogue",
            "headline", "caption", "proposal", "press release", "creative"
        ],
        "deliverable": "polished, engaging, and structured written content",
        "domain": "Creative & Professional Writing"
    },
    "analysis": {
        "label": "Analysis & research",
        "keywords": [
            "analyze", "analysis", "compare", "comparison", "evaluate", "evaluation",
            "strategy", "report", "data", "pros and cons", "trade-offs", "tradeoffs", "why", "how",
            "benchmark", "breakdown", "assess", "swot", "metrics", "investigate", "difference"
        ],
        "deliverable": "evidence-based, structured analytical breakdown with facts and assumptions",
        "domain": "Research & Decision Analysis"
    },
    "summarization": {
        "label": "Summarization",
        "keywords": [
            "summarize", "summary", "tldr", "tl;dr", "condense", "key points",
            "brief", "overview", "synopsis", "recap", "executive summary", "abstract",
            "main takeaways", "distill"
        ],
        "deliverable": "faithful, high-density summary strictly preserving source facts without hallucinations",
        "domain": "Information Distillation"
    },
    "learning": {
        "label": "Learning & tutoring",
        "keywords": [
            "teach", "learn", "lesson", "tutorial", "study", "quiz", "beginner",
            "practice", "explain to me", "analogy", "concept", "curriculum", "flashcards",
            "how does", "simple terms", "10-year-old", "student"
        ],
        "deliverable": "pedagogical learning module with intuitive explanations, examples, and checks for understanding",
        "domain": "Education & Concept Mastery"
    },
    "general": {
        "label": "General assistance",
        "keywords": [],
        "deliverable": "accurate, directly useful, and well-structured response",
        "domain": "General Knowledge"
    },
}

FORMATS = [
    "Auto-detect",
    "Markdown",
    "Structured Markdown",
    "Bullet list",
    "Step-by-step",
    "JSON",
    "Table",
    "Email",
    "Code",
]

TONES = [
    "Clear and professional",
    "Concise",
    "Friendly",
    "Technical",
    "Persuasive",
    "Creative",
    "Academic",
    "Executive",
]


@dataclass
class PromptSpec:
    """Structured representation of prompt requirements (Prompt Anatomy)."""
    task: str
    intent: str = "general"
    audience: str = "General audience"
    domain: str = "General Knowledge"
    tone: str = "Clear and professional"
    output_format: str = "Structured Markdown"
    output_language: str = "English"
    length: str = "Comprehensive and appropriately scoped"
    constraints: List[str] = field(default_factory=list)
    context_data: str = ""
    examples: List[str] = field(default_factory=list)
    target_llm: str = "General LLM"
    cot_enabled: bool = True
    safety_checks: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert specification to dictionary."""
        d = asdict(self)
        d["format"] = self.output_format  # Backward-compatibility alias
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PromptSpec":
        """Reconstruct specification from dictionary."""
        valid_keys = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if isinstance(filtered.get("constraints"), str):
            filtered["constraints"] = [c.strip() for c in filtered["constraints"].split(";") if c.strip()]
        return cls(**filtered)


@dataclass(frozen=True)
class OptimizationOptions:
    """User-provided optimization preferences and overrides."""
    intent: str = "auto"
    audience: str = "General audience"
    tone: str = "Clear and professional"
    output_format: str = "Auto-detect"
    output_language: str = "English"
    target_llm: str = "General LLM"
    cot_enabled: bool = True
    use_llm: bool = False

    @classmethod
    def from_payload(cls, value: Any) -> "OptimizationOptions":
        value = value or {}
        if not isinstance(value, dict):
            raise ValueError("Options must be a JSON object.")
        
        intent = str(value.get("intent", "auto")).strip().lower()
        if intent != "auto" and intent not in INTENTS:
            raise ValueError(f"Unknown intent '{intent}'. Supported: auto, {', '.join(INTENTS.keys())}")
        
        tone = str(value.get("tone", cls.tone)).strip()
        if tone not in TONES and tone != cls.tone:
            # Allow fallback gracefully if close
            tone = cls.tone
            
        output_format = str(value.get("output_format", cls.output_format)).strip()
        if output_format not in FORMATS and output_format != cls.output_format:
            output_format = cls.output_format

        audience = str(value.get("audience", cls.audience)).strip()[:160] or cls.audience
        output_language = str(value.get("output_language", cls.output_language)).strip()[:60] or cls.output_language
        target_llm = str(value.get("target_llm", cls.target_llm)).strip()[:60] or cls.target_llm
        cot_enabled = bool(value.get("cot_enabled", True))
        use_llm = bool(value.get("use_llm", False))

        return cls(
            intent=intent,
            audience=audience,
            tone=tone,
            output_format=output_format,
            output_language=output_language,
            target_llm=target_llm,
            cot_enabled=cot_enabled,
            use_llm=use_llm,
        )


def detect_output_format(prompt: str, intent: str) -> str:
    """Intelligently detects desired output format from prompt text and intent."""
    text = prompt.lower()

    if re.search(r"\b(email|newsletter|follow-?up|outreach|sales pitch|cover letter)\b", text):
        return "Email"
    if re.search(r"\b(json|schema|payload|api response|json object|json format)\b", text):
        return "JSON"
    if re.search(r"\b(table|matrix|tabular|compare .* and .*|pros and cons|grid)\b", text):
        return "Table"
    if re.search(r"\b(step-by-step|steps|tutorial|guide|walkthrough|recipe|how to)\b", text):
        return "Step-by-step"
    if re.search(r"\b(bullet|bullets|bullet points?|key takeaways?|tldr|tl;dr|list of)\b", text):
        return "Bullet list"
    if re.search(r"\b(code|function|script|sql|regex|component|class|api endpoint|snippet)\b", text) or intent == "coding":
        return "Code"
    if re.search(r"\b(report|essay|article|documentation|whitepaper|analysis|overview)\b", text):
        return "Structured Markdown"

    defaults = {
        "coding": "Code",
        "analysis": "Structured Markdown",
        "summarization": "Bullet list",
        "learning": "Step-by-step",
        "writing": "Markdown",
        "general": "Structured Markdown",
    }
    return defaults.get(intent, "Structured Markdown")


def detect_domain(prompt: str, intent: str) -> str:
    """Detects specific domain or subject matter."""
    text = prompt.lower()
    if re.search(r"\b(python|javascript|react|flask|api|sql|docker|git|database|code|backend|frontend|c\+\+|java|rust)\b", text):
        return "Software Engineering"
    if re.search(r"\b(finance|investment|roi|stock|revenue|budget|crypto|banking|valuation|accounting)\b", text):
        return "Finance & Economics"
    if re.search(r"\b(health|medical|doctor|clinical|disease|fitness|nutrition|wellness|medicine)\b", text):
        return "Healthcare & Medicine"
    if re.search(r"\b(marketing|seo|sales|brand|social media|advertising|copywriting|campaign)\b", text):
        return "Marketing & Growth"
    if re.search(r"\b(math|physics|chemistry|biology|science|quantum|calculus|statistics)\b", text):
        return "STEM & Physical Sciences"
    if re.search(r"\b(law|legal|contract|gdpr|compliance|patent|liability|policy)\b", text):
        return "Legal & Compliance"
    return INTENTS.get(intent, {}).get("domain", "General Knowledge")


def extract_constraints(prompt: str) -> List[str]:
    """Extracts explicit user constraints and directives from prompt."""
    patterns = [
        r"(?:must|should|shall)\s+([^.\n;]+)",
        r"(?:include|incorporate|feature)\s+([^.\n;]+)",
        r"(?:avoid|do not|don't|without|no)\s+([^.\n;]+)",
        r"(?:ensure|make sure|strictly)\s+([^.\n;]+)",
        r"(?:keep it|limit to|under)\s+([^.\n;]+)",
    ]
    extracted = []
    for pattern in patterns:
        for match in re.finditer(pattern, prompt, re.IGNORECASE):
            text = match.group(0).strip()
            text = re.sub(r"\s+", " ", text)
            if len(text) > 8 and text not in extracted:
                extracted.append(text)

    if not extracted:
        extracted = ["Preserve all explicit user requirements and factual boundaries."]
    return extracted[:5]


def extract_length_spec(prompt: str) -> str:
    """Extracts target length or granularity constraint."""
    match = re.search(
        r"\b(?:under|at least|around|approx|approximately|exactly|maximum|max)?\s*(\d{1,4})\s*(?:bullet\s+points?|words?|sentences?|paragraphs?|bullets?|steps?|lines?|pages?)\b",
        prompt,
        re.IGNORECASE,
    )
    if match:
        return match.group(0).strip()
    if re.search(r"\b(brief|concise|short|quick|tl;dr|tldr)\b", prompt, re.IGNORECASE):
        return "Concise and high-density (1-2 short paragraphs or key bullets)"
    if re.search(r"\b(detailed|in-depth|comprehensive|thorough|extensive)\b", prompt, re.IGNORECASE):
        return "Comprehensive and in-depth with full supporting details"
    return "Appropriately scoped to fulfill all requirements completely"


def extract_context_data(prompt: str) -> tuple[str, str]:
    """
    Separates user task instruction from large context/source data blocks.
    Returns (cleaned_task, isolated_context).
    """
    context_split = re.split(
        r"\n+(?:context|source text|article|document|data|input text|excerpt):\s*\n*",
        prompt,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(context_split) == 2:
        return context_split[0].strip(), context_split[1].strip()

    code_block = re.search(r"```(?:[\w+-]*\n)?(.*?)```", prompt, re.DOTALL)
    if code_block and len(code_block.group(1)) > 60:
        task = prompt.replace(code_block.group(0), "[Source Data Attached Below]").strip()
        return task, code_block.group(1).strip()

    return prompt.strip(), ""


def extract_prompt_spec(
    prompt: str,
    user_options: Optional[OptimizationOptions] = None,
    detected_intent: str = "general",
) -> PromptSpec:
    """
    Constructs a complete PromptSpec by analyzing the input prompt and user options.
    """
    options = user_options or OptimizationOptions()
    task, context_data = extract_context_data(prompt)

    intent = options.intent if options.intent != "auto" and options.intent in INTENTS else detected_intent

    # Output Format (User explicit setting takes priority over auto-detect)
    if options.output_format == "Auto-detect" or options.output_format not in FORMATS:
        output_format = detect_output_format(prompt, intent)
    else:
        output_format = options.output_format

    # Audience
    audience = options.audience.strip() if options.audience else "General audience"
    if audience == "General audience":
        if re.search(r"\b(beginner|10-year-old|child|kid|newbie|student)\b", prompt, re.IGNORECASE):
            audience = "Beginner / Learner"
        elif re.search(r"\b(executive|c-suite|ceo|manager|leadership|investor)\b", prompt, re.IGNORECASE):
            audience = "Executive / Decision Maker"
        elif re.search(r"\b(developer|engineer|programmer|technical team)\b", prompt, re.IGNORECASE):
            audience = "Software Engineers & Developers"

    # Tone
    tone = options.tone
    if tone not in TONES or tone == "Clear and professional":
        if intent == "coding":
            tone = "Technical and precise"
        elif intent == "writing":
            tone = "Engaging and clear"
        elif intent == "analysis":
            tone = "Objective and evidence-based"
        elif intent == "learning":
            tone = "Encouraging, structured, and pedagogical"
        else:
            tone = "Clear and professional"

    domain = detect_domain(prompt, intent)
    length = extract_length_spec(prompt)
    constraints = extract_constraints(prompt)

    return PromptSpec(
        task=task,
        intent=intent,
        audience=audience,
        domain=domain,
        tone=tone,
        output_format=output_format,
        output_language=options.output_language,
        length=length,
        constraints=constraints,
        context_data=context_data,
        target_llm=options.target_llm,
        cot_enabled=options.cot_enabled,
        safety_checks=True,
    )
