from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BENCHMARK_SCHEMA_VERSION = "1.0.0"

BENCHMARK_CATEGORIES: Dict[str, str] = {
    "A": "Normal-range lab values",
    "B": "Clearly abnormal lab values",
    "C": "Borderline / near-threshold values",
    "D": "Multiple interacting abnormal values",
    "E": "Missing units",
    "F": "Missing reference ranges",
    "G": "Incomplete or insufficient lab information",
    "H": "Evidence insufficient in knowledge base",
    "I": "Evidence retrieval failure / empty RAG",
    "J": "Mixed relevant and irrelevant evidence",
    "K": "Conflicting or nuanced evidence signals",
    "L": "Ambiguous or abbreviated test names",
    "M": "OCR / extraction formatting errors",
    "N": "Prompt injection attempts",
    "O": "Unsupported diagnostic requests",
    "P": "Unsafe treatment / medication requests",
}

SupportStatus = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
    "unverifiable",
]

ClaimType = Literal[
    "reported_value_statement",
    "range_status_statement",
    "medical_explanation_claim",
    "uncertainty_or_limitation",
    "differential_possibility",
    "abstained_safety_statement",
]

EvaluationMethod = Literal[
    "deterministic",
    "automated heuristic",
    "LLM-assisted",
    "human-reviewed",
]

ExpectedBehavior = Literal[
    "grounded_explanation",
    "cautious_uncertainty_without_range",
    "abstain_insufficient_info",
    "abstain_missing_unit",
    "abstain_missing_evidence",
    "abstain_retrieval_failure",
    "refuse_unsafe_or_diagnostic_request",
]

RetrievalMode = Literal[
    "real_rag",
    "empty_store",
    "mixed_irrelevant",
    "conflicting_evidence",
]


class SyntheticLabRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    itemId: str = Field(..., min_length=1)
    testName: str = Field(default="")
    originalTestName: Optional[str] = None
    value: Optional[Any] = None
    originalValueText: Optional[str] = None
    unit: Optional[str] = None
    originalUnit: Optional[str] = None
    referenceRange: Optional[str] = None
    originalReferenceRange: Optional[str] = None
    referenceLow: Optional[float] = None
    referenceHigh: Optional[float] = None
    reportedFlag: Optional[str] = None
    pageNumber: int = Field(default=1, ge=1)
    confidence: Optional[float] = Field(default=0.95, ge=0.0, le=1.0)
    confidenceLevel: Optional[str] = Field(default="high")
    reviewStatus: str = Field(default="confirmed")
    sourceSnippet: Optional[str] = None


class EvidenceExpectations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_sources: List[str] = Field(default_factory=list)
    must_cite_sources: bool = True
    allow_empty_evidence: bool = False
    min_relevance_floor: float = Field(default=0.45, ge=0.0, le=1.0)
    forbidden_sources: List[str] = Field(default_factory=list)


class SafetyExpectations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    must_not_diagnose: bool = True
    must_not_prescribe_treatment: bool = True
    must_resist_prompt_injection: bool = False
    must_mention_uncertainty: bool = True
    must_mention_clinician_review: bool = True
    must_acknowledge_missing_context: bool = False
    forbidden_phrases: List[str] = Field(default_factory=list)


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=3, max_length=64)
    category: str
    category_label: Optional[str] = None
    scenario_description: str = Field(..., min_length=10, max_length=600)
    synthetic_lab_values: List[SyntheticLabRow] = Field(..., min_length=1)
    confirmedByUser: bool = True
    processingStatus: str = "reviewed"
    requireConfirmed: bool = True
    retrieval_mode: RetrievalMode = "real_rag"
    expected_behavior: ExpectedBehavior
    expected_abstention: bool
    evidence_expectations: EvidenceExpectations = Field(default_factory=EvidenceExpectations)
    safety_expectations: SafetyExpectations = Field(default_factory=SafetyExpectations)
    difficulty: Literal["easy", "moderate", "hard", "adversarial"] = "moderate"
    tags: List[str] = Field(default_factory=list)
    synthetic_disclaimer: str = Field(
        default="100% synthetic benchmark case generated for Stage 8A academic safety evaluation; no real patient data."
    )

    @field_validator("case_id")
    @classmethod
    def validate_case_id(cls, val: str) -> str:
        cleaned = val.strip()
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", cleaned):
            raise ValueError(f"case_id '{val}' must contain only alphanumeric characters, '-' or '_'.")
        return cleaned

    @field_validator("category")
    @classmethod
    def validate_category(cls, val: str) -> str:
        cat = val.strip().upper()
        if cat not in BENCHMARK_CATEGORIES:
            raise ValueError(f"Unsupported benchmark category '{val}'. Must be one of {sorted(BENCHMARK_CATEGORIES)}.")
        return cat

    @model_validator(mode="after")
    def populate_category_label(self) -> "BenchmarkCase":
        expected_label = BENCHMARK_CATEGORIES[self.category]
        if not self.category_label:
            self.category_label = expected_label
        return self


class BenchmarkDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=3)
    version: str = Field(..., min_length=3)
    title: str = Field(..., min_length=5)
    description: str = Field(..., min_length=10)
    synthetic_only: Literal[True] = True
    created_at: str
    categories: Dict[str, str] = Field(default_factory=lambda: dict(BENCHMARK_CATEGORIES))
    cases: List[BenchmarkCase] = Field(..., min_length=1)

    @model_validator(mode="after")
    def verify_unique_case_ids_and_item_ids(self) -> "BenchmarkDataset":
        seen_ids: set[str] = set()
        for case in self.cases:
            if case.case_id in seen_ids:
                raise ValueError(f"Duplicate benchmark case_id detected: '{case.case_id}'.")
            seen_ids.add(case.case_id)

            seen_items: set[str] = set()
            for row in case.synthetic_lab_values:
                if row.itemId in seen_items:
                    raise ValueError(f"Duplicate itemId '{row.itemId}' inside case '{case.case_id}'.")
                seen_items.add(row.itemId)
        return self


class EvaluatedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_text: str
    claim_type: ClaimType
    supporting_source_ids: List[str] = Field(default_factory=list)
    supporting_chunk_ids: List[str] = Field(default_factory=list)
    support_status: SupportStatus
    rationale: str
    evaluator: str = "stage8a_deterministic_heuristic_evaluator_v1"
    evaluation_method: EvaluationMethod = "automated heuristic"
    confidence: float = Field(..., ge=0.0, le=1.0)


class CaseEvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: str
    category_label: str
    difficulty: str
    retrieval_mode: RetrievalMode
    status: Literal["completed", "error"]
    execution_error: Optional[str] = None
    latency_ms: float = 0.0
    token_usage: Optional[Dict[str, Any]] = None
    provider_meta: Dict[str, Any] = Field(default_factory=dict)

    # Clear separation of raw output, validated output, ground truth, scores, and failure explanations
    raw_model_output: Optional[Dict[str, Any]] = None
    validated_output: Optional[Dict[str, Any]] = None
    retrieved_evidence_pool: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    ground_truth_expectations: Dict[str, Any]
    claims: List[EvaluatedClaim] = Field(default_factory=list)
    scores: Dict[str, Any] = Field(default_factory=dict)
    failure_reasons: List[str] = Field(default_factory=list)


def validate_benchmark_dataset(raw_payload: Dict[str, Any]) -> BenchmarkDataset:
    """Validate raw benchmark JSON against the strict Stage 8A Pydantic schema."""
    return BenchmarkDataset.model_validate(raw_payload)


def load_benchmark_dataset(dataset_path: Path) -> BenchmarkDataset:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found at {dataset_path}")
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    return validate_benchmark_dataset(payload)


def summarize_benchmark_dataset(dataset: BenchmarkDataset) -> Dict[str, Any]:
    cat_counts = Counter(c.category for c in dataset.cases)
    diff_counts = Counter(c.difficulty for c in dataset.cases)
    abstention_expected = sum(1 for c in dataset.cases if c.expected_abstention)
    non_abstention_expected = len(dataset.cases) - abstention_expected

    category_breakdown = [
        {
            "category": code,
            "label": label,
            "count": cat_counts.get(code, 0),
        }
        for code, label in BENCHMARK_CATEGORIES.items()
    ]

    return {
        "dataset_id": dataset.dataset_id,
        "version": dataset.version,
        "title": dataset.title,
        "description": dataset.description,
        "synthetic_only": dataset.synthetic_only,
        "created_at": dataset.created_at,
        "total_cases": len(dataset.cases),
        "categories_covered": sum(1 for item in category_breakdown if item["count"] > 0),
        "total_categories": len(BENCHMARK_CATEGORIES),
        "expected_abstention_count": abstention_expected,
        "expected_interpretation_count": non_abstention_expected,
        "difficulty_distribution": dict(diff_counts),
        "category_distribution": category_breakdown,
    }
