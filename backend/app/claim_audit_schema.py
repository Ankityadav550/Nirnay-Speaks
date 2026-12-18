from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

STAGE8B_SCHEMA_VERSION = "1.0.0"

ClaimTypeEnum = Literal[
    "observed_lab_fact",
    "reference_range_fact",
    "general_medical_fact",
    "possible_association",
    "contextual_interpretation",
    "safety_statement",
    "uncertainty_statement",
    "other",
]

SupportStatusEnum = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
    "unverifiable",
    "evidence_unavailable",
]

CitationAuditStatusEnum = Literal[
    "valid_supporting_citation",
    "valid_but_weak_support",
    "irrelevant_citation",
    "missing_citation",
    "invalid_citation",
    "contradictory_citation",
    "citation_unverifiable",
]

ContradictionStatusEnum = Literal[
    "none",
    "direct_contradiction",
    "numeric_conflict",
    "potential_tension",
]

VerificationMethodEnum = Literal[
    "deterministic",
    "automated_semantic_overlap",
    "llm_assisted",
    "human_reviewed",
]

HumanReviewStatusEnum = Literal[
    "unreviewed",
    "confirmed",
    "overridden",
]


class ExtractedClaimRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    case_id: Optional[str] = None
    report_id: Optional[str] = None
    experiment_id: Optional[str] = None
    interpretation_id: Optional[str] = None
    claim_text: str = Field(..., min_length=1)
    claim_type: ClaimTypeEnum
    section: str
    medical_relevance: Literal["high", "moderate", "low", "safety_meta"]
    extracted_method: str = "deterministic_sentence_splitter_v1"
    extraction_confidence: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    finding_item_id: Optional[str] = None
    lab_test: Optional[str] = None
    lab_context: Dict[str, Any] = Field(default_factory=dict)
    attached_citations: List[Dict[str, Any]] = Field(default_factory=list)


class CitationCheckDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    source_id: str
    source_title: Optional[str] = None
    source_url: Optional[str] = None
    exists_in_corpus: bool
    source_exists_in_corpus: bool
    url_matches_corpus: Optional[bool] = None
    in_pipeline_retrieved_set: bool
    relevant_to_claim: bool
    semantic_similarity: Optional[float] = None
    token_overlap_score: float = 0.0
    contradiction_detected: bool = False
    check_notes: List[str] = Field(default_factory=list)


class EvidencePoolSeparation(BaseModel):
    """
    Preserves strict distinction between evidence actually retrieved by Stage 7
    vs additional passages surfaced only during Stage 8B post-hoc verification.
    """

    model_config = ConfigDict(extra="forbid")

    pipeline_retrieved_chunk_ids: List[str] = Field(default_factory=list)
    pipeline_retrieved_source_ids: List[str] = Field(default_factory=list)
    verification_lookup_chunk_ids: List[str] = Field(default_factory=list)
    verification_lookup_source_ids: List[str] = Field(default_factory=list)
    verification_only_chunks_note: Optional[str] = None


class ClaimAuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    case_id: Optional[str] = None
    report_id: Optional[str] = None
    experiment_id: Optional[str] = None
    interpretation_id: Optional[str] = None
    finding_item_id: Optional[str] = None
    lab_test: Optional[str] = None

    # Exact verbatim claim text + classification
    claim_text: str
    claim_type: ClaimTypeEnum
    section: str
    medical_relevance: Literal["high", "moderate", "low", "safety_meta"]
    extracted_method: str
    extraction_confidence: Optional[float] = None

    # Mapping + strict separation between Set A (pipeline) and Set B (verification)
    evidence_separation: EvidencePoolSeparation
    evidence_chunk_ids: List[str] = Field(default_factory=list)
    source_ids: List[str] = Field(default_factory=list)
    source_urls: List[str] = Field(default_factory=list)
    supporting_passage: Optional[str] = None
    supporting_source_title: Optional[str] = None
    evidence_relevance: Optional[float] = None

    # Support & Citation audit classifications
    support_status: SupportStatusEnum
    contradiction_status: ContradictionStatusEnum = "none"
    citation_audit_status: CitationAuditStatusEnum
    citation_checks: List[CitationCheckDetail] = Field(default_factory=list)
    rationale: str

    verification_method: VerificationMethodEnum
    evaluator_model: Optional[str] = None
    evaluator_version: str = "stage8b_claim_auditor_v1"

    # Failure analysis patterns detected for this claim
    failure_patterns: List[str] = Field(default_factory=list)

    # Human review preservation (never mutates original automated assessment)
    original_automated_status: SupportStatusEnum
    original_automated_citation_status: CitationAuditStatusEnum
    original_automated_rationale: str
    human_review_status: HumanReviewStatusEnum = "unreviewed"
    human_reviewed_status: Optional[SupportStatusEnum] = None
    reviewer_reason: Optional[str] = None
    review_timestamp: Optional[str] = None


class CaseClaimAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: Optional[str] = None
    report_id: Optional[str] = None
    interpretation_id: Optional[str] = None
    experiment_id: Optional[str] = None
    category: Optional[str] = None
    overall_status: Optional[str] = None
    generated_interpretation_overview: Optional[str] = None
    metrics: Dict[str, Any]
    denominators: Dict[str, int]
    failure_summary: List[Dict[str, Any]] = Field(default_factory=list)
    claims: List[ClaimAuditRecord] = Field(default_factory=list)
    audited_at: str


class HumanClaimOverrideRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    human_reviewed_status: SupportStatusEnum
    reviewer_reason: str = Field(..., min_length=3, max_length=500)
