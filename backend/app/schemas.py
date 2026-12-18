from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class ServiceStatusResponse(BaseModel):
    status: str
    service: str
    stage: str
    dataset_available: bool
    dataset_path: str
    results_available: bool
    training_in_progress: bool
    available_models: List[str]


class TrainResponse(BaseModel):
    status: str
    message: str
    trained_at: str
    dataset_name: str
    original_rows: int
    deduplicated_rows: int
    train_rows: int
    test_rows: int
    models_trained: List[str]
    summary: Dict[str, Any]


class UncertaintyThresholds(BaseModel):
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_normalized_entropy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_margin: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_ood_distance: Optional[float] = Field(default=None, gt=0.0)
    block_severe_invalid: bool = True
    block_suspicious: bool = False


class UncertaintyPredictRequest(BaseModel):
    features: Dict[str, Optional[Union[float, int, str]]]
    model_key: str = "random_forest_balanced"
    calibration_method: str = "sigmoid"
    thresholds: Optional[UncertaintyThresholds] = None


class UncertaintyStatusResponse(BaseModel):
    status: str
    stage: str
    results_available: bool
    evaluation_in_progress: bool
    artifacts_ready: bool
    evaluated_models: List[str]
    artifacts_dir: str
    results_dir: str


class RagRetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="vector")
    source_id: Optional[str] = None
    topic: Optional[str] = None
    min_score: Optional[float] = None


class RagIngestTextRequest(BaseModel):
    source_meta: Dict[str, Any]
    text: str = Field(..., min_length=20)
    filename: str = "reference.txt"
    chunk_size: int = Field(default=550, ge=200, le=1500)
    chunk_overlap: int = Field(default=90, ge=0, le=300)
    reject_duplicate_hash: bool = True


class RagRebuildRequest(BaseModel):
    chunks: Optional[List[Dict[str, Any]]] = None


class InterpretReportRequest(BaseModel):
    reportId: str = Field(..., min_length=1)
    confirmedByUser: bool = False
    processingStatus: str = "uploaded"
    structuredValues: List[Dict[str, Any]] = Field(default_factory=list)
    requireConfirmed: bool = True


class ReportChatRequest(BaseModel):
    reportId: str = Field(..., min_length=1)
    confirmedByUser: bool = False
    processingStatus: str = "uploaded"
    structuredValues: List[Dict[str, Any]] = Field(default_factory=list)
    reportSummary: Dict[str, Any] = Field(default_factory=dict)
    question: str = Field(..., min_length=1, max_length=1000)
    conversationContext: List[Dict[str, str]] = Field(default_factory=list, max_length=12)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=1500)


class GeneralChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    conversationContext: List[ChatMessage] = Field(default_factory=list, max_length=12)


class BenchmarkRunRequest(BaseModel):
    experimentName: Optional[str] = Field(default=None, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=500)
    smokeSubset: bool = True
    categories: Optional[List[str]] = None
    maxCases: Optional[int] = Field(default=None, ge=1, le=100)
    seed: int = 42
    interCaseDelaySeconds: float = Field(default=1.0, ge=0.0, le=10.0)


class AuditExperimentRequest(BaseModel):
    useLlmVerifier: bool = False


class AuditInterpretationRequest(BaseModel):
    interpretationPayload: Dict[str, Any]
    reportId: Optional[str] = None
    interpretationId: Optional[str] = None
    caseId: Optional[str] = None
    useLlmVerifier: bool = False


class ComparativeRunRequest(BaseModel):
    comparisonName: Optional[str] = Field(default=None, max_length=120)
    categories: Optional[List[str]] = None
    maxCases: int = Field(default=6, ge=1, le=30)
    smokeSubset: bool = True
    interCaseDelaySeconds: float = Field(default=1.2, ge=0.0, le=10.0)


class RobustnessRunRequest(BaseModel):
    runName: Optional[str] = Field(default=None, max_length=120)
    repeats: int = Field(default=3, ge=2, le=5)
    interCallDelaySeconds: float = Field(default=1.2, ge=0.0, le=10.0)
