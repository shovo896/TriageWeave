from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

CategoryType = Literal["billing", "shipping", "technical", "refund", "general"]
SentimentType = Literal["positive", "neutral", "negative"]
UrgencyType = Literal["high", "medium", "low"]
SplitType = Literal["calibration", "eval"]


class TicketRequest(BaseModel):
    ticket_text: str = Field(..., min_length=5, max_length=2000)


class IncomingTicket(BaseModel):
    customer_message: str = Field(..., min_length=5, max_length=2000)


class InboxTicket(BaseModel):
    id: int
    customer_message: str
    source: str
    created_at: str
    latest_log_id: int | None = None
    category: str | None = None
    sentiment: str | None = None
    urgency: str | None = None
    summary: str | None = None
    verified_labels: dict[str, str] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    model_config = {"extra": "forbid"}
    category: CategoryType | None = None
    sentiment: SentimentType | None = None
    urgency: UrgencyType | None = None
    is_correct: bool = False

    @model_validator(mode="after")
    def validate_feedback(self):
        labels = any(value is not None for value in (self.category, self.sentiment, self.urgency))
        if self.is_correct == labels:
            raise ValueError("Supply corrected label(s), or is_correct=true to confirm all three logged labels")
        return self


class TriageResult(BaseModel):
    category: CategoryType
    sentiment: SentimentType
    urgency: UrgencyType
    summary: str


class TriageResponse(BaseModel):
    log_id: int
    result: TriageResult
    json_valid: bool
    latency_ms: float
    tokens_generated: int
    tokens_per_sec: float
    model_variant: str
    raw_output: str | None = None
    teacher_result: TriageResult | None = None
    continual_learning: dict[str, Any] = Field(default_factory=dict)
    cache: dict[str, Any] = Field(default_factory=dict)
    response_time_ms: float | None = None


class TriageLogOut(BaseModel):
    id: int
    ticket_text: str
    category: str
    sentiment: str
    urgency: str
    summary: str
    raw_output: str | None
    json_valid: bool
    latency_ms: float
    tokens_generated: int
    tokens_per_sec: float
    model_variant: str
    model_path: str
    created_at: str


class VariantStatsOut(BaseModel):
    model_variant: str
    total_requests: int
    avg_latency_ms: float
    avg_tokens_per_sec: float
    json_valid_pct: float


class DatasetSampleCreate(BaseModel):
    ticket_text: str = Field(..., min_length=5, max_length=2000)
    category: CategoryType
    sentiment: SentimentType
    urgency: UrgencyType
    split: SplitType
    language: str = Field(default="en", max_length=16)


class DatasetSampleOut(DatasetSampleCreate):
    id: int
    created_at: str


class PruningRunOut(BaseModel):
    id: int
    method: str
    base_model_id: str
    output_dir: str
    calibration_count: int
    prune_ratio: float
    old_intermediate_size: int
    new_intermediate_size: int
    params_before_m: float
    params_after_m: float
    params_removed_m: float
    total_reduction_pct: float
    created_at: str


class BenchmarkRunOut(BaseModel):
    id: int
    model_variant: str
    model_path: str
    eval_count: int
    total_params_m: float
    intermediate_size: int
    disk_mb: float | None
    avg_latency_ms: float
    avg_tokens_per_sec: float
    json_valid_pct: float
    category_acc_pct: float
    urgency_acc_pct: float
    sentiment_acc_pct: float
    pruning_run_id: int | None
    created_at: str


class HealthResponse(BaseModel):
    status: str
    model_path: str
    model_variant: str
    total_params_millions: float
    intermediate_size: int
    num_layers: int
    device: str
    db_path: str
    total_logs: int
    dataset_counts: dict[str, int]
