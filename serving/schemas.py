"""Input and output contracts for the online API and the batch CLI.

TransactionRequest is the source of truth for both paths:
* Pydantic models (online)  -> malformed payloads are rejected with HTTP 422 naming the field.
* validate_frame (batch)    -> invalid rows are marked with a reason; the rest of the file is scored.

Policy
------
REJECT : wrong type, missing required field, unknown extra field, impossible value
         (negative amount, out-of-range flags, malformed timestamp).
ACCEPT : missing optional history fields (imputed, flagged), merchant categories never seen in
         training (encoded as all-zero, flagged), amounts above the training 99.9th percentile
         (scored, flagged).
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import CUSTOMER_COL, ID_COL, TIME_COL

class TransactionRequest(BaseModel):
    """One card transaction plus the history features supplied by the upstream feature service."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    transaction_id: str = Field(..., min_length=1, max_length=64, examples=["T00012345"])
    timestamp: datetime = Field(..., examples=["2025-05-03T14:22:10"])
    customer_id: str = Field(..., min_length=1, max_length=64, examples=["C00042"])
    amount: float = Field(..., gt=0, le=1_000_000, examples=[129.99])
    merchant_category: Optional[str] = Field(None, max_length=40, examples=["electronics"])
    channel: str = Field(..., min_length=1, max_length=20, examples=["online"])
    is_international: int = Field(..., ge=0, le=1)
    device_new: int = Field(..., ge=0, le=1)
    txn_count_1h: int = Field(..., ge=0, le=10_000)
    txn_count_24h: int = Field(..., ge=0, le=100_000)
    account_age_days: Optional[int] = Field(None, ge=0, le=40_000)
    amount_mean_30d: Optional[float] = Field(None, ge=0, le=1_000_000)
    seconds_since_last_txn: Optional[float] = Field(None, ge=0, le=31_536_000)


class FraudResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    fraud_flag: Literal[0, 1]
    decision: Literal["approve", "step_up_verification", "flag_for_review"]
    threshold: float
    scorer: Literal["model", "fallback_heuristic", "fallback_prior"]
    model_version: str
    warnings: list[str] = []


class BatchRequest(BaseModel):
    records: list[TransactionRequest] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    count: int
    predictions: list[FraudResponse]
    latency_ms: float


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    status: Literal["ok", "degraded"]
    model_loaded: bool
    fallback_available: bool
    model_version: str


def parse_frame(df: pd.DataFrame):
    """Apply the API schema to each CSV row and retain normalized values for scoring."""
    normalized, messages = [], []
    # Pandas represents empty CSV cells as NaN. Pydantic expects None for optional fields.
    rows = df.astype(object).where(df.notna(), None)
    for record in rows.to_dict(orient="records"):
        try:
            normalized.append(TransactionRequest.model_validate(record).model_dump())
            messages.append("")
        except ValidationError as exc:
            normalized.append({})
            messages.append("; ".join(f"{e['loc'][0]}: {e['msg']}" for e in exc.errors()))
    errors = pd.Series(messages, index=df.index, dtype=str)
    return pd.DataFrame(normalized, index=df.index), errors


def validate_frame(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    _, errors = parse_frame(df)
    return errors.eq(""), errors
