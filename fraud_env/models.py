from __future__ import annotations

from enum import IntEnum
from typing import Dict, List

from pydantic import BaseModel, Field


class Label(IntEnum):
    SAFE = 0
    FRAUD = 1
    SUSPICIOUS = 2


class ExtractedFeatures(BaseModel):
    has_urgent_words: bool
    has_financial_keywords: bool
    suspicious_domain_score: float = Field(ge=0.0, le=1.0)
    message_length: int = Field(ge=0)


class Observation(BaseModel):
    message_text: str
    url: str
    sender: str
    extracted_features: ExtractedFeatures


class Action(BaseModel):
    label: Label


class Reward(BaseModel):
    value: float
    reason: str


class MessageSample(BaseModel):
    id: str
    message_text: str
    url: str
    sender: str
    extracted_features: ExtractedFeatures
    true_label: Label
    borderline_fraud: bool = False


class EnvState(BaseModel):
    task_name: str
    current_index: int
    step_count: int
    difficulty_level: int
    rolling_accuracy: float
    current_sample: MessageSample
    action_history: List[int]
    reward_history: List[float]
    mistake_memory: Dict[str, int]


class StepResult(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: Dict[str, float | int | str | bool]
