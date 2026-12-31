"""Pydantic models: Planner response format (see planner_response_format.json) and the judge verdict.

The planner never emits critical/moderate labels; those live only in the ground truth.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Stage = Literal["preprocessing", "representation_learning", "qc"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCall(_Strict):
    id: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: list[str] = Field(default_factory=list)


class Step(_Strict):
    step_id: str
    stage: Stage
    depends_on: list[str] = Field(default_factory=list)
    subtask: str
    tools_used: list[ToolCall]
    step_rationale: str


class PlannerResponse(_Strict):
    mode: Literal["auto"] = "auto"
    iteration: int = 1
    triggered_by: str = "user_query"
    plan_rationale: str
    steps: list[Step]


class JudgeVerdict(BaseModel):
    """Justification comes first so the judge reasons before scoring."""

    justification: str = Field(description="Brief reasoning comparing predicted vs ground-truth logic")
    score: Literal[0, 1, 2]
