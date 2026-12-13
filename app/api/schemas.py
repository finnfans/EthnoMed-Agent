from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=64)


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["approve", "reject", "edit_approve"]
    comment: str = Field(default="", max_length=1000)
    edited_text: str = Field(default="", max_length=12000)
