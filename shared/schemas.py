from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    text: str
    score: float
    metadata: dict


class QueryResponse(BaseModel):
    answer: str
    citations: list[RetrievedChunk]


class ActionItem(BaseModel):
    owner: str | None = None
    task: str
    deadline: str | None = None
    confidence: float = Field(ge=0, le=1)


class MeetingExtraction(BaseModel):
    decisions: list[str] = []
    action_items: list[ActionItem] = []
    open_questions: list[str] = []


class ResumeProfile(BaseModel):
    skills: list[str] = []
    experience: list[str] = []
    projects: list[str] = []
    bullets: list[str] = []

class Gap(BaseModel):
    gap: str
    impact: str
    score_delta: float

class ReceiptLineItem(BaseModel):
    description: str
    quantity: float = 1
    unit_price: float
    total: float

class ReceiptExtraction(BaseModel):
    vendor: str | None = None
    date: str | None = None
    line_items: list[ReceiptLineItem] = []
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    currency: str = "USD"
    confidence: float = Field(default=0.5, ge=0, le=1)
    validation_errors: list[str] = []

