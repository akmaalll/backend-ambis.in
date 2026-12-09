from pydantic import BaseModel, Field, ConfigDict

from app.api.v1.services.multi_ai import DEFAULT_MODEL_ID


class AskRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    question: str = Field(..., min_length=1, max_length=5000)
    context: str = Field(default="", max_length=10000)
    mode: str = Field(default="general", pattern="^(general|learning_path|code)$")
    model_id: str = Field(
        default=DEFAULT_MODEL_ID,
        description="ID model AI yang dipakai, misal: groq/llama-3.3-70b-versatile",
    )


class AskResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    answer: str
    references: list[str] = []
    processing_time_ms: int
    mode_used: str
    model_used: str = DEFAULT_MODEL_ID


class VisualAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class SourceRef(BaseModel):
    """A book passage that was handed to the model as grounding (not proof the answer used it)."""

    label: str
    bagian: str
    halaman: list[int]


class VisualAskResponse(BaseModel):
    visual: dict
    references: list[str] = []
    sources: list[SourceRef] = []
    degraded: bool = False
    processing_time_ms: int
