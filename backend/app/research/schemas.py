from pydantic import BaseModel
from typing import Optional


class ResearchSearchRequest(BaseModel):
    query: str
    chat_id: str
    mode: str = "research"


class SourceItem(BaseModel):
    title: str
    url: str
    excerpt: str
    citation_index: int


class ResearchSearchResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    model: str
