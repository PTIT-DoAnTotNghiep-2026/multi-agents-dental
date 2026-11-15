from typing import Literal
from urllib.parse import urlsplit
from pydantic import Field
from src.protocols.evidence import StrictModel

class AnswerSource(StrictModel):
    reference_id: str
    warehouse: Literal['internal', 'public']
    source_id: str
    chunk_id: str
    chunk_ids: list[str] = Field(default_factory=list)
    title: str
    pages: list[int] = Field(default_factory=list)
    url: str | None = None

def source_of(evidence, reference_id):
    pages = sorted({s['pdf_page'] for s in [*evidence.metadata.get('source_spans', []), *evidence.metadata.get('locators', [])] if isinstance(s, dict) and type(s.get('pdf_page')) is int and (s['pdf_page'] > 0)})
    url = None
    for key in ('source_url', 'url', 'canonical_url'):
        value = evidence.metadata.get(key)
        if isinstance(value, str):
            parsed = urlsplit(value)
            if parsed.scheme in ('http', 'https') and parsed.netloc and (not any((c.isspace() for c in value))):
                url = value
                break
    return AnswerSource(reference_id=reference_id, warehouse=evidence.warehouse, source_id=evidence.source_id, chunk_id=evidence.chunk_id, chunk_ids=[evidence.chunk_id], title=evidence.title or evidence.source_id, pages=pages, url=url)
