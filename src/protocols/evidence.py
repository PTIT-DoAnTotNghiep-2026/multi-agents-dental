from typing import Literal
from copy import deepcopy
from pydantic import BaseModel, ConfigDict

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

class Citation(StrictModel):
    evidence_id: str
    source_id: str
    chunk_id: str
    warehouse: Literal['internal', 'public']

class Evidence(Citation):
    title: str
    content: str
    metadata: dict

def evidence_bundle(documents, prefix, warehouse):
    evidence = []
    for i, doc in enumerate(documents, 1):
        if doc.metadata.get('warehouse') != warehouse:
            raise ValueError('Đoạn tài liệu thuộc sai kho')
        source_id = doc.metadata.get('document_id') or doc.metadata.get('parent_id')
        if not source_id:
            raise ValueError('Thiếu source_id của chunk: ' + doc.id)
        evidence.append(Evidence(evidence_id=f'{prefix}{i}', source_id=source_id, chunk_id=doc.id, warehouse=warehouse, title=doc.title, content=doc.content, metadata=deepcopy(doc.metadata)))
    return evidence

def citation_of(evidence):
    return Citation.model_validate(evidence.model_dump(include=set(Citation.model_fields)))
