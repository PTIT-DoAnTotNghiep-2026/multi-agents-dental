"""Defaults used by retrieval; deployment paths live in config/models.json."""
from types import SimpleNamespace

settings=SimpleNamespace(RAG_TOP_K=3,DENSE_WEIGHT=.6,SPARSE_WEIGHT=.4,RRF_K=60)
