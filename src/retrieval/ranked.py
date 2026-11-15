"""Hybrid candidate retrieval followed by the shared public reranker."""
from src.retrieval.hybrid import HybridRetriever


class RerankedRetriever:
    def __init__(self,retriever,reranker,candidate_k):
        self.retriever,self.reranker,self.candidate_k=retriever,reranker,candidate_k
        self.min_rerank_logit=None
        self.last_run={}

    @property
    def documents(self):return self.retriever.documents

    @classmethod
    def from_disk(cls,directory,reranker,encoder=None,candidate_k=8):
        return cls(HybridRetriever.from_disk(directory,encoder=encoder,candidate_k=candidate_k),reranker,candidate_k)

    def retrieve(self,query,top_k=3):
        candidates=self.retriever.retrieve(query,top_k=self.candidate_k)
        return self.rank_candidates(query,candidates,top_k)

    def rank_candidates(self,query,candidates,top_k=3):
        results=self.reranker.rerank(query,candidates,top_k=top_k)
        self.last_run=self.reranker.last_run.copy()
        if self.min_rerank_logit is not None:
            results=[d for d in results if d.score>=self.min_rerank_logit]
        return results
