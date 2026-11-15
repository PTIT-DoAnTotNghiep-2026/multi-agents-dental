"""Read-only dense retrieval over the exported indexes."""
from src.retrieval.documents import BaseRetriever
from src.retrieval.index import DenseIndex


class DenseVectorRetriever(BaseRetriever):
    @classmethod
    def from_disk(cls,directory,encoder=None):
        result=cls()
        result._disk_index=DenseIndex(directory,encoder=encoder)
        result.documents=result._disk_index.documents
        result.vectors=result._disk_index.vectors
        return result

    def retrieve(self,query,top_k=3,source=None,language=None):
        return self._disk_index.search(query,top_k,source,language)

    def add_documents(self,documents):
        raise ValueError('Index chỉ đọc; cần tạo lại index khi thay corpus')
