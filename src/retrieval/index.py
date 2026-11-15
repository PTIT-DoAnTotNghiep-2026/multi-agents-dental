import json
from pathlib import Path
import numpy as np
from src.retrieval.documents import DentalDocument
from src.retrieval.embeddings import LocalE5Embeddings, file_sha256

class DenseIndex:

    def __init__(self, directory, encoder=None):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['status'] != 'complete' or self.manifest['completed_rows'] != self.manifest['count']:
            raise ValueError('Index chưa chạy xong')
        for name, key in [('records.jsonl', 'records_sha256'), ('vectors.npy', 'vectors_sha256')]:
            if file_sha256(self.directory / name) != self.manifest[key]:
                raise ValueError(f'Index bị thay đổi: {name}')
        self.documents = [DentalDocument.model_validate_json(line) for line in (self.directory / 'records.jsonl').read_text(encoding='utf-8').splitlines()]
        self.vectors = np.load(self.directory / 'vectors.npy', mmap_mode='r', allow_pickle=False)
        if self.vectors.shape != (len(self.documents), self.manifest['encoder']['dimension']) or len(self.documents) != self.manifest['count']:
            raise ValueError('Số vector không khớp số chunk')
        if self.vectors.dtype != np.float32 or not np.isfinite(self.vectors).all() or (not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=0.0001)):
            raise ValueError('Vector trong index không hợp lệ')
        self._encoder = encoder

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = LocalE5Embeddings()
        if self._encoder.identity != self.manifest['encoder']:
            raise ValueError('Model dùng hỏi không khớp model đã tạo index')
        return self._encoder

    def search(self, query, top_k=4, source=None, language=None):
        if top_k < 1:
            raise ValueError('top_k phải dương')
        eligible = np.asarray([i for i, doc in enumerate(self.documents) if (source is None or doc.metadata.get('source') == source) and (language is None or doc.metadata.get('language') == language)], dtype=np.int64)
        if not len(eligible):
            return []
        vector = np.asarray(self.encoder.embed_query(query), dtype=np.float32)
        scores = np.asarray(self.vectors[eligible] @ vector)
        best = np.argsort(-scores, kind='stable')[:top_k]
        return [self.documents[int(eligible[i])].model_copy(deep=True, update={'score': float(scores[i])}) for i in best]
