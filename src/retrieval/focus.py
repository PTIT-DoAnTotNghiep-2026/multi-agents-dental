"""Experimental extractive context selection, never an answerability classifier.

Keeps immutable source IDs and character offsets. No medical QA rules or LLM calls.
"""
import re
import time
import numpy as np
from src.retrieval.sparse import _PositiveIDFBM25, tokenize


class EvidenceFocus:
    def __init__(self, encoder=None, max_chars=4200, per_source=2):
        if max_chars < 1200 or per_source < 1:
            raise ValueError('Invalid focus budget')
        self.encoder = encoder
        self.max_chars = max_chars
        self.per_source = per_source
        self._cache = {}

    def _encoder(self):
        if self.encoder is None:
            from src.retrieval.embeddings import LocalE5Embeddings
            self.encoder = LocalE5Embeddings()
        return self.encoder

    @staticmethod
    def facets(question):
        # Broad query plus clauses, without assigning unsupported clinical labels.
        parts = re.split(r';|\?\s+|\bvà\b|\bcòn\b|\bso với\b', question, flags=re.I)
        return list(dict.fromkeys([question] + [p.strip(' ,?') for p in parts if len(p.split()) >= 4]))[:4]

    @staticmethod
    def units(text):
        # Overlapping paragraph windows keep headings, conditions and list context.
        paras = list(re.finditer(r'\S[\s\S]*?(?=\n\s*\n|\Z)', text))
        spans = []
        for i, p in enumerate(paras):
            end = paras[i+1].end() if i+1 < len(paras) and p.end()-p.start() < 900 else p.end()
            spans.append((p.start(), end))
        return list(dict.fromkeys(spans)) or [(0, len(text))]

    def select(self, question, evidence):
        started = time.perf_counter()
        if not evidence:
            return [], dict(method='extractive_focus_v2_guarded', selections=[], answerability='not_assessed')
        candidates = [(i, a, b, e.content[a:b]) for i, e in enumerate(evidence) for a, b in self.units(e.content)]
        queries = self.facets(question)
        bm = _PositiveIDFBM25([tokenize(c[3]) for c in candidates])
        lex = np.asarray([bm.get_scores(tokenize(q)) for q in queries])
        lex /= np.maximum(lex.max(axis=1, keepdims=True), 1e-9)
        encoder = self._encoder()
        # Oversized paragraphs remain intact and receive lexical ranking only.
        # Never truncate a condition or negation to make an embedding fit.
        texts = ['passage: '+c[3] for c in candidates]
        lengths = encoder.token_lengths(texts)
        eligible = [i for i, n in enumerate(lengths) if n <= 512]
        unranked_sources = {candidates[i][0] for i,n in enumerate(lengths) if n > 512}
        semantic = np.zeros_like(lex)
        missing = [i for i in eligible if texts[i] not in self._cache]
        if missing:
            vectors = encoder.encode_inputs([texts[i] for i in missing])
            for i, vector in zip(missing, vectors): self._cache[texts[i]] = vector
        qv = encoder.encode_inputs(['query: '+q for q in queries])
        if eligible:
            sims = qv @ np.asarray([self._cache[texts[i]] for i in eligible]).T
            semantic[:, eligible] = np.clip(sims, 0, 1)
        scores = .55 * semantic + .45 * lex
        selected = set()
        # At least one candidate per retrieved source: do not silently erase a
        # competing source merely because it has weaker query similarity.
        for source in range(len(evidence)):
            ids = [i for i,c in enumerate(candidates) if c[0] == source]
            selected.add(max(ids, key=lambda i: (float(scores[:, i].max()), -i)))
        for row in scores:
            counts = {source:sum(candidates[i][0] == source for i in selected) for source in range(len(evidence))}
            for i in sorted(range(len(candidates)), key=lambda i: (-float(row[i]), i)):
                if i in selected or counts[candidates[i][0]] >= self.per_source: continue
                if sum(len(candidates[j][3]) for j in selected)+len(candidates[i][3]) > self.max_chars: continue
                selected.add(i)
                break
        result=[];trace=[]
        for source, e in enumerate(evidence):
            spans = sorted((candidates[i][1], candidates[i][2]) for i in selected if candidates[i][0] == source)
            merged=[]
            for a,b in spans:
                if merged and a <= merged[-1][1]: merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
                else: merged.append((a,b))
            content='\n\n[…]\n\n'.join(e.content[a:b] for a,b in merged)
            # Do not let short embeddable treatment passages displace a long
            # causal passage that could not receive a comparable semantic score.
            if source in unranked_sources:
                content=e.content;merged=[(0,len(e.content))]
            # Fall back to the entire source when selection does not shorten it.
            if len(content) >= len(e.content):content=e.content;merged=[(0,len(e.content))]
            result.append(e.model_copy(update={'content':content}))
            trace.append(dict(evidence_id=e.evidence_id,chunk_id=e.chunk_id,
                fallback='full_source_unscored_long_unit' if source in unranked_sources else None,
                spans=[dict(start=a,end=b,text=e.content[a:b]) for a,b in merged]))
        if len(self._cache)>4096:self._cache.clear()
        return result,dict(method='extractive_focus_v2_guarded',facets=queries,selections=trace,
            input_chars=sum(len(e.content) for e in evidence),output_chars=sum(len(e.content) for e in result),
            milliseconds=(time.perf_counter()-started)*1000,answerability='not_assessed',
            note='Extracts are relevance candidates, not certified support; source disagreement may remain.')
