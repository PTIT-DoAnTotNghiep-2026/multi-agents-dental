"""Cross-encoder evidence selection experiment. Source IDs/offsets remain immutable."""
import re
import time
from src.agents.reading import question_parts
from src.retrieval.documents import DentalDocument


class QuestionEvidenceFocus:
    def __init__(self, reranker=None, margin=4.0, per_question=3):
        if margin < 0 or per_question < 1: raise ValueError('Invalid selection configuration')
        self.reranker=reranker
        self.margin=margin
        self.per_question=per_question

    def _ranker(self):
        if self.reranker is None:
            from src.retrieval.reranker import LocalReranker
            self.reranker=LocalReranker(batch_size=4,threads=4)
        return self.reranker

    @staticmethod
    def paragraphs(text):
        paras=list(re.finditer(r'\S[\s\S]*?(?=\n\s*\n|\Z)',text))
        spans=[]
        for i,p in enumerate(paras):
            start=p.start()
            if i:
                prev=paras[i-1].group().strip()
                heading=(len(prev)<180 and (prev.endswith(':') or re.match(r'^\d+(?:\.\d+)*[.)]?\s',prev)))
                continuation=re.match(r'^(?:Các .* trên|Trong trường hợp này|Vì vậy|Do đó|Tuy nhiên)',p.group(),re.I)
                if heading or continuation:start=paras[i-1].start()
            spans.append((start,p.end()))
        return list(dict.fromkeys(spans)) or [(0,len(text))]

    def select(self,question,evidence):
        started=time.perf_counter()
        trace=dict(method='question_cross_encoder_v1',answerability='not_assessed',selections=[],
                   note='Relative ranking scores are not calibrated proof of support or completeness.')
        if not question.strip():raise ValueError('Empty question')
        if not evidence:return [],trace
        ranker=self._ranker()
        # Small scoring windows; retained excerpts are whole parent paragraphs.
        # Do not rank a long paragraph solely from its first 512 tokens.
        windows=[];parents={}
        for source,e in enumerate(evidence):
            for a,b in self.paragraphs(e.content):
                tokens=ranker.tokenizer(e.content[a:b],add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
                for offset in range(0,max(1,len(tokens)),192):
                    span=tokens[offset:offset+256]
                    x,y=(a+span[0][0],a+span[-1][1]) if span else (a,b)
                    wid=f'{source}:{a}:{b}:{offset}'
                    windows.append(DentalDocument(id=wid,title='',content=e.content[x:y],metadata={'content_includes_title':True}))
                    parents[wid]=(source,a,b)
                    if offset+256>=len(tokens):break
        queries=list(dict.fromkeys([question]+question_parts(question)))
        selected=set();ranks=[]
        for query in queries:
            hits=ranker.rerank(query,windows,top_k=len(windows))
            if ranker.last_run.get('truncated_pairs',0):
                return evidence,{**trace,'fallback':'unscored_truncated_pair','milliseconds':(time.perf_counter()-started)*1000}
            best=hits[0].score if hits else None
            chosen=[]
            for h in hits:
                if h.score < best-self.margin:continue
                parent=parents[h.id]
                if parent not in chosen:chosen.append(parent)
                if len(chosen)>=self.per_question:break
            selected.update(chosen)
            ranks.append(dict(query=query,top=[dict(window=h.id,score=h.score,parent=parents[h.id]) for h in hits[:6]]))
        out=[]
        for i,e in enumerate(evidence):
            spans=sorted((a,b) for source,a,b in selected if source==i)
            merged=[]
            for a,b in spans:
                if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
                else:merged.append((a,b))
            if not merged:continue
            content='\n\n[…]\n\n'.join(e.content[a:b] for a,b in merged)
            if len(content)>=len(e.content):content=e.content;merged=[(0,len(e.content))]
            out.append(e.model_copy(update={'content':content}))
            trace['selections'].append(dict(evidence_id=e.evidence_id,chunk_id=e.chunk_id,
              spans=[dict(start=a,end=b,text=e.content[a:b]) for a,b in merged]))
        if not out:return evidence,{**trace,'fallback':'no_ranked_candidates','milliseconds':(time.perf_counter()-started)*1000}
        trace.update(queries=queries,ranks=ranks,input_chars=sum(len(e.content) for e in evidence),
                     output_chars=sum(len(e.content) for e in out),milliseconds=(time.perf_counter()-started)*1000)
        return out,trace
