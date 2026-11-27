"""Assemble the active five-agent workflow. No legacy verifier or training code."""
from types import SimpleNamespace
from src.paths import ROOT,load_config,file_hash
from src.inference.client import SharedQwenClient,AgentChatModel,create_inference_client
from src.workflows.assistant import create_assistant_pipeline
from src.workflows.knowledge import create_internal_answer_pipeline
from src.agents.internal import InternalAnswer,PROTOCOL
from src.protocols.relation_answer import PROTOCOL as RELATION_PROTOCOL
from src.protocols.thinking_answer import PROTOCOL as THINKING_PROTOCOL
from src.agents.public import OpenSupplementAgent
from src.agents.synthesis import SupplementSynthesisAgent
from src.agents.vision import analyze_image
from src.protocols.evidence import Evidence,citation_of
from src.protocols.public_answer import extract_public_citations
from src.agents.context import parse_request


def matches(item,doc):
    return (doc is not None and item['content']==doc.content and item['title']==doc.title and
            {k:v for k,v in item['metadata'].items() if k!='retrieval'}==
            {k:v for k,v in doc.metadata.items() if k!='retrieval'})


class KnowledgeBackend:
    def __init__(self,models,config,protocol=PROTOCOL):
        self.models,self.config=models,config
        self.protocol=protocol
        self.runtime=None
        self.progress_callback=None

    def warmup(self):
        if self.runtime is not None:return self.runtime
        from src.retrieval.embeddings import LocalE5Embeddings
        from src.retrieval.internal import InternalHybridRetriever
        from src.retrieval.factory import build_public
        encoder=LocalE5Embeddings()
        internal=InternalHybridRetriever.from_disk(ROOT/self.config['internal_index'],encoder=encoder,
            candidate_k=self.config.get('candidate_k',30))
        internal.dense_retriever._disk_index.encoder
        for name,sha in internal.dense_retriever._disk_index.manifest['source_files'].items():
            if file_hash(ROOT/name)!=sha:raise ValueError('Corpus nội bộ khác index: '+name)
        public=build_public(ROOT/self.config['public_index'],encoder,self.config,ROOT)
        pipeline=create_internal_answer_pipeline(internal,self.models['A2'],
            OpenSupplementAgent(public,self.models['A3'],local_first=True), protocol=self.protocol)
        self.runtime=SimpleNamespace(encoder=encoder,internal=internal,public=public,pipeline=pipeline)
        return self.runtime

    def __call__(self,request):
        runtime=self.warmup()
        question=request['question'];history=request.get('history',[])
        query=question;strategy='current_user'
        if not parse_request(question)[0]:
            previous=next((h['content'] for h in reversed(history) if h['role']=='user'),None)
            if previous and previous!=question:
                candidate=question+'\n'+previous
                if runtime.encoder.token_lengths(['query: '+candidate])[0]<=512:
                    query,strategy=candidate,'current_and_previous_user'
        if runtime.encoder.token_lengths(['query: '+query])[0]>512:
            raise ValueError('KNOWLEDGE_INPUT_TOO_LONG')
        state=dict(question=question,retrieval_query=query,conversation={'history':history},trace=[],model_calls=[])
        for event in runtime.pipeline.stream(state,stream_mode='updates'):
            for node,update in event.items():
                state.update(update)
                if self.progress_callback:self.progress_callback(node,update.get('status'))
        internal_catalog={d.id:d for d in runtime.internal.documents}
        evidence={e['evidence_id']:e for e in state.get('internal_evidence',[])}
        issues=[]
        for key,item in evidence.items():
            if not matches(item,internal_catalog.get(item['chunk_id'])):issues.append(key)
        if state.get('a2_answer'):
            answer=InternalAnswer.model_validate(state['a2_answer'])
            for c in answer.citations:
                if c.evidence_id not in evidence or c!=citation_of(Evidence.model_validate(evidence[c.evidence_id])):
                    issues.append(c.evidence_id)
        state['review']=dict(citation_integrity_ok=not issues,citation_integrity_issues=issues)
        supplement=state.get('supplementation',{})
        if supplement.get('status')=='added':
            items={d['context_id']:d for d in supplement['evidence']}
            public_catalog=runtime.public.document_catalog()
            used=extract_public_citations(supplement['text'])
            valid=bool(used) and all(k in items and matches(items[k],public_catalog.get(items[k]['id'])) for k in used)
            supplement['citation_integrity_ok']=valid
            if not valid:supplement.update(status='error',error='Nguồn A3 không khớp dữ liệu truy xuất')
        if issues:state['status']='needs_review'
        state['retrieval_context']=dict(query=query,strategy=strategy,public_source=runtime.public.last_trace)
        return state


class AssistantBundle:
    def __init__(self,config_path=None,backend=None):
        self.config=load_config(config_path)
        self.client=create_inference_client(config_path or ROOT/'config/runtime.json',backend=backend)
        self.models={role:AgentChatModel(self.client,role) for role in ('A1','A2','A3','A4')}
        protocol=getattr(self.client, 'a2_protocol', self.config['text_models']['a2_protocol'])
        if protocol not in (PROTOCOL, RELATION_PROTOCOL, THINKING_PROTOCOL) or self.config['text_models']['a3_protocol']!='a3_supplement_v1':
            raise ValueError('Cấu hình sai giao thức A2/A3')
        self.on_progress=None
        self.backend=KnowledgeBackend(self.models,self.config['knowledge'],protocol)
        self.backend.progress_callback=lambda n,s:self.on_progress(n,s) if self.on_progress else None
        self.graph=create_assistant_pipeline(self.client,self.backend,synthesis_agent=SupplementSynthesisAgent(self.models['A4']),
            vision_runner=self.analyze_image if self.config['vision'].get('enabled') else None)

    def warmup(self):
        self.client.ensure_started()
        self.backend.warmup()
        return self.client.identity

    def analyze_image(self,path,question):return analyze_image(self.client,path,question)

    def close(self):self.client.close()
