import json
import time
from types import SimpleNamespace

from src.graph.assistant_pipeline import create_assistant_pipeline
from src.agents.supplement_synthesis import SupplementSynthesisAgent
from src.agents.contracts import evidence_bundle
from src.rag.base import DentalDocument
from tests.test_open_supplement import Retriever, Model
from src.agents.open_supplement import OpenSupplementAgent


def test_a5_returns_text_to_a1_once():
    contexts=[]
    class A1:
        def plan(self, ctx):
            contexts.append(ctx)
            first=len(contexts)==1
            return {'raw_output':json.dumps(dict(decision='route' if first else 'respond',
                targets=['A5'] if first else [],image_ids=['img'] if first else [],service_topics=[],
                resolved_request='Đọc chữ' if first else None,message=None if first else 'Đã đọc nội dung ảnh.'))}
    graph=create_assistant_pipeline(A1(),vision_runner=lambda p,q:{'message':'NỘI DUNG ĐÃ ĐỌC'})
    result=graph.invoke({'input':{'message':'Đọc chữ trong ảnh','attachments':[
        dict(id='img',filename='a.png',kind='document',readable=True)]},'image_paths':{'img':'test.png'}})
    assert len(contexts)==1
    assert result['message']=='NỘI DUNG ĐÃ ĐỌC' and result['message_origin']=='a1_image_result'
    assert result['vision_done'] and result['executed_targets']==['A5']


def test_byt_adequate_response_skips_network_and_gap_searches_once():
    r=Retriever()
    out=OpenSupplementAgent(r,Model('Nội dung bổ sung [P1].'),local_first=True).run('Q')
    assert out['status']=='added' and r.calls==0
    r=Retriever()
    out=OpenSupplementAgent(r,Model('Chưa có căn cứ công khai phù hợp.'),local_first=True).run('Q')
    assert out['status']=='insufficient_evidence' and r.calls==1


def test_a3_error_never_removes_valid_a2_and_bad_rewrite_falls_back():
    e=evidence_bundle([DentalDocument(id='d',title='Source',content='Evidence',
        metadata={'warehouse':'internal','document_id':'doc'})],'I','internal')[0]
    class BadModel:
        identity={'type':'test'}
        def invoke(self,messages):
            return SimpleNamespace(content=json.dumps({'draft_response':'Unsupported [P99]'}),response_metadata={})
    out=SupplementSynthesisAgent(BadModel()).run(dict(question='Q',
        a2_answer={'status':'answered','text':'Nội dung A2 [I1].'},internal_evidence=[e.model_dump()],
        review={'citation_integrity_ok':True},supplementation={'status':'error','error':'offline'}))
    assert out['status']=='answered' and 'Nội dung A2' in out['message'] and '[I1]' in out['message']
    assert not out['model_used'] and out['rewrite_error']


def test_vision_clinical_adapter_output_is_not_forwarded_as_document_text():
    from src.agents.local_vision import analyze_image
    class Client:
        def __init__(self): self.calls=[]
        def generate(self, role, **kw):
            self.calls.append(kw)
            if kw.get('variant')=='base':
                return {'raw_output':json.dumps({'extracted_text':'Principal stresses; Principal strains','limitations':''}),
                        'identity':{'variant':'base'}}
            return {'raw_output':json.dumps(dict(image_type='clinical_photo',anatomical_regions=[],teeth_involved=[],
                detected_pathologies=[],preliminary_impression='Wrong clinical impression'))}
    client=Client(); out=analyze_image(client,'test.png','Đọc tiêu đề')
    assert out['message']=='Principal stresses; Principal strains'
    assert 'Wrong clinical impression' not in out['message']
    assert client.calls[1]['variant']=='base' and out['fallback_reason']


def test_pubmed_terminology_fallback_preserves_varnish_and_children():
    from src.rag.bilingual_queries import BilingualQueries
    from src.rag.pubmed_live import clean_search_terms
    class BadTranslation:
        identity={'type':'test'}
        def translate(self,*a): return 'fluoride tablets'
    result=BilingualQueries(BadTranslation())('Hiệu quả véc ni fluor phòng sâu răng ở trẻ em?')
    english=next(q['text'] for q in result['queries'] if q['language']=='en')
    assert 'varnish' in english and 'children' in english and 'tablets' not in english
    assert 'children' in clean_search_terms(english)
    assert 'say' not in clean_search_terms('What do systematic reviews say about fluoride varnish dental caries in children?')


def test_a4_cannot_add_a_new_fact_under_existing_citation():
    e=evidence_bundle([DentalDocument(id='d',title='Source',content='Evidence',
        metadata={'warehouse':'internal','document_id':'doc'})],'I','internal')[0]
    class HallucinatingModel:
        identity={'type':'test'}
        def invoke(self,messages):
            return SimpleNamespace(content=json.dumps({'key_claims':[dict(claim_id='c1',
                text='Thông tin tự thêm không có trong A2.',citations=['I1'])]}),response_metadata={})
    out=SupplementSynthesisAgent(HallucinatingModel()).run(dict(question='Q',
        a2_answer={'status':'answered','text':'Nội dung có căn cứ [I1].'},internal_evidence=[e.model_dump()],
        review={'citation_integrity_ok':True},supplementation={'status':'insufficient_evidence'}))
    assert not out['model_used'] and 'Thông tin tự thêm' not in out['message']
    assert 'Nội dung có căn cứ' in out['message']


def test_pubmed_animal_exclusion_uses_boolean_not_without_and():
    from src.rag.pubmed_live import PubMedLiveSearcher
    searcher=PubMedLiveSearcher()
    queries=[]
    searcher._esearch=lambda term,**kw: queries.append(term) or []
    searcher._search_ncbi('fluoride varnish dental caries children',time.monotonic()+5)
    assert queries and all(' AND NOT (' not in q and ' NOT ("Animals"' in q for q in queries)
