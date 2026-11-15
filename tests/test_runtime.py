import json
from types import SimpleNamespace
from src.workflows.assistant import create_assistant_pipeline
from src.protocols.supervisor import A1Input,validate_pair
from src.agents.internal import parse_answer
from src.protocols.evidence import evidence_bundle
from src.retrieval.documents import DentalDocument
from src.agents.synthesis import SupplementSynthesisAgent


def test_supervisor_roundtrip():
    context=A1Input(message='Sâu răng là gì?').model_dump()
    target=dict(decision='route',targets=['A2'],service_topics=[],image_ids=[],
                resolved_request='Sâu răng là gì?',message=None)
    assert validate_pair(context,target)[1]==target


def test_image_returns_to_supervisor_without_synthesis():
    class A1:
        def plan(self,context):
            return {'raw_output':json.dumps(dict(decision='route',targets=['A5'],image_ids=['img'],
                service_topics=[],resolved_request='Đọc ảnh',message=None))}
    graph=create_assistant_pipeline(A1(),vision_runner=lambda p,q:{'message':'Nội dung ảnh'})
    result=graph.invoke({'input':{'message':'Đọc chữ trong ảnh','attachments':[
        dict(id='img',filename='test.png',kind='document',readable=True)]},'image_paths':{'img':'test.png'}})
    assert result['message']=='Nội dung ảnh' and result['executed_targets']==['A5']


def test_internal_source_and_synthesis_fallback():
    evidence=evidence_bundle([DentalDocument(id='test',title='Nguồn',content='Nội dung nguồn.',
        metadata={'warehouse':'internal','document_id':'source'})],'I','internal')
    answer=parse_answer('Nội dung nguồn. [I1]',evidence)
    class Model:
        identity={'type':'test'}
        def invoke(self,messages):
            return SimpleNamespace(content=json.dumps({'key_claims':[
                dict(claim_id='c1',text='Ý không có trong đầu vào.',citations=['I1'])]}),response_metadata={})
    result=SupplementSynthesisAgent(Model()).run(dict(question='Câu hỏi',a2_answer=answer.model_dump(),
        internal_evidence=[e.model_dump() for e in evidence],review={'citation_integrity_ok':True},
        supplementation={'status':'error','error':'Network unavailable'}))
    assert not result['model_used'] and 'Nội dung nguồn.' in result['message']
    assert 'Ý không có' not in result['message']
