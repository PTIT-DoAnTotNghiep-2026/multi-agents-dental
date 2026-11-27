from types import SimpleNamespace
from src.agents.reading import planned_messages,question_parts
from src.agents.internal import InternalAnswerAgent,make_messages
from src.protocols.evidence import Evidence
from src.retrieval.question_focus import QuestionEvidenceFocus


class Tokenizer:
    def __call__(self,text,**kwargs):
        return {'offset_mapping':[(i,i+1) for i in range(len(text))]}


class Ranker:
    tokenizer=Tokenizer()
    last_run={}
    def rerank(self,query,documents,top_k):
        self.last_run={'truncated_pairs':0}
        return sorted([d.model_copy(update={'score':10. if 'nguyên nhân' in d.content.lower() else 0.}) for d in documents],key=lambda d:-d.score)


def ev(content,eid):
    return Evidence(evidence_id=eid,source_id='source'+eid,chunk_id='chunk'+eid,warehouse='internal',title='Nguồn',content=content,metadata={'warehouse':'internal'})


def test_can_drop_unrelated_source_without_renumbering():
    original=[ev('Cách xử trí là trấn an.','I1'),ev('2.6. Nguyên nhân:\n\nNếu có điều kiện A thì không thực hiện.','I2')]
    before=[e.model_dump() for e in original]
    out,trace=QuestionEvidenceFocus(Ranker()).select('Nguyên nhân là gì?',original)
    assert [e.evidence_id for e in out]==['I2']
    assert 'không thực hiện' in out[0].content
    assert trace['answerability']=='not_assessed'
    assert [e.model_dump() for e in original]==before
    for t in trace['selections']:
        source=next(e for e in original if e.evidence_id==t['evidence_id'])
        assert all(source.content[s['start']:s['end']]==s['text'] for s in t['spans'])


def test_question_plan_preserves_requested_parts_and_existing_source_ids():
    q='Đặc điểm là gì và khi nào không thực hiện?'
    assert len(question_parts(q))==2
    messages=planned_messages(q,[ev('Nếu A thì không thực hiện.','I3')])
    assert '[I3]' in messages[1]['content'] and '[I1]' not in messages[1]['content']
    assert 'khi nào không thực hiện' in messages[1]['content']
    assert 'chỉ thiếu một phần' in messages[0]['content']


def test_optional_writer_keeps_one_llm_call_and_default_contract():
    class Model:
        def __init__(self):self.messages=[]
        def invoke(self,messages):
            self.messages.append(messages)
            return SimpleNamespace(content='Thông tin trong nguồn. [I2]',response_metadata={})
    evidence=[ev('Thông tin trong nguồn.','I2')]
    model=Model();answer=InternalAnswerAgent(model,message_builder=planned_messages).run('Thông tin gì?',evidence)
    assert answer.status=='answered' and len(model.messages)==1
    default=Model();InternalAnswerAgent(default).run('Thông tin gì?',evidence)
    assert default.messages[0][0].content==make_messages('Thông tin gì?',evidence)[0]['content']
