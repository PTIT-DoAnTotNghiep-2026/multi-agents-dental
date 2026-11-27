import numpy as np
from src.protocols.evidence import Evidence
from src.retrieval.focus import EvidenceFocus


class Encoder:
    def token_lengths(self, texts): return [len(s)//3 for s in texts]
    def encode_inputs(self, texts):
        return np.asarray([[1.,0.] if 'đặc điểm' in s else [0.,1.] for s in texts])


def evidence(text, eid='I2'):
    return Evidence(evidence_id=eid,source_id='s',chunk_id='c'+eid,warehouse='internal',title='Tài liệu',content=text,metadata={'warehouse':'internal'})


def test_extracts_preserve_original_offsets_ids_and_input():
    src=[evidence('Đặc điểm.\n\nNếu có điều kiện thì không thực hiện.\n\nMột ý khác.'),evidence('Nguồn thứ hai không đồng ý.', 'I3')]
    before=[e.model_dump() for e in src]
    out,trace=EvidenceFocus(Encoder()).select('Đặc điểm là gì và khi nào không thực hiện?',src)
    assert [e.model_dump() for e in src]==before
    assert [e.evidence_id for e in out]==['I2','I3']
    for e,t in zip(src,trace['selections']):
        assert all(e.content[s['start']:s['end']]==s['text'] for s in t['spans'])
    assert trace['answerability']=='not_assessed'


def test_long_negated_paragraph_is_never_truncated_for_embedding():
    text='Nếu ' + 'điều kiện '*400 + 'không được thực hiện.'
    out,_=EvidenceFocus(Encoder()).select('Có được thực hiện không?',[evidence(text)])
    assert out[0].content==text


def test_empty_context_is_not_fabricated():
    out,trace=EvidenceFocus(Encoder()).select('Câu hỏi',[])
    assert out==[] and trace['selections']==[]


def test_unscored_long_cause_cannot_be_displaced_by_short_treatment():
    text='Nguyên nhân: ' + 'điều kiện '*400 + 'không được bỏ.\n\nXử trí.\n\nTrấn an.'
    out,trace=EvidenceFocus(Encoder()).select('Vì sao xảy ra?', [evidence(text)])
    assert out[0].content==text
    assert trace['selections'][0]['fallback']=='full_source_unscored_long_unit'
