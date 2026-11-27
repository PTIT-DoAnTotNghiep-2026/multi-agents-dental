import json
from types import SimpleNamespace

from src.agents.internal import InternalAnswerAgent
from src.agents.public import OpenSupplementAgent
from src.protocols import relation_answer
from src.retrieval.documents import DentalDocument
from src.workflows.knowledge import create_internal_answer_pipeline


def item(aspect, source, quote, relation="supports"):
    return dict(aspect=aspect, candidate_source=source, candidate_quote=quote, relation=relation)


def output(rows, answer):
    return json.dumps(dict(sub_questions=rows, answer=answer), ensure_ascii=False)


class Model:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=next(self.responses))


def test_validator_checks_normalized_quote_and_relation_before_answer_citations():
    rows = [item("Mục A", "I1", "Cổng   xanh"), item("Mục B", "I2", "Cổng đỏ", "wrong_aspect")]
    _, _, findings, gaps = relation_answer.inspect_output(output(rows, "Cổng xanh [I1]. Cổng đỏ [I2]."),
                                                            {"I1": "Lối vào: Cổng xanh", "I2": "Cổng đỏ"})
    assert findings == ["answer dẫn [I2] ngoài các mục supports hợp lệ"]
    assert gaps == ["Mục B"]


def test_pipeline_keeps_valid_answer_when_repair_drops_it_and_focuses_a3():
    valid = item("Mục A", "I1", "Cổng xanh")
    broken = item("Mục B", "I2", "Sai nguyên văn")
    draft = output([valid, broken], "Cổng xanh. [I1]\nGiờ mở cửa sai. [I2]")
    repair = output([item("Mục B", "I2", "Mở lúc chín giờ")], "Mở lúc chín giờ. [I2]")
    model = Model(draft, repair)
    docs = [DentalDocument(id=f"chunk{i}", title="Tài liệu", content=content,
                           metadata={"warehouse": "internal", "document_id": "doc"})
            for i, content in enumerate(("Cổng xanh", "Mở lúc chín giờ"))]
    retriever = SimpleNamespace(retrieve=lambda query, top_k: docs)
    seen = {}

    def supplement(question, draft, **kwargs):
        seen.update(question=question, draft=draft, **kwargs)
        return {"status": "insufficient_evidence"}

    pipeline = create_internal_answer_pipeline(retriever, model, SimpleNamespace(run=supplement),
                                               protocol=relation_answer.PROTOCOL)
    result = pipeline.invoke({"question": "Hỏi hai mục", "retrieval_query": "Hai mục của thư viện"})
    assert len(model.calls) == 2
    assert "Câu trích cho ý 2 không nằm trong [I2]" in model.calls[1][-1].content
    assert result["a2_answer"]["status"] == "partial"
    assert seen == dict(question="Hỏi hai mục", draft="Cổng xanh. [I1]", retrieval_query="Hai mục của thư viện",
                        missing_aspects=["Mục B"])


def test_valid_repair_keeps_previous_answer_and_adds_missing_cited_part():
    from src.protocols.evidence import Evidence

    a = item("Mục A", "I1", "Cổng xanh")
    b = item("Mục B", "I2", "Mở lúc chín giờ")
    model = Model(output([a, b], "Cổng xanh. [I1]"),
                  output([a, b], "Cổng xanh. [I1]\n\nMở lúc chín giờ. [I2]"))
    evidence = [Evidence(evidence_id=row["candidate_source"], source_id="doc", chunk_id=str(i), title="Tài liệu",
                         warehouse="internal", metadata={"warehouse": "internal"}, content=row["candidate_quote"])
                for i, row in enumerate((a, b))]
    agent = InternalAnswerAgent(model, protocol=relation_answer.PROTOCOL)
    result = agent.run("Hỏi hai mục", evidence)
    assert result.status == "answered"
    assert len(result.citations) == 2
    assert len(model.calls) == 2
    assert agent.last_trace[-1]["valid"]


def test_a3_uses_gap_for_search_and_preserves_question_in_prompt():
    search = []
    doc = DentalDocument(id="public1", title="Tài liệu", content="Mở lúc chín giờ", metadata={"warehouse": "public"})
    retriever = SimpleNamespace(search_local=lambda query, top_k: search.append(query) or [doc])
    model = Model("Mở lúc chín giờ. [P1]")
    result = OpenSupplementAgent(retriever, model, local_first=True).run(
        "Hỏi hai mục", "Cổng xanh. [I1]", retrieval_query="Hai mục của thư viện", missing_aspects=["Giờ mở cửa"])
    assert search == ["Giờ mở cửa\nHai mục của thư viện"]
    assert result["status"] == "added"
    prompt = model.calls[0][1].content
    assert all(text in prompt for text in ("Hỏi hai mục", "Cổng xanh", "Giờ mở cửa"))
