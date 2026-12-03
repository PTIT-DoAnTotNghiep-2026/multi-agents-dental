from types import SimpleNamespace
from src.agents.open_supplement import OpenSupplementAgent
from src.rag.base import DentalDocument


class Retriever:
    def __init__(self):
        self.calls = 0
    def search_local(self, *a, **kw):
        return [DentalDocument(id="byt", title="BYT", content="Local evidence")]
    def search_pubmed(self, *a, **kw):
        self.calls += 1
        return [DentalDocument(id="pm", title="Study", content="Public abstract")]


class Model:
    def __init__(self, text):
        self.text = text
    def invoke(self, messages):
        return SimpleNamespace(content=self.text, response_metadata={})


def test_unknown_coverage_searches_live_even_with_local_hits():
    r = Retriever()
    out = OpenSupplementAgent(r, Model("Thông tin bổ sung [P2].")).run("Question", "Draft")
    assert r.calls == 1 and out["status"] == "added"
    assert out["can_veto_a2"] is False
    assert [d["id"] for d in out["evidence"]] == ["byt", "pm"]


def test_sufficient_byt_skips_live():
    r = Retriever()
    out = OpenSupplementAgent(r, Model("Thông tin [P1]."), coverage_check=lambda q, d: True).run("Q")
    assert r.calls == 0 and out["status"] == "added"


def test_invalid_citation_does_not_veto_a2():
    out = OpenSupplementAgent(Retriever(), Model("Thông tin [P9].")).run("Q", "A2 unchanged")
    assert out["status"] == "error" and not out["can_veto_a2"]


def test_network_failure_keeps_byt():
    class Broken(Retriever):
        def search_pubmed(self, *a, **kw):
            raise OSError("offline")
    out = OpenSupplementAgent(Broken(), Model("Thông tin [P1].")).run("Q")
    assert out["status"] == "added" and "pubmed_error" in out["trace"]


def test_open_supplement_uses_unified_a3_prompt_and_strips_internal_citations():
    from src.training.a3_v2_protocol import build_a3_user_message, strip_internal_citations

    assert strip_internal_citations("Viêm lợi do mảng bám [I1]. Ngoài ra có [I2, I3]!") == "Viêm lợi do mảng bám. Ngoài ra có!"
    assert strip_internal_citations("   ") == "(Chưa có bản nháp)"

    captured = {}

    class CapturingModel:
        def invoke(self, messages):
            captured["system"] = messages[0].content
            captured["user"] = messages[1].content
            return SimpleNamespace(content="Thông tin bổ sung từ nghiên cứu [P2].", response_metadata={})

    class TwoSourceFake:
        def search_local(self, *a, **kw):
            return [
                DentalDocument(
                    id="byt-1",
                    title="Hướng dẫn chẩn đoán",
                    content="Nội dung BYT đầy đủ.",
                    metadata={"source": "byt", "source_url": "https://kcb.vn/doc.pdf", "heading_path": ["Hướng dẫn chẩn đoán", "1. Mục chính"]},
                )
            ]

        def search_pubmed(self, *a, **kw):
            return [
                DentalDocument(
                    id="pubmed-pmid-999",
                    title="Trial title",
                    content="Trial title\nReview > Journal (2025) > Abstract\nPartial chunk.",
                    metadata={
                        "source": "pubmed",
                        "pmid": "999",
                        "source_url": "https://pubmed.ncbi.nlm.nih.gov/999/",
                        "heading_path": ["Review", "Journal (2025)", "Abstract"],
                        "full_abstract": "Full abstract including RESULTS and CONCLUSION.",
                    },
                )
            ]

    out = OpenSupplementAgent(TwoSourceFake(), CapturingModel()).run("Câu hỏi thử?", "Ý A2 [I1] và [I2].")
    assert out["status"] == "added"
    assert "[I1]" not in captured["user"] and "[I2]" not in captured["user"]
    assert "Bản nháp A2:\nÝ A2 và." in captured["user"]
    assert "Mục: 1. Mục chính\n" in captured["user"]
    assert "Mục: Tóm tắt bài báo (Abstract) - PMID: 999\n" in captured["user"]
    assert "Full abstract including RESULTS and CONCLUSION." in captured["user"]
    assert captured["user"] == build_a3_user_message(
        "Câu hỏi thử?",
        "Ý A2 [I1] và [I2].",
        TwoSourceFake().search_local() + TwoSourceFake().search_pubmed(),
    )
