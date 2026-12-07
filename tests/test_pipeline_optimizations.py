"""Regression & unit tests for pipeline quality and latency optimizations (Items 1-5)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.agents.contracts import evidence_bundle
from src.agents.internal_answer import InternalAnswerAgent, parse_answer
from src.agents.open_supplement import OpenSupplementAgent
from src.agents.question_context import compact_history, prepare_routing_context, resolve_followup_query
from src.agents.supplement_synthesis import (
    A4_SYNTHESIS_V2_PROTOCOL,
    A4_V2_SYSTEM_PROMPT,
    SupplementSynthesisAgent,
)
from src.graph.internal_answer_pipeline import create_internal_answer_pipeline
from src.rag.base import DentalDocument
from src.rag.bm25_retriever import BM25Retriever
from src.rag.internal_hybrid import InternalHybridRetriever
from src.rag.public_retriever import TwoSourcePublicRetriever
from src.rag.pubmed_live import PubMedArticle, PubMedLiveSearcher, article_to_documents
from src.rag.reranker import LocalReranker
from src.rag.reranked_retriever import RerankedRetriever


def test_item1_a4_v2_prompt_parity_and_single_source_bypass():
    import os
    env_train = os.environ.get("A4_V2_TRAIN_PATH", "")
    train_path = Path(env_train) if env_train else None
    if train_path and train_path.exists():
        first_row = json.loads(train_path.read_text(encoding="utf-8").splitlines()[0])
        assert A4_V2_SYSTEM_PROMPT == first_row["messages"][0]["content"]

    e_i1 = evidence_bundle(
        [DentalDocument(id="int-1", title="Giáo trình RHM", content="Nội dung nội bộ.", metadata={"warehouse": "internal", "document_id": "doc-i1"})],
        "I",
        "internal",
    )[0]

    class ShouldNotBeCalledModel:
        identity = {"type": "test-4b"}

        def invoke(self, messages):
            raise AssertionError("A4 LLM should be bypassed when only 1 source answered")

    knowledge_a2_only = {
        "question": "Sâu răng là gì?",
        "a2_answer": {"status": "answered", "text": "**1. Định nghĩa:**\nSâu răng là mất mô cứng [I1]."},
        "internal_evidence": [e_i1.model_dump()],
        "review": {"citation_integrity_ok": True},
        "supplementation": {"status": "insufficient_evidence", "citation_integrity_ok": False},
    }
    out = SupplementSynthesisAgent(ShouldNotBeCalledModel(), protocol=A4_SYNTHESIS_V2_PROTOCOL).run(knowledge_a2_only)
    assert out["single_source_bypass"] is True
    assert out["model_used"] is False
    assert out["status"] == "answered"
    assert "**1. Định nghĩa:**\nSâu răng là mất mô cứng [I1]." in out["message"]
    assert "Nguồn tài liệu:" in out["message"]
    assert "[I1] Giáo trình RHM" in out["message"]


def test_item1_a4_v2_guardrails_accept_conflict_gap_and_nested_numbering():
    e_i1 = evidence_bundle(
        [DentalDocument(id="int-1", title="Giáo trình", content="Nội dung nội bộ.", metadata={"warehouse": "internal", "document_id": "doc-i1"})],
        "I",
        "internal",
    )[0]
    knowledge = {
        "question": "Điều trị và chi phí ra sao?",
        "a2_answer": {"status": "partial", "text": "Khám mỗi 6 tháng [I1]."},
        "internal_evidence": [e_i1.model_dump()],
        "review": {"citation_integrity_ok": True},
        "supplementation": {
            "status": "added",
            "citation_integrity_ok": True,
            "text": "Khám mỗi 12 tháng [P1].",
            "evidence": [
                {
                    "context_id": "P1",
                    "id": "pub-1",
                    "title": "BYT",
                    "content": "Khám mỗi 12 tháng.",
                    "metadata": {"document_id": "doc-p1", "source_url": "https://kcb.vn/doc"},
                }
            ],
        },
    }

    class ConflictAndGapModel:
        identity = {"type": "test-4b"}

        def invoke(self, messages):
            reply = (
                "<think>1. [I1] 6 tháng.\n2. [P1] 12 tháng -> xung đột.</think>\n\n"
                "- **1. Lịch tái khám:**\n"
                "Cần khám định kỳ [I1], [P1].\n\n"
                "Lưu ý xung đột giữa các nguồn: Nguồn nội bộ khuyến nghị 6 tháng, trong khi nguồn công khai nêu 12 tháng.\n\n"
                "Về chi phí điều trị:\n\n"
                "Tài liệu được cung cấp không có thông tin về chi phí."
            )
            return SimpleNamespace(content=reply, response_metadata={})

    out = SupplementSynthesisAgent(ConflictAndGapModel(), protocol=A4_SYNTHESIS_V2_PROTOCOL).run(knowledge)
    assert out["model_used"] is True
    assert out["rewrite_error"] is None
    assert out["conflict_reported"] is True
    assert out["status"] == "partial"


def test_item2_compact_history_followup_intent_and_a2_resolved_history():
    long_turn2 = (
        "Các phương pháp điều trị sâu răng hiện nay [I1], [P1]:\n\n"
        "**1. Nguyên tắc điều trị sâu răng:**\n"
        "- Đối với tổn thương sâu răng sớm: Tăng cường tái khoáng hóa men răng [P1].\n"
        "- Đối với tổn thương đã tạo thành lỗ sâu: Lấy bỏ ngà mủn và hàn kín [P1].\n\n"
        "**2. Các phương pháp điều trị cụ thể:**\n"
        "- **Liệu pháp Fluor:** Sử dụng gel, dung dịch hoặc véc-ni nồng độ cao áp lên bề mặt răng [P1].\n"
        "- **Quy trình hàn kín lỗ sâu phục hồi mô cứng:** Sửa soạn thành, đáy lỗ sâu và hàn kín [P1].\n"
        "- **Trám răng không sang chấn bằng GIC:** Kỹ thuật phục hồi bằng GIC với dụng cụ cầm tay [P2].\n"
        "- **Phục hồi răng bằng mão răng sứ:** Áp dụng khi răng sâu vỡ to [I1].\n"
        "- **Phẫu thuật nhổ răng:** Giải pháp cuối cùng khi không thể bảo tồn [I1].\n\n"
        "Nguồn tài liệu:\n"
        "[I1] Bệnh viện RHM — https://example.org/i1\n"
        "[P1] Hướng dẫn BYT — https://kcb.vn/p1\n"
        "[P2] Quy trình BYT — https://bvdkbaclieu.gov.vn/p2"
    )
    compacted = compact_history([
        {"role": "user", "content": "có những cách điều trị nào"},
        {"role": "assistant", "content": long_turn2},
    ])
    assert len(compacted[1]["content"]) <= 520
    assert "Liệu pháp Fluor" in compacted[1]["content"]
    assert "Nguồn tài liệu:" not in compacted[1]["content"]

    many_turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Lượt {i}"} for i in range(10)]
    proj, detail = prepare_routing_context({
        "message": "Sâu răng là gì?",
        "history": many_turns,
        "attachments": [],
        "capabilities": {"A2": True, "A5": False, "lookup_clinic_service": False},
    })
    assert len(proj["history"]) == 6 and detail["history_trimmed"] is True

    # Guardrail 3 restores dropped second clinical intent in multi-part follow-up
    resolved = resolve_followup_query(
        "phương pháp đầu tiên bạn vừa nói áp dụng khi nào và thực hiện cụ thể ra sao?",
        "Liệu pháp Fluor được áp dụng khi nào?",
        [{"role": "user", "content": "có những cách điều trị sâu răng nào"}, {"role": "assistant", "content": compacted[1]["content"]}],
    )
    assert resolved is not None
    assert "Liệu pháp Fluor" in resolved
    assert "thực hiện cụ thể ra sao" in resolved

    # A2 v3 omits "Câu hỏi trước để hiểu chủ đề:" when question_resolved=True
    doc_i = DentalDocument(id="d1", title="Sâu răng", content="Liệu pháp Fluor tái khoáng hóa men răng.", metadata={"warehouse": "internal", "document_id": "doc1"})

    class CaptureA2Ret:
        last_run = {}
        def retrieve(self, q, top_k=3):
            return [doc_i]

    captured_msgs = []

    class CaptureA2LLM:
        def invoke(self, msgs):
            captured_msgs.append(msgs)
            return SimpleNamespace(content="<think>Chọn [I1]</think>Liệu pháp Fluor giúp tái khoáng [I1].", response_metadata={})

    pipe = create_internal_answer_pipeline(CaptureA2Ret(), CaptureA2LLM(), protocol="a2_thinking_v2")
    out = pipe.invoke({
        "question": "Liệu pháp Fluor áp dụng khi nào?",
        "retrieval_query": "Liệu pháp Fluor áp dụng khi nào?",
        "question_resolved": True,
        "conversation": {"history": [{"role": "user", "content": "có những cách điều trị nào"}]},
    })
    assert out["status"] == "answered"
    assert "Câu hỏi trước để hiểu chủ đề:" not in captured_msgs[0][1].content


def test_item3_pure_refusal_preserves_partial_and_a3_pubmed_trigger_preserves_byt():
    ev_i = evidence_bundle([DentalDocument(id="d1", title="T", content="C", metadata={"warehouse": "internal", "document_id": "doc1"})], "I", "internal")
    # <think> mentions "không đủ căn cứ" for part B, while answer answers part A with [I1]
    ans_partial = parse_answer(
        "Liệu pháp Fluor dùng cho sâu răng sớm [I1].\nVề chi phí thực hiện, tài liệu chưa đề cập.",
        ev_i,
        thinking_mode=True,
        thinking_text="Phần A đủ căn cứ [I1]; phần chi phí không đủ căn cứ.",
    )
    assert ans_partial.status == "partial"

    # Pure scope-only refusal with citations is still insufficient_evidence
    ans_refusal = parse_answer(
        "Hiện tại, tài liệu được cung cấp không đề cập đến chi phí.\n\nPhạm vi tài liệu chỉ nêu quy trình kỹ thuật [I1].",
        ev_i,
        thinking_mode=True,
        thinking_text="Từ chối hoàn toàn.",
    )
    assert ans_refusal.status == "insufficient_evidence"

    # A3: cited clinical "chưa có" must NOT trigger 2nd PubMed pass
    byt_docs = [
        DentalDocument(id="byt-1", title="BYT 1", content="Sâu răng sớm chưa có lỗ sâu.", metadata={"warehouse": "public", "source": "byt"}),
        DentalDocument(id="byt-2", title="BYT 2", content="Áp dụng véc-ni Fluor.", metadata={"warehouse": "public", "source": "byt"}),
        DentalDocument(id="byt-3", title="BYT 3", content="Không dùng khi viêm cấp.", metadata={"warehouse": "public", "source": "byt"}),
    ]
    pm_doc = DentalDocument(id="pm-1", title="PubMed", content="Fluoride varnish study.", metadata={"warehouse": "public", "source": "pubmed"})

    class RetNoPub:
        def __init__(self):
            self.pubmed_calls = 0
        def search_local(self, q, top_k=3):
            return byt_docs
        def search_pubmed(self, q, top_k=2, ranking_query=None):
            self.pubmed_calls += 1
            return [pm_doc]

    class CitedClinicalNoGapModel:
        def invoke(self, msgs):
            return SimpleNamespace(
                content="<think>Đủ [P1], [P2]</think>Điều trị khi tổn thương sớm chưa có lỗ sâu bằng véc-ni Fluor [P1, P2].",
                response_metadata={},
            )

    ret1 = RetNoPub()
    out1 = OpenSupplementAgent(ret1, CitedClinicalNoGapModel(), local_first=True, protocol="a3_thinking_v5_vi").run("Khi nào dùng Fluor?")
    assert out1["status"] == "added" and ret1.pubmed_calls == 0

    # A3: real uncited gap triggers PubMed and preserves up to 2 cited BYT chunks ([P2], [P3])!
    class PartialBytThenCombinedModel:
        def __init__(self):
            self.calls = 0
        def invoke(self, msgs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    content="<think>Dùng [P2] và [P3]</think>Áp dụng véc-ni Fluor [P2], lưu ý chống chỉ định [P3]. Tài liệu không đề cập hiệu quả dài hạn.",
                    response_metadata={},
                )
            return SimpleNamespace(
                content="<think>Ghép BYT + PubMed</think>Áp dụng véc-ni Fluor [P1], chống chỉ định [P2], nghiên cứu dài hạn [P3].",
                response_metadata={},
            )

    ret2 = RetNoPub()
    out2 = OpenSupplementAgent(ret2, PartialBytThenCombinedModel(), local_first=True, protocol="a3_thinking_v5_vi").run("Fluor")
    assert ret2.pubmed_calls == 1 and out2["status"] == "added"
    assert [d["id"] for d in out2["evidence"]] == ["byt-2", "byt-3", "pm-1"]


def test_item4_parallel_pipeline_pre_retrieves_local_before_threads():
    doc_i = DentalDocument(id="i1", title="I", content="Nội bộ.", metadata={"warehouse": "internal", "document_id": "d1"})
    doc_b = DentalDocument(id="b1", title="B", content="BYT.", metadata={"warehouse": "public", "source": "byt"})
    events = []

    class FakeIntRet:
        last_run = {}
        def retrieve(self, q, top_k=3):
            events.append("a2_ret")
            return [doc_i]

    class FakePubRet:
        def search_local(self, q, top_k=3):
            events.append("a3_pre_local")
            return [doc_b]

    class FakeSup:
        retriever = FakePubRet()
        def run(self, q, draft="", *, pre_retrieved_local=None):
            events.append(("a3_run", [d.id for d in (pre_retrieved_local or [])]))
            return {"status": "added", "role": "add_information", "can_veto_a2": False, "text": "Bổ sung [P1].", "evidence": []}

    class FakeA2LLM:
        def invoke(self, msgs):
            events.append("a2_llm")
            return SimpleNamespace(content="<think>OK</think>Trả lời [I1].", response_metadata={})

    pipe = create_internal_answer_pipeline(FakeIntRet(), FakeA2LLM(), FakeSup(), protocol="a2_thinking_v2", parallel_a3=True)
    out = pipe.invoke({"question": "Sâu răng là gì?", "retrieval_query": "Sâu răng là gì?"})
    assert out["status"] == "answered"
    assert events[:2] == ["a2_ret", "a3_pre_local"]
    assert ("a3_run", ["b1"]) in events


def test_item5_bm25_fast_reranker_pubmed_and_synonym_skip():
    # 1. BM25 with literal_query=True strips filler stopwords while keeping negation "không"
    d_yes = DentalDocument(id="yes", title="T1", content="không dùng cho bệnh nhân dị ứng", metadata={"warehouse": "internal"})
    d_fill = DentalDocument(id="fill", title="T2", content="phương án xử lý là gì của các một", metadata={"warehouse": "internal"})
    bm25 = BM25Retriever([d_yes, d_fill], literal_query=True)
    hits = bm25.retrieve("phương án xử lý nào không dùng", top_k=2)
    assert hits and hits[0].id == "yes"

    # 2. Fast tokenizer in LocalReranker runs once per batch (no extra return_length=True call)
    class FastTokenizer:
        is_fast = True
        def __init__(self):
            self.calls = 0
        def __call__(self, query, texts=None, **kwargs):
            self.calls += 1
            if texts is None:
                return {"input_ids": [1, 2]}
            assert not kwargs.get("return_length")
            return {
                "input_ids": torch.tensor([[0, 1] for _ in texts]),
                "attention_mask": torch.tensor(
                    [[1, 1] + [0] * 510 if "short" in t else [1] * 512 for t in texts]
                ),
            }

    rr = LocalReranker.__new__(LocalReranker)
    rr.tokenizer = FastTokenizer()
    rr.model = lambda input_ids, attention_mask=None: SimpleNamespace(logits=torch.tensor([[2.0], [1.0]]))
    rr.batch_size, rr.max_length, rr.device = 8, 512, "cpu"
    rr.identity = {"repo": "test", "revision": "test"}
    rr.last_run = {}
    docs = [
        DentalDocument(id="a", title="", content="short"),
        DentalDocument(id="b", title="", content="long"),
    ]
    ranked = rr.rerank("query", docs, top_k=2)
    assert len(ranked) == 2 and rr.tokenizer.calls == 2  # 1 for query length check + 1 for batch
    assert rr.last_run["truncated_pairs"] == 1

    # 3. PubMed reranking uses english_query only when available
    seen_queries = []
    class CountReranker:
        def rerank(self, query, docs, top_k=5):
            seen_queries.append(query)
            return [d.model_copy(deep=True, update={"score": 2.0}) for d in docs][:top_k]

    pm_doc = article_to_documents(PubMedArticle("123", "Caries review", "Long abstract on fluoride varnish for children.", publication_year=2025, publication_types=("Review",)))[0]
    wrapper = SimpleNamespace(retriever=SimpleNamespace(documents=[]), reranker=CountReranker())
    searcher = PubMedLiveSearcher(query_translator=lambda q: "fluoride varnish children", http_get=lambda _u, _t: b"{}")
    pub_ret = TwoSourcePublicRetriever(wrapper, searcher, pubmed_min_rerank_logit=0.4)
    pub_ret._score_pubmed_candidates("véc ni fluor trẻ em", "fluoride varnish children", [pm_doc])
    assert seen_queries == ["fluoride varnish children"]

    # 4. Synonym reranking skips candidates already scoring >= 3.0 on primary query
    d_hi = DentalDocument(id="hi", title="T", content="Viêm nha chu là bệnh quanh răng", metadata={"warehouse": "internal", "source": "internal"})
    syn_calls = []

    class SkipCheckReranker:
        def rerank(self, query, cands, top_k=5):
            syn_calls.append((query, [d.id for d in cands]))
            return [d.model_copy(deep=True, update={"score": 3.5}) for d in cands][:top_k]

    class FakeDense:
        def retrieve(self, q, top_k=30, source=None, language=None):
            return [d_hi]

    ih = InternalHybridRetriever([d_hi], FakeDense(), reranker=SkipCheckReranker(), use_synonyms=True)
    ih.retrieve("Viêm nha chu là gì?", top_k=1)
    assert len(syn_calls) == 1  # Only primary query ran; synonym rerank was skipped!



# ---------------------------------------------------------------------------
# Regression tests for the live L4 fix pass (glossary fallback, routing, A4 dedup)
# ---------------------------------------------------------------------------

def test_bilingual_queries_missing_glossary_falls_back_to_empty(monkeypatch):
    from src.rag import bilingual_queries as bq

    monkeypatch.setattr(bq.Path, "is_file", lambda self: False)
    planner = bq.BilingualQueries(object())
    assert planner.terms == []


def test_lazy_query_translator_builds_planner_once(monkeypatch):
    import src.rag.bilingual_queries as bq
    from src.rag.open_public import LazyQueryTranslator

    built = []

    class FakeTranslator:
        def __init__(self, directory):
            built.append(directory)

    class FakePlanner:
        def __init__(self, translator):
            pass

        def __call__(self, text):
            return {"queries": [{"language": "en", "text": "fluoride varnish"}]}

    monkeypatch.setattr(bq, "NllbTranslator", FakeTranslator)
    monkeypatch.setattr(bq, "BilingualQueries", FakePlanner)
    lazy = LazyQueryTranslator("dir")
    assert lazy("a") == "fluoride varnish" and lazy("b") == "fluoride varnish"
    assert built == ["dir"]


def test_c06_followup_topic_is_clean_viem_loi():
    ctx = {
        "message": "chữa thế nào",
        "history": [
            {"role": "user", "content": "Nguyên nhân gây viêm lợi và biểu hiện lâm sàng là gì?"},
            {"role": "assistant", "content": "Viêm lợi do mảng bám."},
        ],
        "attachments": [],
        "capabilities": {"A2": True, "A5": False, "lookup_clinic_service": False},
    }
    projected, _ = prepare_routing_context(ctx)
    assert projected["message"] == "Điều trị viêm lợi như thế nào?"


def test_c07_generic_aspect_is_not_parsed_as_topic_and_a1_resolution_is_used():
    from src.agents.question_context import parse_request
    from src.graph.assistant_runtime import select_retrieval_query

    q = "Triệu chứng nhận biết và chẩn đoán thế nào?"
    assert parse_request(q) == (None, None)
    history = [
        {"role": "user", "content": "Viêm quanh implant là gì?"},
        {"role": "assistant", "content": "Viêm quanh implant là tình trạng viêm mô quanh implant."},
    ]
    hint = "Triệu chứng nhận biết và chẩn đoán viêm quanh implant là gì?"
    query, strategy = select_retrieval_query(q, history, lambda t: True, routing_hint=hint, use_routing_hint=True)
    assert strategy == "a1_resolved_request" and "viêm quanh implant" in query


def test_c09_standalone_topic_and_leading_con_followup_routing():
    from src.graph.assistant_runtime import select_retrieval_query

    t1 = "Sâu răng ở trẻ em là gì?"
    t2 = "Véc-ni fluor có tác dụng gì trong phòng ngừa sâu răng ở trẻ em và nên bôi định kỳ bao lâu một lần?"
    history1 = [{"role": "user", "content": t1}, {"role": "assistant", "content": "Sâu răng ở trẻ em là ..."}]
    query, strategy = select_retrieval_query(t2, history1, lambda t: True)
    assert strategy == "explicit_current_topic" and query == t2

    t3 = "Còn dung dịch bạc diamine fluoride (SDF) thì có hiệu quả và nhược điểm gì?"
    history2 = history1 + [{"role": "user", "content": t2}, {"role": "assistant", "content": "Véc-ni fluor ..."}]
    hint = "Dung dịch bạc diamine fluoride (SDF) có hiệu quả và nhược điểm gì trong điều trị sâu răng ở trẻ em?"
    query, strategy = select_retrieval_query(t3, history2, lambda t: True, routing_hint=hint, use_routing_hint=True)
    assert strategy == "a1_resolved_request" and "\n" not in query


def test_deduplicate_adjacent_sentences_merges_duplicates_and_preserves_structure():
    from src.agents.supplement_synthesis import _deduplicate_adjacent_sentences as dedup

    text = "Răng bị mất khoáng do axit từ vi khuẩn mảng bám. Răng bị mất khoáng do axit từ vi khuẩn mảng bám [I1]."
    assert dedup(text) == "Răng bị mất khoáng do axit từ vi khuẩn mảng bám [I1]."

    text = "Fluor giúp tái khoáng men răng sớm [I1]. Fluor giúp tái khoáng men răng sớm [P1]."
    assert dedup(text) == "Fluor giúp tái khoáng men răng sớm [I1, P1]."

    text = "- Nồng độ 1.5 mg mỗi lần dùng [I1].\n- Khác biệt hoàn toàn so với câu trước [P1]."
    assert dedup(text) == text
    assert dedup("Một câu ngắn. Một câu ngắn.") == "Một câu ngắn. Một câu ngắn."


def test_pubmed_clean_terms_drop_generic_question_words():
    from src.rag.pubmed_live import clean_search_terms

    terms = clean_search_terms(
        "What are the benefits and drawbacks of silver diamine fluoride (SDF) solution in the prevention of dental caries in children?",
        max_terms=6,
    )
    lowered = {t.lower() for t in terms}
    assert {"sdf", "silver", "diamine", "fluoride", "dental", "caries"} <= lowered
    assert "benefits" not in lowered and "drawbacks" not in lowered


def test_c09_t4_long_followup_uses_a1_resolved_request():
    from src.graph.assistant_runtime import select_retrieval_query

    history = [
        {"role": "user", "content": "Còn dung dịch bạc diamine fluoride (SDF) thì có hiệu quả và nhược điểm gì?"},
        {"role": "assistant", "content": "SDF có hiệu quả ngăn sâu răng nhưng làm đen răng."},
    ]
    hint = "Cách hướng dẫn chăm sóc và phòng ngừa sâu răng cho trẻ em hiệu quả gồm những gì?"
    query, strategy = select_retrieval_query(
        "Nên hướng dẫn chăm sóc phòng ngừa cho trẻ thế nào?", history, lambda t: True,
        routing_hint=hint, use_routing_hint=True,
    )
    assert strategy == "a1_resolved_request" and "\n" not in query


def test_search_local_clears_stale_pubmed_trace():
    class Local:
        min_rerank_logit = None

        def retrieve(self, query, top_k=2):
            return []

    retriever = TwoSourcePublicRetriever(Local(), None)
    retriever.last_trace = {"source_tier": "pubmed_live"}
    retriever.search_local("q")
    assert retriever.last_trace is None


def test_c09_t4_synonym_expansion_composes_du_phong_and_sau_rang_tre_em():
    from src.rag.dental_synonyms import expand_dental_synonyms

    q = "Cách hướng dẫn chăm sóc dự phòng sâu răng cho trẻ em hiệu quả gồm những gì?"
    variants = expand_dental_synonyms(q)
    assert len(variants) == 2
    assert variants[1] == "Cách hướng dẫn chăm sóc phòng ngừa sâu răng sữa hiệu quả gồm những gì?"
    assert "sâu răng sữa em" not in variants[1]


def test_c09_t4_query_decomposition_keeps_dental_topic_not_cach_huong_dan():
    from src.rag.query_decomposition import split_broad_subqueries

    q = "Cách hướng dẫn chăm sóc dự phòng sâu răng cho trẻ em hiệu quả gồm những gì?"
    sqs = split_broad_subqueries(q)
    assert all("sâu răng cho trẻ em" in sq.lower() for sq in sqs)
    assert all("cách hướng dẫn" not in sq.lower() for sq in sqs)
