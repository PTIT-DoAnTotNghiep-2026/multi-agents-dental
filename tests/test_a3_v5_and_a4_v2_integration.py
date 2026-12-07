"""Unit tests for PubMedViTranslator, A3 v5 (100% Vietnamese), and A4 v2 (Kiểu 1) synthesis guardrails."""
from __future__ import annotations

from types import SimpleNamespace

from src.agents.contracts import evidence_bundle
from src.agents.open_supplement import OpenSupplementAgent
from src.agents.supplement_synthesis import A4_SYNTHESIS_V2_PROTOCOL, SupplementSynthesisAgent
from src.rag.base import DentalDocument
from src.rag.pubmed_translator import PubMedViTranslator, is_english_pubmed_doc
from src.training.a3_v2_protocol import A3_THINKING_V5_PROTOCOL, A3_THINKING_V5_SYSTEM_PROMPT


class FakeCoarena:
    def __init__(self, reply_text="KẾT QUẢ: Nhóm NaF cao hơn nhóm SDF ở phút 60 [ghi chú: kiểm tra lại].", fail=False):
        self.reply_text = reply_text
        self.fail = fail
        self.calls = 0

    def chat_json(self, messages, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("API offline")
        return {"vi": self.reply_text}, "gemini-3-8-flash"


def test_pubmed_translator_caches_to_disk_and_strips_editorial_notes(tmp_path):
    cache_file = tmp_path / "pubmed_cache.json"
    fake = FakeCoarena()
    doc_en = DentalDocument(
        id="pubmed-pmid-123",
        title="RCT Fluoride",
        content="RESULTS: Salivary fluoride was higher in NaF than SDF at 60 minutes.",
        metadata={"source": "pubmed", "pmid": "123", "full_abstract": "RESULTS: Salivary fluoride was higher in NaF than SDF at 60 minutes."},
    )
    doc_byt = DentalDocument(
        id="byt-1",
        title="Hướng dẫn BYT",
        content="Điều trị viêm lợi do mảng bám gồm lấy cao răng và hướng dẫn vệ sinh răng miệng.",
        metadata={"source": "byt"},
    )
    assert is_english_pubmed_doc(doc_en) is True
    assert is_english_pubmed_doc(doc_byt) is False

    tr1 = PubMedViTranslator(cache_path=cache_file, client_factory=lambda: fake)
    bodies, trace1 = tr1.translate_docs([doc_byt, doc_en])
    assert list(bodies.keys()) == ["P2"]
    assert "[ghi chú:" not in bodies["P2"]
    assert "Nhóm NaF cao hơn nhóm SDF ở phút 60" in bodies["P2"]
    assert trace1["translated"] == 1 and trace1["cache_hits"] == 0 and fake.calls == 1
    # Original document content must NEVER be mutated (preserves catalog citation_integrity_ok).
    assert "Salivary fluoride" in doc_en.content

    # New instance hits disk cache -> 0 API calls.
    fake2 = FakeCoarena()
    tr2 = PubMedViTranslator(cache_path=cache_file, client_factory=lambda: fake2)
    bodies2, trace2 = tr2.translate_docs([doc_byt, doc_en])
    assert bodies2 == bodies and trace2["cache_hits"] == 1 and fake2.calls == 0


def test_pubmed_translator_graceful_fallback_on_api_failure(tmp_path):
    fake = FakeCoarena(fail=True)
    doc_en = DentalDocument(
        id="pubmed-pmid-456",
        title="RCT",
        content="RESULTS: Significant difference (p = 0.02).",
        metadata={"source": "pubmed", "pmid": "456", "full_abstract": "RESULTS: Significant difference (p = 0.02)."},
    )
    tr = PubMedViTranslator(cache_path=tmp_path / "cache.json", client_factory=lambda: fake)
    bodies, trace = tr.translate_docs([doc_en])
    assert bodies == {} and trace["translated"] == 0 and len(trace["errors"]) == 1


def test_a3_v5_uses_translated_pubmed_in_prompt_while_preserving_original_evidence(tmp_path):
    fake_api = FakeCoarena("KẾT QUẢ: Nồng độ fluor nhóm NaF cao hơn nhóm SDF tại 60 phút.")
    translator = PubMedViTranslator(cache_path=tmp_path / "c.json", client_factory=lambda: fake_api)

    captured = {}

    class FakeA3Model:
        def invoke(self, messages):
            captured["system"] = messages[0].content
            captured["user"] = messages[1].content
            return SimpleNamespace(
                content="<think>\n1. Đối chiếu [P1] (BYT) và [P2] (nghiên cứu đã dịch).\n</think>\n\nTheo nghiên cứu, nồng độ fluor nhóm NaF cao hơn nhóm SDF tại 60 phút [P2].",
                response_metadata={},
            )

    class FakeRetriever:
        def search_local(self, *a, **kw):
            return [DentalDocument(id="byt-1", title="BYT", content="Không đề cập fluor nước bọt.", metadata={"source": "byt"})]

        def search_pubmed(self, *a, **kw):
            return [
                DentalDocument(
                    id="pubmed-pmid-777",
                    title="Fluoride RCT",
                    content="RESULTS: NaF higher than SDF at 60 min.",
                    metadata={"source": "pubmed", "pmid": "777", "full_abstract": "RESULTS: NaF higher than SDF at 60 min."},
                )
            ]

    agent = OpenSupplementAgent(
        FakeRetriever(),
        FakeA3Model(),
        local_first=False,
        protocol=A3_THINKING_V5_PROTOCOL,
        pubmed_translator=translator,
    )
    out = agent.run("So sánh fluor nước bọt giữa NaF và SDF?")
    assert out["status"] == "added"
    assert captured["system"] == A3_THINKING_V5_SYSTEM_PROMPT
    assert "Nồng độ fluor nhóm NaF cao hơn nhóm SDF tại 60 phút." in captured["user"]
    # Evidence kept untouched as English original for catalog verification!
    assert out["evidence"][1]["content"] == "RESULTS: NaF higher than SDF at 60 min."
    assert out["trace"]["pubmed_translation"]["translated"] == 1


def _sample_knowledge(
    a2_text: str,
    a3_text: str,
    a2_status="partial",
    a3_status="added",
    i1_content: str = "Dự phòng gồm làm sạch mảng bám định kỳ mỗi 6 tháng.",
    p1_content: str = "Khám định kỳ mỗi 12 tháng, lấy cao răng, dùng chỉ tơ nha khoa và chải răng 2 lần mỗi ngày.",
):
    e_i1 = evidence_bundle(
        [DentalDocument(id="int-1", title="Giáo trình Nha chu", content=i1_content, metadata={"warehouse": "internal", "document_id": "doc-i1"})],
        "I",
        "internal",
    )[0]
    return dict(
        question="Điều trị và phòng viêm lợi do mảng bám ra sao?",
        a2_answer={"status": a2_status, "text": a2_text},
        internal_evidence=[e_i1.model_dump()],
        review={"citation_integrity_ok": True},
        supplementation={
            "status": a3_status,
            "citation_integrity_ok": True,
            "text": a3_text,
            "evidence": [
                {
                    "context_id": "P1",
                    "id": "pub-1",
                    "title": "Hướng dẫn Bộ Y tế",
                    "content": p1_content,
                    "metadata": {"document_id": "doc-p1", "source_url": "https://kcb.vn/doc"},
                }
            ],
        },
    )


def test_a4_v2_fluent_merge_and_conflict_disclosure_pass_guardrails():
    knowledge = _sample_knowledge(
        "Dự phòng gồm làm sạch mảng bám định kỳ mỗi 6 tháng [I1].",
        "Khám định kỳ mỗi 12 tháng và kết hợp lấy cao răng, dùng chỉ tơ nha khoa [P1].",
    )

    class GoodA4Model:
        identity = {"type": "test-qwen3-4b", "protocol": A4_SYNTHESIS_V2_PROTOCOL}

        def invoke(self, messages):
            assert "[I1]" in messages[1].content and "[P1]" in messages[1].content
            reply = (
                "<think>\n"
                "1. A2 [I1]: làm sạch mảng bám định kỳ mỗi 6 tháng.\n"
                "2. A3 [P1]: lấy cao răng, chỉ tơ nha khoa (bổ sung mới); khám định kỳ 12 tháng (xung đột với mốc 6 tháng của A2).\n"
                "</think>\n\n"
                "**Biện pháp dự phòng và kiểm soát mảng bám**\n\n"
                "- Cần làm sạch mảng bám định kỳ [I1], kết hợp lấy cao răng và dùng chỉ tơ nha khoa [P1].\n\n"
                "**Lưu ý xung đột giữa các nguồn:**\n\n"
                "- Nguồn nội bộ khuyến nghị chu kỳ kiểm soát định kỳ mỗi 6 tháng [I1], trong khi nguồn công khai nêu mốc khám định kỳ mỗi 12 tháng [P1]."
            )
            return SimpleNamespace(content=reply, response_metadata={})

    out = SupplementSynthesisAgent(GoodA4Model(), protocol=A4_SYNTHESIS_V2_PROTOCOL).run(knowledge)
    assert out["model_used"] is True
    assert out["rewrite_error"] is None
    assert out["conflict_reported"] is True
    assert out["status"] == "answered"
    assert "Nguồn tài liệu:" in out["message"]
    assert "[I1] Giáo trình Nha chu" in out["message"]
    assert "[P1] Hướng dẫn Bộ Y tế" in out["message"]
    # Inline citations preserved (not stripped and pushed to end of block).
    assert "định kỳ [I1], kết hợp lấy cao răng" in out["message"]


def test_a4_v2_blocks_invented_number_and_bad_citation_safely():
    knowledge = _sample_knowledge(
        "Khám định kỳ mỗi 6 tháng [I1].",
        "Chải răng sau khi ăn bằng bàn chải mềm [P1].",
    )

    class HallucinatingNumberModel:
        identity = {"type": "test-qwen3-4b"}

        def invoke(self, messages):
            return SimpleNamespace(
                content="<think>So khớp.</think>\n\nKhám định kỳ mỗi 6 tháng [I1] và dùng chlorhexidine 0,12% trong 14 ngày [P1].",
                response_metadata={},
            )

    out_num = SupplementSynthesisAgent(HallucinatingNumberModel(), protocol=A4_SYNTHESIS_V2_PROTOCOL).run(knowledge)
    assert out_num["model_used"] is False
    assert "thêm số liệu" in out_num["rewrite_error"]
    assert "chlorhexidine" not in out_num["message"]

    class BadCiteModel:
        identity = {"type": "test-qwen3-4b"}

        def invoke(self, messages):
            return SimpleNamespace(
                content="<think>So khớp.</think>\n\nKhám định kỳ mỗi 6 tháng [I1] và chải răng sau ăn [P9].",
                response_metadata={},
            )

    out_cite = SupplementSynthesisAgent(BadCiteModel(), protocol=A4_SYNTHESIS_V2_PROTOCOL).run(knowledge)
    assert out_cite["model_used"] is False
    assert "ngoài ngữ cảnh" in out_cite["rewrite_error"]


def test_a4_v2_blocks_inherited_hallucinated_number_and_unit_swap_vs_source_catalog():
    # A2 draft invents "T4 > 5 cm" even though [I1] only mentions "6 tháng"; unit swap "6 tuần" also blocked.
    knowledge_fake_num = _sample_knowledge(
        "Khám định kỳ mỗi 6 tháng và lưu ý giai đoạn T4 > 5 cm [I1].",
        "Chải răng sau ăn bằng bàn chải mềm [P1].",
    )

    class InheritNumModel:
        identity = {"type": "test-qwen3-4b"}

        def invoke(self, messages):
            return SimpleNamespace(
                content="<think>So khớp.</think>\n\nKhám mỗi 6 tháng, tránh giai đoạn T4 > 5 cm [I1] và chải răng sau ăn [P1].",
                response_metadata={},
            )

    out_fake = SupplementSynthesisAgent(InheritNumModel(), protocol=A4_SYNTHESIS_V2_PROTOCOL).run(knowledge_fake_num)
    assert out_fake["model_used"] is False
    assert "đoạn nguồn gốc" in out_fake["rewrite_error"]

    knowledge_unit = _sample_knowledge(
        "Khám định kỳ mỗi 6 tháng [I1].",
        "Chải răng 2 lần mỗi ngày [P1].",
    )

    class UnitSwapModel:
        identity = {"type": "test-qwen3-4b"}

        def invoke(self, messages):
            return SimpleNamespace(
                content="<think>So khớp.</think>\n\nKhám định kỳ mỗi 6 tuần [I1] và chải răng 2 lần mỗi ngày [P1].",
                response_metadata={},
            )

    out_swap = SupplementSynthesisAgent(UnitSwapModel(), protocol=A4_SYNTHESIS_V2_PROTOCOL).run(knowledge_unit)
    assert out_swap["model_used"] is False
    assert "số-đơn vị" in out_swap["rewrite_error"]

    knowledge_dec = _sample_knowledge(
        "Dung dịch chlorhexidine 0.12% dùng trong 14 ngày [I1].",
        "Súc miệng sau ăn [P1].",
        i1_content="Dùng dung dịch súc miệng chlorhexidine 0.12% tối đa 14 ngày.",
        p1_content="Súc miệng sạch sau khi ăn.",
    )

    class DecimalVariantModel:
        identity = {"type": "test-qwen3-4b"}

        def invoke(self, messages):
            return SimpleNamespace(
                content="<think>So khớp.</think>\n\nDùng chlorhexidine 0,12% trong 14 ngày [I1] và súc miệng sau ăn [P1].",
                response_metadata={},
            )

    out_dec = SupplementSynthesisAgent(DecimalVariantModel(), protocol=A4_SYNTHESIS_V2_PROTOCOL).run(knowledge_dec)
    assert out_dec["model_used"] is True
    assert out_dec["rewrite_error"] is None


def test_dental_synonyms_and_title_dedup_helpers():
    from src.rag.dental_synonyms import dedup_repeated_title, expand_dental_synonyms

    v1 = expand_dental_synonyms("Viêm nha chu là gì và điều trị ra sao?")
    assert len(v1) == 2 and "viêm quanh răng" in v1[1].lower()
    v2 = expand_dental_synonyms("Sâu răng ở trẻ em phòng ngừa thế nào?")
    assert len(v2) == 2 and "sâu răng sữa" in v2[1].lower()
    v3 = expand_dental_synonyms("Cách vệ sinh bàn chải đúng cách?")
    assert v3 == ["Cách vệ sinh bàn chải đúng cách?"]

    raw = "Điều trị viêm tủy răng\nĐiều trị viêm tủy răng Điều trị viêm tủy răng > Nguyên nhân chính"
    deduped = dedup_repeated_title("Điều trị viêm tủy răng", raw)
    assert deduped.lower().count("điều trị viêm tủy răng") == 1
    assert "Nguyên nhân chính" in deduped


def test_internal_hybrid_web_cap_and_shared_reranker():
    from src.rag.base import DentalDocument
    from src.rag.internal_hybrid import InternalHybridRetriever

    docs = [
        DentalDocument(id="w1", title="Blog 1", content="Viêm tủy răng đau nhiều", metadata={"warehouse": "internal", "source": "bvrhm"}),
        DentalDocument(id="w2", title="Blog 2", content="Viêm tủy răng cần chữa", metadata={"warehouse": "internal", "source": "bvrhm"}),
        DentalDocument(id="t1", title="Giáo trình Nội nha", content="Viêm tủy răng và phân loại điều trị nội nha", metadata={"warehouse": "internal", "source": "internal"}),
        DentalDocument(id="t2", title="Giáo trình RHM", content="Triệu chứng viêm tủy răng cấp và mạn", metadata={"warehouse": "internal", "source": "rhm1"}),
    ]

    class FakeDense:
        def retrieve(self, query, top_k=30, source=None, language=None):
            return docs[:top_k]

    class FakeReranker:
        def rerank(self, query, cands, top_k=5):
            # Intentionally score w1, w2 slightly higher than t1, t2 to test max_web_articles=1 cap
            order = {"w1": 3.0, "w2": 2.9, "t1": 2.8, "t2": 2.5}
            ranked = sorted(cands, key=lambda d: -order[d.id])[:top_k]
            return [d.model_copy(deep=True, update={"score": order[d.id]}) for d in ranked]

    ret = InternalHybridRetriever(docs, FakeDense(), reranker=FakeReranker(), max_web_articles=1, use_synonyms=True)
    hits = ret.retrieve("Chữa tủy răng thế nào?", top_k=3)
    assert [h.id for h in hits] == ["w1", "t1", "t2"]
    assert ret.last_run["reranker"] is True
    assert ret.last_run["max_web_articles"] == 1


def test_reranked_retriever_dental_synonyms_max_logit():
    from src.rag.base import DentalDocument
    from src.rag.reranked_retriever import RerankedRetriever

    doc_byt = DentalDocument(
        id="byt_1", title="BYT", content="Viêm quanh răng: chẩn đoán và điều trị",
        metadata={"warehouse": "public", "source": "byt"},
    )

    class FakeHybrid:
        documents = [doc_byt]

        def retrieve(self, query, top_k=16, source=None, language=None):
            return [doc_byt] if "quanh răng" in query.lower() else []

    class FakeReranker:
        def rerank(self, query, cands, top_k=5):
            sc = 2.5 if "quanh răng" in query.lower() else -0.6
            out = []
            for d in cands:
                copy = d.model_copy(deep=True, update={"score": sc})
                copy.metadata["retrieval"] = {"rerank_logit": sc}
                out.append(copy)
            return out[:top_k]

    rr = RerankedRetriever(FakeHybrid(), FakeReranker(), candidate_k=16, use_synonyms=True)
    rr.min_rerank_logit = 0.4
    hits = rr.retrieve("Viêm nha chu là gì?", top_k=3)
    assert len(hits) == 1 and hits[0].id == "byt_1" and hits[0].score == 2.5


def test_split_broad_subqueries_multi_aspect_and_comparison():
    from src.rag.query_decomposition import split_broad_subqueries

    # Multi-aspect (topic first)
    sq1 = split_broad_subqueries("Viêm nha chu là gì, dấu hiệu nhận biết và hướng điều trị?")
    assert len(sq1) == 3
    assert "Viêm nha chu" in sq1[0] and "là gì" in sq1[0]
    assert "Triệu chứng" in sq1[1] and "Viêm nha chu" in sq1[1]
    assert "Điều trị" in sq1[2] and "Viêm nha chu" in sq1[2]

    # Multi-aspect with "nguyên nhân là gì" (must NOT falsely add definition!)
    sq2 = split_broad_subqueries("Sâu răng ở trẻ em nguyên nhân là gì và cách phòng ngừa, điều trị?")
    assert len(sq2) == 3
    assert any("Nguyên nhân" in s and "Sâu răng ở trẻ em" in s for s in sq2)
    assert any("Phòng ngừa" in s for s in sq2)
    assert any("Điều trị" in s for s in sq2)

    # Multi-aspect (aspects first, topic last)
    sq3 = split_broad_subqueries("Trình bày nguyên nhân, chẩn đoán và phác đồ điều trị viêm quanh chóp răng?")
    assert len(sq3) == 3
    assert all("viêm quanh chóp răng" in s.lower() for s in sq3)

    # Procedure + complication + post-op care
    sq4 = split_broad_subqueries("Nhổ răng khôn hàm dưới mọc lệch có những biến chứng gì và chăm sóc sau nhổ ra sao?")
    assert len(sq4) == 2
    assert "Biến chứng" in sq4[0] and "Chăm sóc sau" in sq4[1]

    # 4+ aspects capped cleanly at 3
    sq5 = split_broad_subqueries("Sâu răng là gì, nguyên nhân, triệu chứng, điều trị và phòng ngừa?")
    assert len(sq5) == 3

    # Comparative / differential queries
    sq6 = split_broad_subqueries("So sánh sâu răng, viêm tủy răng và viêm quanh cuống răng?")
    assert sq6 == ["sâu răng", "viêm tủy răng", "viêm quanh cuống răng"]

    sq7 = split_broad_subqueries("Phân biệt viêm lợi và viêm nha chu như thế nào?")
    assert sq7 == ["viêm lợi", "viêm nha chu"]

    # Narrow / single-aspect / multi-line queries MUST stay untouched (zero overhead / no over-splitting)
    for narrow in [
        "Chỉ định và chống chỉ định nhổ răng khôn hàm dưới?",
        "Nguyên nhân gây sâu răng ở trẻ em là gì?",
        "Triệu chứng lâm sàng và cận lâm sàng của viêm quanh chóp cấp?",
        "Chữa thế nào?\nSâu răng là gì?",
        "Phân biệt chỉ định và chống chỉ định",
    ]:
        assert split_broad_subqueries(narrow) == [narrow]


def test_internal_and_public_multi_aspect_round_robin_diversity():
    from src.rag.base import DentalDocument
    from src.rag.internal_hybrid import InternalHybridRetriever
    from src.rag.reranked_retriever import RerankedRetriever

    # Public BYT multi-aspect: without splitting, 2 diagnosis chunks would dominate top-3;
    # with multi_aspect=True, top-3 picks 1 definition, 1 symptoms, 1 treatment!
    byt_def = DentalDocument(id="byt_def", title="BYT", content="Định nghĩa viêm quanh răng", metadata={"warehouse": "public", "source": "byt"})
    byt_sym1 = DentalDocument(id="byt_sym1", title="BYT", content="Triệu chứng viêm quanh răng 1", metadata={"warehouse": "public", "source": "byt"})
    byt_sym2 = DentalDocument(id="byt_sym2", title="BYT", content="Triệu chứng viêm quanh răng 2", metadata={"warehouse": "public", "source": "byt"})
    byt_trt = DentalDocument(id="byt_trt", title="BYT", content="IV. Điều trị viêm quanh răng", metadata={"warehouse": "public", "source": "byt"})

    class FakePubHybrid:
        documents = [byt_def, byt_sym1, byt_sym2, byt_trt]

        def retrieve(self, query, top_k=16, source=None, language=None):
            return list(self.documents)

    class FakePubReranker:
        def rerank(self, query, cands, top_k=5):
            ql = query.lower()
            scored = []
            for d in cands:
                if "điều trị" in ql and d.id == "byt_trt":
                    sc = 2.6
                elif "triệu chứng" in ql and d.id.startswith("byt_sym"):
                    sc = 2.8 if d.id == "byt_sym1" else 2.7
                elif "định nghĩa" in ql and d.id == "byt_def":
                    sc = 2.5
                else:
                    sc = 0.2  # below 0.4 min_rerank_logit
                copy = d.model_copy(deep=True, update={"score": sc})
                copy.metadata["retrieval"] = {"rerank_logit": sc}
                scored.append(copy)
            scored.sort(key=lambda x: (-x.score, x.id))
            return scored[:top_k]

    pub_rr = RerankedRetriever(FakePubHybrid(), FakePubReranker(), candidate_k=16, use_synonyms=True, multi_aspect=True)
    pub_rr.min_rerank_logit = 0.4
    pub_hits = pub_rr.retrieve("Viêm nha chu là gì, dấu hiệu nhận biết và hướng điều trị?", top_k=3)
    assert [d.id for d in pub_hits] == ["byt_def", "byt_sym1", "byt_trt"]
    assert pub_rr.last_run["strategy"] == "multi_aspect_rerank_v1"

    # Internal multi-aspect also enforces max_web_articles=1 while diversifying aspects
    int_comp_web = DentalDocument(id="web_c", title="Web", content="Biến chứng nhổ răng khôn web", metadata={"warehouse": "internal", "source": "bvrhm"})
    int_comp_tb = DentalDocument(id="tb_c", title="TB", content="Biến chứng nhổ răng khôn giáo trình", metadata={"warehouse": "internal", "source": "internal"})
    int_care_web = DentalDocument(id="web_care", title="Web", content="Chăm sóc sau nhổ răng khôn web", metadata={"warehouse": "internal", "source": "bvrhm"})
    int_care_tb = DentalDocument(id="tb_care", title="TB", content="Chăm sóc sau nhổ răng khôn giáo trình", metadata={"warehouse": "internal", "source": "internal"})

    class FakeDense:
        def retrieve(self, query, top_k=30, source=None, language=None):
            return [int_comp_web, int_comp_tb, int_care_web, int_care_tb]

    class FakeIntReranker:
        def rerank(self, query, cands, top_k=10):
            ql = query.lower()
            out = []
            for d in cands:
                if "biến chứng" in ql:
                    sc = 3.0 if d.id == "web_c" else (2.5 if d.id == "tb_c" else 0.1)
                else:
                    sc = 2.9 if d.id == "web_care" else (2.4 if d.id == "tb_care" else 0.1)
                out.append(d.model_copy(deep=True, update={"score": sc}))
            out.sort(key=lambda x: (-x.score, x.id))
            return out[:top_k]

    int_r = InternalHybridRetriever(
        [int_comp_web, int_comp_tb, int_care_web, int_care_tb],
        FakeDense(),
        reranker=FakeIntReranker(),
        rerank_candidates=8,
        max_web_articles=1,
        use_synonyms=True,
        multi_aspect=True,
    )
    int_hits = int_r.retrieve("Nhổ răng khôn hàm dưới mọc lệch có những biến chứng gì và chăm sóc sau nhổ ra sao?", top_k=3)
    assert len(int_hits) == 3
    assert sum(1 for d in int_hits if d.metadata.get("source") == "bvrhm") == 1
    assert "tb_care" in [d.id for d in int_hits]
    assert int_r.last_run["strategy"] == "internal_multi_aspect_rerank_v1"


def test_heading_alignment_bonus_disambiguates_byt_homonyms():
    from src.rag.base import DentalDocument
    from src.rag.query_decomposition import heading_alignment_bonus

    doc_perio = DentalDocument(
        id="d1", title="BYT",
        content="Hướng dẫn RHM 7. VIÊM QUANH RĂNG TIẾN TRIỂN CHẬM > IV. ĐIỀU TRỊ ...",
        metadata={"warehouse": "public", "source": "byt"},
    )
    doc_apical = DentalDocument(
        id="d2", title="BYT",
        content="Hướng dẫn RHM 12. VIÊM QUANH CUỐNG RĂNG > IV. ĐIỀU TRỊ ...",
        metadata={"warehouse": "public", "source": "byt"},
    )
    doc_pulp_adult = DentalDocument(
        id="d3", title="BYT",
        content="Hướng dẫn RHM 11. VIÊM TỦY RĂNG > I. ĐỊNH NGHĨA ...",
        metadata={"warehouse": "public", "source": "byt"},
    )
    doc_pulp_baby = DentalDocument(
        id="d4", title="BYT",
        content="Hướng dẫn RHM 5. VIÊM TỦY RĂNG SỮA > I. ĐỊNH NGHĨA ...",
        metadata={"warehouse": "public", "source": "byt"},
    )

    assert heading_alignment_bonus(doc_perio, ["Viêm nha chu", "viêm quanh răng"]) > heading_alignment_bonus(doc_apical, ["Viêm nha chu", "viêm quanh răng"])
    assert heading_alignment_bonus(doc_pulp_adult, ["viêm tủy răng"]) > heading_alignment_bonus(doc_pulp_baby, ["viêm tủy răng"])


def test_multiturn_9_aspects_and_conversational_topic_extraction():
    from src.agents.question_context import prepare_routing_context

    # Conversational turn 1 (not in rigid "X là gì?" format) + new aspect ("biến chứng là gì")
    ctx = {
        "message": "biến chứng là gì?",
        "history": [
            {"role": "user", "content": "Bố mình mới đi nhổ răng khôn hàm dưới mọc lệch hôm qua."},
            {"role": "assistant", "content": "Bạn đang quan tâm đến vấn đề sau nhổ răng khôn hàm dưới."},
        ],
        "attachments": [],
        "capabilities": {"A2": True, "A5": False, "lookup_clinic_service": False},
    }
    proj, detail = prepare_routing_context(ctx)
    assert detail["strategy"] == "previous_user_topic"
    assert "nhổ răng khôn hàm dưới mọc lệch" in proj["message"].lower()
    assert "biến chứng" in proj["message"].lower()

    # Contraindication aspect
    ctx2 = {**ctx, "message": "chống chỉ định là gì?"}
    proj2, _ = prepare_routing_context(ctx2)
    assert "chống chỉ định" in proj2["message"].lower()


def test_resolve_followup_query_and_select_retrieval_guardrails():
    from src.agents.question_context import resolve_followup_query
    from src.graph.assistant_runtime import select_retrieval_query

    hist = [
        {"role": "user", "content": "Máng nhai thư giãn là gì?"},
        {"role": "assistant", "content": "Máng nhai gồm 2 loại chính: máng cứng và máng mềm."},
    ]
    # 1. Clean A1 resolved_request promoted for assistant-referenced follow-up (stripping bureaucratic lead-in)
    q, strat = select_retrieval_query(
        "Loại thứ hai bạn vừa nêu có nhược điểm gì?",
        hist,
        lambda s: len(s) < 200,
        routing_hint="Tìm thông tin về nhược điểm của máng nhai mềm.",
        use_routing_hint=True,
    )
    assert strat == "a1_resolved_request"
    assert q == "nhược điểm của máng nhai mềm."

    # 2. Corrupted/hallucinated hint unrelated to conversation is REJECTED by guardrail!
    bad = resolve_followup_query("Nó có nguy hiểm không?", "Gợi ý sai hoàn toàn không liên quan", hist)
    assert bad is None

    # 3. Standalone new topic without anaphora is NOT overwritten by routing_hint!
    q_new, strat_new = select_retrieval_query(
        "Viêm tủy răng là gì?",
        hist,
        lambda s: len(s) < 200,
        routing_hint="Viêm tủy răng và máng nhai",
        use_routing_hint=True,
    )
    assert strat_new == "explicit_current_topic" and q_new == "Viêm tủy răng là gì?"

    # 4. Hint that drops an explicit dental topic in raw_question is rejected!
    dropped = resolve_followup_query("So với bệnh trên thì viêm quanh cuống khác gì?", "So sánh máng nhai và sâu răng", hist)
    assert dropped is None


def test_compact_history_strips_nguon_tai_lieu_and_ix_px():
    from src.agents.question_context import compact_history

    hist = [
        {"role": "user", "content": "sâu răng là gì"},
        {
            "role": "assistant",
            "content": (
                "Sâu răng là bệnh ở tổ chức cứng của răng [I1], [P1].\n\n"
                "Nguồn tài liệu:\n"
                "[I1] Giáo trình RHM (trang PDF 17)\n"
                "[P1] Hướng dẫn Bộ Y tế — https://kcb.vn/example"
            ),
        },
    ]
    compacted = compact_history(hist)
    assert "Nguồn tài liệu:" not in compacted[1]["content"]
    assert "[I1]" not in compacted[1]["content"] and "[P1]" not in compacted[1]["content"]
    assert "https://kcb.vn" not in compacted[1]["content"]
    assert "Sâu răng là bệnh ở tổ chức cứng của răng." in compacted[1]["content"]


def test_open_supplement_preserves_byt_when_second_pass_fails():
    from src.agents.open_supplement import OpenSupplementAgent
    from src.rag.base import DentalDocument

    byt_doc = DentalDocument(
        id="byt_1", title="BYT Sâu răng", content="Điều trị tổn thương sâu sớm bằng tái khoáng hóa fluor.",
        metadata={"warehouse": "public", "source": "byt"},
    )
    pm_doc = DentalDocument(
        id="pm_1", title="PubMed", content="Caries management review.",
        metadata={"warehouse": "public", "source": "pubmed"},
    )

    class FakeRet:
        last_trace = {"ok": True}
        def search_local(self, q, top_k=3):
            return [byt_doc]
        def search_pubmed(self, q, top_k=2, ranking_query=None):
            return [pm_doc]

    class FakeLLM:
        def __init__(self):
            self.calls = 0
        def invoke(self, msgs):
            self.calls += 1
            if self.calls == 1:
                class R:
                    content = "<think>Phân tích [P1]</think>Điều trị sâu răng sớm bằng tái khoáng hóa fluor [P1]. Tài liệu không đề cập chi phí."
                    response_metadata = {}
                return R()
            raise RuntimeError("Worker timeout on 2nd pass")

    agent = OpenSupplementAgent(FakeRet(), FakeLLM(), local_first=True, protocol="a3_thinking_v5_vi")
    res = agent.run("Các phương pháp điều trị sâu răng?")
    assert res["status"] == "added"
    assert "[P1]" in res["text"]
    assert res["trace"].get("pubmed_fallback_to_byt") is True
    assert len(res["evidence"]) == 1 and res["evidence"][0]["id"] == "byt_1"


def test_internal_chunk_quality_adjustment_penalizes_syllabus_and_stubs():
    from src.rag.base import DentalDocument
    from src.rag.internal_hybrid import _chunk_quality_adjustment

    stub = DentalDocument(id="s1", title="T", content="Điều trị sâu răng: gồm trám răng, lấy tủy.", metadata={"warehouse": "internal"})
    syllabus = DentalDocument(
        id="s2", title="Bài 7",
        content="Bài 7 PHƯƠNG PHÁP TRÁM PHỤC HỒI THÂN RĂNG\nMỤC TIÊU\n1. Trình bày chỉ định trám răng.\n2. Trình bày kỹ thuật trám GIC." + " nội dung" * 40,
        metadata={"warehouse": "internal"},
    )
    full = DentalDocument(
        id="s3", title="Điều trị sâu răng",
        content="Điều trị sâu răng sớm bằng tái khoáng hóa fluor và kiểm soát mảng bám, kết hợp hàn phục hồi với GIC hoặc composite khi đã có lỗ sâu." * 4,
        metadata={"warehouse": "internal"},
    )
    assert _chunk_quality_adjustment(full) == 0.0
    assert _chunk_quality_adjustment(stub) < 0.0
    assert _chunk_quality_adjustment(syllabus) < _chunk_quality_adjustment(stub)


def test_internal_answer_pipeline_parallel_a2_a3():
    import time
    from src.graph.internal_answer_pipeline import create_internal_answer_pipeline
    from src.rag.base import DentalDocument

    doc = DentalDocument(
        id="d1", title="Sâu răng", content="Sâu răng là bệnh ở tổ chức cứng của răng.",
        metadata={"warehouse": "internal", "source": "internal", "document_id": "doc_1"},
    )

    class FakeRet:
        last_run = {"strategy": "test"}
        def retrieve(self, q, top_k=3):
            return [doc]

    class SlowA2LLM:
        def invoke(self, msgs):
            time.sleep(0.18)
            class R:
                content = "<think>Chọn [I1]</think>Sâu răng là bệnh ở tổ chức cứng của răng [I1]."
                response_metadata = {}
            return R()

    class SlowA3:
        def run(self, q, draft=""):
            time.sleep(0.18)
            return {"status": "added", "role": "add_information", "can_veto_a2": False,
                    "text": "Bổ sung Bộ Y tế [P1].", "evidence": [], "citation_integrity_ok": True}

    graph = create_internal_answer_pipeline(FakeRet(), SlowA2LLM(), SlowA3(), protocol="a2_thinking_v2", parallel_a3=True)
    t0 = time.perf_counter()
    out = graph.invoke({"question": "Sâu răng là gì?", "retrieval_query": "Sâu răng là gì?"})
    elapsed = time.perf_counter() - t0
    assert out["status"] == "answered"
    assert out["supplementation"]["status"] == "added"
    assert elapsed < 0.32, f"Expected parallel execution (<0.32s), got {elapsed:.3f}s"
    steps = [t["step"] for t in out["trace"]]
    assert steps == ["a2_retrieve", "a2_answer", "a3_supplement"]
