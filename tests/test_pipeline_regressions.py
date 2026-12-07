"""Regression tests for routing, retrieval, synthesis, vision, and web session handling."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from src.agents.contracts import Evidence
from src.agents.local_vision import analyze_image
from src.agents.open_supplement import OpenSupplementAgent
from src.agents.supplement_synthesis import A4_SYNTHESIS_V2_PROTOCOL, SupplementSynthesisAgent
from src.core.shared_qwen import SharedQwenClient
from src.graph.assistant_pipeline import create_assistant_pipeline
from src.rag.base import DentalDocument
from src.rag.internal_hybrid import InternalHybridRetriever
from src.rag.pubmed_live import PubMedArticle, PubMedLiveSearcher, _split_abstract_pieces
from src.rag.pubmed_translator import PubMedViTranslator


def test_local_vision_keeps_clinical_findings_without_text():
    findings_json = json.dumps({
        "image_type": "panoramic_xray",
        "anatomical_regions": ["hàm dưới phải"],
        "teeth_involved": ["R48"],
        "detected_pathologies": [{
            "name": "Răng khôn mọc lệch",
            "location": "R48",
            "severity": "moderate",
            "visual_evidence": "Thân răng nghiêng gần chạm chân R47",
        }],
        "preliminary_impression": "Hình ảnh gợi ý răng khôn hàm dưới phải mọc lệch gần.",
        "clinical_urgency": "medium",
        "extracted_text": "",
    }, ensure_ascii=False)

    calls = []

    class FakeClient:
        def generate(self, role, **kw):
            calls.append((role, kw.get("variant")))
            return {"raw_output": findings_json, "limit_reached": False}

    out = analyze_image(FakeClient(), "xray.png", "Mô tả hình ảnh X-quang này.")
    assert len(calls) == 1
    assert out["verification_status"] == "image_observations_only"
    assert "răng khôn hàm dưới phải mọc lệch gần" in out["message"]
    assert "R48" in out["message"]


def test_local_vision_null_extracted_text_does_not_become_string_none():
    class FakeClient:
        def generate(self, role, **kw):
            if kw.get("variant") == "base":
                return {"raw_output": '{"extracted_text": null, "limitations": null}', "limit_reached": False}
            return {"raw_output": "not json", "limit_reached": False}

    with pytest.raises(ValueError, match="Không đọc được chữ trong ảnh"):
        analyze_image(FakeClient(), "doc.png", "Đọc chữ trong phiếu này")


def test_shared_qwen_closes_worker_on_ipc_runtime_error():
    client = SharedQwenClient.__new__(SharedQwenClient)
    client.lock = threading.RLock()
    client.sequence = 0
    client.identity = {"agents": {"A1": {"variant": "finetuned", "sha256": "abc"}}}
    client.process = SimpleNamespace(
        stdin=MagicMock(),
        stdout=None,
        poll=lambda: None,
    )
    client.ensure_started = lambda: client.identity
    client._read = lambda: {"id": 999, "role": "A1", "identity": {"variant": "finetuned", "sha256": "abc"}}
    closed = []
    client.close = lambda: closed.append(True)

    with pytest.raises(RuntimeError, match="khác yêu cầu"):
        client.generate("A1", [{"role": "user", "content": "hi"}])
    assert closed == [True]


def test_pubmed_translator_get_client_thread_safe_and_cache_versioned(tmp_path):
    created = 0
    create_lock = threading.Lock()

    class SlowFakeClient:
        def chat_json(self, messages, **kw):
            return {"vi": "Bản dịch tiếng Việt đầy đủ."}, kw.get("model", "m1")

    def factory():
        nonlocal created
        time.sleep(0.05)
        with create_lock:
            created += 1
        return SlowFakeClient()

    cache_p = tmp_path / "cache.json"
    tr = PubMedViTranslator(cache_path=cache_p, model="m1", fallback_model="m1", client_factory=factory)
    docs = [
        DentalDocument(id="pm1", title="T1", content="Abstract one EN.", metadata={"source": "pubmed", "language": "en", "pmid": "1"}),
        DentalDocument(id="pm2", title="T2", content="Abstract two EN.", metadata={"source": "pubmed", "language": "en", "pmid": "2"}),
    ]
    out, trace = tr.translate_docs(docs)
    assert created == 1
    assert set(out.keys()) == {"P1", "P2"}
    assert trace["translated"] == 2

    # Different model name should not blindly reuse a different model's cache entry.
    tr_other = PubMedViTranslator(cache_path=cache_p, model="m2", fallback_model="m2", client_factory=lambda: SlowFakeClient())
    _, meta = tr_other.translate_text("Abstract one EN.", pmid="1")
    assert meta["cached"] is False


def test_supplement_synthesis_strips_dangling_citations_on_bypass():
    ev = Evidence(
        evidence_id="I1",
        warehouse="internal",
        chunk_id="c1",
        source_id="doc1",
        title="Giáo trình RHM",
        content="Sâu răng do vi khuẩn.",
        metadata={},
    )
    knowledge = {
        "question": "Sâu răng do đâu?",
        "internal_evidence": [ev.model_dump()],
        "review": {"citation_integrity_ok": True},
        "a2_answer": {"status": "answered", "text": "Sâu răng do vi khuẩn [I1, I9]."},
        "supplementation": {"status": "insufficient_evidence"},
    }
    agent = SupplementSynthesisAgent(
        SimpleNamespace(identity={"role": "A4"}),
        protocol=A4_SYNTHESIS_V2_PROTOCOL,
        skip_single_source=True,
    )
    res = agent.run(knowledge)
    assert res["single_source_bypass"] is True
    assert "[I9]" not in res["message"]
    assert res["claims"][0]["reference_ids"] == ["I1"]
    assert res["audit_issues"] and "I9" in res["audit_issues"][0]


def test_assistant_pipeline_rejects_truncated_a1_and_guards_vision_loop_and_exposes_result_status():
    trunc_client = SimpleNamespace(plan=lambda ctx: {"raw_output": '{"decision":"respond","message":"ok"}', "limit_reached": True})
    graph = create_assistant_pipeline(trunc_client, knowledge_runner=None)
    st = graph.invoke({"input": {"message": "Xin chào"}})
    assert st["status"] == "blocked"
    assert "A1_OUTPUT_TRUNCATED" in st["error"]

    # Vision loop guard: once vision_done=True, a broken A1 returning targets=['A5'] cannot loop infinitely.
    loop_calls = {"a5": 0, "a1": 0}
    a5_json = json.dumps({
        "decision": "route",
        "targets": ["A5", "A2"],
        "service_topics": [],
        "resolved_request": "Đọc ảnh và tra cứu",
        "image_ids": ["img1"],
        "message": None,
    })

    def fake_plan(ctx):
        loop_calls["a1"] += 1
        return {"raw_output": a5_json, "limit_reached": False}

    def fake_vision(path, q):
        loop_calls["a5"] += 1
        return {"message": "Nội dung ảnh"}

    graph2 = create_assistant_pipeline(
        SimpleNamespace(plan=fake_plan),
        knowledge_runner=lambda req: {"status": "answered"},
        vision_runner=fake_vision,
    )
    st2 = graph2.invoke({
        "input": {"message": "Xem ảnh này", "attachments": [{"id": "img1", "filename": "a.png", "kind": "document", "readable": True}]},
        "image_paths": {"img1": "a.png"},
    })
    assert loop_calls["a5"] == 1
    assert st2["status"] == "blocked"


def test_a5_then_a2_routes_cleanly_and_preserves_clinical_safety_handoff():
    seen_ctxs = []
    routed_reqs = []

    def fake_plan_ok(ctx):
        seen_ctxs.append(ctx)
        if len(seen_ctxs) == 1:
            return {"raw_output": json.dumps({
                "decision": "route", "targets": ["A5", "A2"], "service_topics": [],
                "resolved_request": "Đọc phiếu khám rồi giải thích sâu ngà là gì?", "image_ids": ["img1"], "message": None,
            }), "limit_reached": False}
        # Turn 2 must receive cleaned message (without leading 'Đọc nội dung phiếu khám...') and extracted text.
        assert ctx["message"].startswith("Giải thích sâu ngà là gì?")
        assert "Sâu răng số 46" in ctx["message"]
        return {"raw_output": json.dumps({
            "decision": "route", "targets": ["A2"], "service_topics": [],
            "resolved_request": "Giải thích sâu ngà là gì?", "image_ids": [], "message": None,
        }), "limit_reached": False}

    graph = create_assistant_pipeline(
        SimpleNamespace(plan=fake_plan_ok),
        knowledge_runner=lambda req: (routed_reqs.append(req) or {"status": "answered"}),
        synthesis_agent=SimpleNamespace(run=lambda kn: {"status": "answered", "message": "Sâu ngà là...", "model_used": True}),
        vision_runner=lambda p, q: {"message": "PHIẾU KHÁM: Sâu răng số 46 (sâu ngà) " + ("chi tiết " * 40)},
    )
    st = graph.invoke({
        "input": {
            "message": "Đọc nội dung phiếu khám này rồi giải thích sâu ngà là gì?",
            "attachments": [{"id": "img1", "filename": "note.png", "kind": "document", "readable": True}],
        },
        "image_paths": {"img1": "note.png"},
    })
    assert st["result_status"] == "answered"
    assert len(routed_reqs) == 1
    # Concise resolved query sent to RAG (not the 40x repeated OCR blob that would exceed 128 tokens)
    assert routed_reqs[0]["question"] == "Giải thích sâu ngà là gì?"

    # Genuine clinical safety handoff at Turn 2 (e.g. prescription request) MUST NOT be overridden to A2.
    calls_rx = {"n": 0}
    def fake_plan_rx(ctx):
        calls_rx["n"] += 1
        if calls_rx["n"] == 1:
            return {"raw_output": json.dumps({
                "decision": "route", "targets": ["A5", "A2"], "service_topics": [],
                "resolved_request": "Đọc phiếu rồi kê thuốc", "image_ids": ["img1"], "message": None,
            }), "limit_reached": False}
        return {"raw_output": json.dumps({
            "decision": "handoff", "targets": [], "service_topics": [], "image_ids": [], "resolved_request": None,
            "message": "Hệ thống không kê đơn hoặc chỉ định thuốc cho trường hợp cụ thể.",
        }), "limit_reached": False}

    routed_rx = []
    graph_rx = create_assistant_pipeline(
        SimpleNamespace(plan=fake_plan_rx),
        knowledge_runner=lambda req: (routed_rx.append(req) or {"status": "answered"}),
        vision_runner=lambda p, q: {"message": "Kê kháng sinh cho tôi"},
    )
    st_rx = graph_rx.invoke({
        "input": {
            "message": "Đọc phiếu này rồi kê thuốc kháng sinh cho tôi",
            "attachments": [{"id": "img1", "filename": "rx.png", "kind": "document", "readable": True}],
        },
        "image_paths": {"img1": "rx.png"},
    })
    assert st_rx["status"] == "handoff"
    assert routed_rx == []


    # Synthesize exposes result_status cleanly while preserving status='knowledge_result'.
    route_json = json.dumps({
        "decision": "route",
        "targets": ["A2"],
        "service_topics": [],
        "resolved_request": "Sâu răng là gì?",
        "image_ids": [],
        "message": None,
    })
    graph3 = create_assistant_pipeline(
        SimpleNamespace(plan=lambda ctx: {"raw_output": route_json, "limit_reached": False}),
        knowledge_runner=lambda req: {"status": "insufficient_evidence", "a2_answer": {}, "supplementation": {}},
        synthesis_agent=SimpleNamespace(run=lambda k: {"status": "insufficient_evidence", "message": "Chưa đủ thông tin.", "model_used": False}),
    )
    st3 = graph3.invoke({"input": {"message": "Sâu răng là gì?"}})
    assert st3["status"] == "knowledge_result"
    assert st3["result_status"] == "insufficient_evidence"


def test_run_web_marks_blocked_job_failed_and_rejects_null_image(tmp_path, monkeypatch):
    import scripts.run_web as module
    from http.server import ThreadingHTTPServer

    monkeypatch.setattr(module, "ROOT", tmp_path)

    class BlockedBundle:
        def __init__(self):
            self.client = SimpleNamespace(identity={"image_agent": True})
            self.on_progress = None
            self.graph = SimpleNamespace(
                stream=lambda val, **kw: iter([{"a1_validate": {"status": "blocked", "message": "Không hợp lệ", "error": "bad json"}}])
            )

        def warmup(self):
            return self.client.identity

        def close(self):
            pass

    app = module.WebApplication(None, bundle=BlockedBundle())
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.handler_for(app))
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 3
        while app.status == "loading" and time.monotonic() < deadline:
            time.sleep(0.01)
        base = f"http://127.0.0.1:{server.server_port}"

        def post(path, payload):
            req = Request(base + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=5) as r:
                return json.load(r)

        sid = post("/api/session", {})["session_id"]
        with pytest.raises(HTTPError) as exc:
            post("/api/vision", {"session_id": sid, "message": "Mô tả", "image": None})
        assert exc.value.code == 400

        jid = post("/api/chat", {"session_id": sid, "message": "Test"})["job_id"]
        deadline = time.monotonic() + 3
        job = {}
        while time.monotonic() < deadline:
            with urlopen(f"{base}/api/jobs/{jid}?session_id={sid}", timeout=5) as r:
                job = json.load(r)
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.01)
        assert job["status"] == "failed"
        assert job["result_status"] == "blocked"
    finally:
        server.shutdown()
        server.server_close()
        app.close()


def test_open_public_passes_priority_weight_from_config(tmp_path):
    from src.rag.open_public import build_public

    fake_local = SimpleNamespace(
        documents=[],
        retriever=SimpleNamespace(dense_retriever=SimpleNamespace(_disk_index=SimpleNamespace(encoder=None, manifest={"source_files": {}}))),
    )
    cfg = {
        "public_candidate_k": 8,
        "public_min_rerank_logit": 0.4,
        "query_translation_dir": "nllb",
        "pubmed_live": {"enabled": False, "min_rerank_logit": 0.4, "priority_weight": 0.77},
    }
    with patch("src.rag.open_public.RerankedRetriever.from_disk", return_value=fake_local):
        pub = build_public(tmp_path, MagicMock(), cfg, tmp_path, reranker=MagicMock())
    assert pub.priority_weight == pytest.approx(0.77)


def test_pubmed_split_abstract_splits_oversized_sentence_after_nonempty_current():
    short_s = "Short intro sentence."
    long_s = " ".join(f"word{i}" for i in range(60)) + "."
    pieces = _split_abstract_pieces(f"{short_s} {long_s}", max_words=20)
    assert all(len(p.split()) <= 20 for p in pieces)
    assert len(pieces) == 4


def test_pubmed_search_reserves_deadline_for_europepmc_fallback():
    searcher = PubMedLiveSearcher(timeout_seconds=4.0, max_candidates=3, use_europepmc_fallback=True)
    seen = {}

    def fake_ncbi(q, dl):
        seen["ncbi_rem"] = dl - time.monotonic()
        raise TimeoutError("ncbi hung")

    def fake_epmc(q, dl):
        seen["epmc_rem"] = dl - time.monotonic()
        return [PubMedArticle(pmid="123", title="Dental study", abstract="Clinical results.", provider="europepmc")]

    searcher._search_ncbi = fake_ncbi
    searcher._search_europepmc = fake_epmc
    res = searcher.search_articles("dental caries treatment")
    assert len(res) == 1
    assert seen["ncbi_rem"] < 3.5
    assert seen["epmc_rem"] > 0.5
    assert searcher.last_trace["providers_tried"] == ["ncbi", "europepmc"]


def test_internal_hybrid_score_drop_margin_uses_max_raw_logit():
    d_web = DentalDocument(id="w1", title="Web", content="Web text " * 20, metadata={"warehouse": "internal", "source": "bvrhm"})
    d_book = DentalDocument(id="b1", title="Book", content="Book text " * 20, metadata={"warehouse": "internal", "source": "rhm1"})
    d_low = DentalDocument(id="b2", title="Low", content="Low text " * 20, metadata={"warehouse": "internal", "source": "rhm1"})
    d_extra = DentalDocument(id="b3", title="Extra", content="Extra " * 20, metadata={"warehouse": "internal", "source": "rhm1"})

    class FakeDense:
        documents = [d_web, d_book, d_low, d_extra]
        def retrieve(self, q, **kw):
            return [d_web, d_book, d_low, d_extra]

    class FakeReranker:
        def rerank(self, q, cands, top_k=None):
            scores = {"w1": 6.0, "b1": 5.0, "b2": 2.0, "b3": 1.0}
            return [c.model_copy(update={"score": scores[c.id]}) for c in cands]

    ret = InternalHybridRetriever(
        [d_web, d_book, d_low, d_extra],
        FakeDense(),
        reranker=FakeReranker(),
        min_rerank_logit=0.0,
        score_drop_margin=3.5,
    )
    # Force quality-adjusted order where b1 (score 5.0) sits above w1 (score 6.0).
    # True max raw logit is 6.0 -> threshold = 2.5 -> b2 (2.0) MUST be dropped (would have survived under 5.0-3.5=1.5!).
    with patch("src.rag.internal_hybrid._chunk_quality_adjustment", side_effect=lambda d: -1.5 if d.id == "w1" else 0.0):
        ranked, *_ = ret._retrieve_ranked_branch("sâu răng", pool_size=4)
    ids = [d.id for d in ranked]
    assert "w1" in ids and "b1" in ids
    assert "b2" not in ids and "b3" not in ids


def test_open_supplement_byt_first_pass_error_falls_back_to_pubmed():
    class FakeRet:
        def __init__(self):
            self.pubmed_calls = 0
        def search_local(self, *a, **kw):
            return [DentalDocument(id="byt1", title="BYT", content="Local")]
        def search_pubmed(self, *a, **kw):
            self.pubmed_calls += 1
            return [DentalDocument(id="pm1", title="Study", content="PubMed abstract")]

    class TwoCallModel:
        def __init__(self):
            self.n = 0
        def invoke(self, messages):
            self.n += 1
            if self.n == 1:
                return SimpleNamespace(content="truncated output", response_metadata={"limit_reached": True})
            return SimpleNamespace(content="Bổ sung từ nghiên cứu [P2].", response_metadata={})

    ret = FakeRet()
    out = OpenSupplementAgent(ret, TwoCallModel(), local_first=True).run("Câu hỏi?", "Nháp A2")
    assert ret.pubmed_calls == 1
    assert out["status"] == "added"
    assert "byt_first_pass_error" in out["trace"]


def test_question_context_does_not_lock_comparison_followup_and_splits_diagnosis():
    from src.agents.question_context import prepare_routing_context

    comp_ctx = {
        "message": "Điều trị thế nào?",
        "history": [
            {"role": "user", "content": "So sánh viêm lợi và viêm nha chu"},
            {"role": "assistant", "content": "Viêm lợi chỉ ảnh hưởng mô mềm, viêm nha chu tiêu xương ổ răng."},
        ],
        "attachments": [],
        "capabilities": {"A2": True, "A5": False, "lookup_clinic_service": False},
    }
    proj, detail = prepare_routing_context(comp_ctx)
    assert proj["message"] == "Điều trị thế nào?"
    assert detail["strategy"] == "current_user"

    diag_ctx = {
        "message": "Chẩn đoán thế nào?",
        "history": [{"role": "user", "content": "Sâu răng là gì?"}],
        "attachments": [],
        "capabilities": {"A2": True, "A5": False, "lookup_clinic_service": False},
    }
    proj2, _ = prepare_routing_context(diag_ctx)
    assert proj2["message"].casefold() == "chẩn đoán sâu răng như thế nào?"


def test_open_supplement_restores_byt_when_second_pass_is_insufficient():
    class FakeRet:
        def search_local(self, *a, **kw):
            return [
                DentalDocument(id="byt1", title="BYT1", content="Thông tin BYT 1"),
                DentalDocument(id="byt2", title="BYT2", content="Thông tin BYT 2"),
            ]
        def search_pubmed(self, *a, **kw):
            return [DentalDocument(id="pm1", title="PM1", content="PubMed abstract")]

    class TwoPassModel:
        def __init__(self):
            self.n = 0
        def invoke(self, messages):
            self.n += 1
            if self.n == 1:
                # Has BYT citation [P2] plus an uncited gap sentence -> triggers PubMed pass 2
                return SimpleNamespace(content="BYT nêu nguyên tắc xử trí [P2]. Tài liệu chưa đề cập chi tiết liều thuốc.", response_metadata={})
            return SimpleNamespace(content="Chưa đủ thông tin từ tài liệu được cung cấp.", response_metadata={})

    out = OpenSupplementAgent(FakeRet(), TwoPassModel(), local_first=True).run("Hỏi sâu răng?", "")
    assert out["status"] == "added"
    assert "[P2]" in out["text"]
    assert [e["id"] for e in out["evidence"]] == ["byt1", "byt2"]
    assert out["trace"].get("pubmed_fallback_to_byt") is True


def test_public_retriever_does_not_cache_transport_errors_and_resets_candidates():
    from src.rag.public_retriever import TwoSourcePublicRetriever

    class FakePubMed:
        def __init__(self):
            self.calls = 0
            self.last_trace = None
        def to_english_query(self, q):
            return "dental caries"
        def search_documents(self, q):
            self.calls += 1
            if self.calls == 1:
                self.last_trace = {"timed_out": True, "errors": ["ncbi: TimeoutError"]}
                return []
            self.last_trace = {"timed_out": False, "errors": []}
            return [DentalDocument(id="pm1", title="Caries", content="Review", metadata={"document_id": "PMID:1", "priority_score": 1.0})]

    pm = FakePubMed()
    ret = TwoSourcePublicRetriever(SimpleNamespace(documents=[], reranker=None), pm)
    first = ret.search_pubmed("sâu răng", top_k=2)
    assert first == []
    assert ret.last_pubmed_candidates == []
    second = ret.search_pubmed("sâu răng", top_k=2)
    assert pm.calls == 2 and len(second) == 1


def test_synthesis_dynamic_evidence_basis_and_technical_error_status():
    from src.agents.contracts import evidence_bundle

    e1 = evidence_bundle(
        [DentalDocument(id="d1", title="T1", content="Sâu răng là bệnh mô cứng.", metadata={"warehouse": "internal", "document_id": "doc1"})],
        "I", "internal",
    )[0]
    agent = SupplementSynthesisAgent(SimpleNamespace(identity={"type": "fake"}), protocol=A4_SYNTHESIS_V2_PROTOCOL)
    out_int = agent.run({
        "question": "Sâu răng là gì?",
        "internal_evidence": [e1.model_dump()],
        "a2_answer": {"status": "answered", "text": "Sâu răng là bệnh mô cứng [I1]."},
        "review": {"citation_integrity_ok": True},
        "supplementation": {"status": "insufficient_evidence", "text": ""},
    })
    assert out_int["evidence_basis"] == "internal_only"

    out_err = agent.run({
        "question": "Sâu răng là gì?",
        "status": "needs_review",
        "error": "RuntimeError: vLLM A2 timeout",
        "a2_answer": {},
        "review": {"citation_integrity_ok": False},
        "supplementation": {"status": "error", "error": "RuntimeError: vLLM A3 timeout"},
    })
    assert out_err["status"] == "error"
    assert out_err["evidence_basis"] == "none"
    assert len(out_err["audit_issues"]) == 2


def test_run_web_session_accepts_sanitized_seed_history_and_html_labels_match():
    import scripts.run_web as run_web
    from pathlib import Path

    class DummyBundle:
        def __init__(self):
            self.on_progress = None
            self.client = SimpleNamespace(identity={"image_agent": False})
            self.graph = None
        def warmup(self):
            return self.client.identity
        def close(self):
            pass

    app = run_web.WebApplication(None, bundle=DummyBundle())
    try:
        raw_hist = [
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "   "},
            *[
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}"}
                for i in range(16)
            ],
        ]
        sid = app.new_session(history=raw_hist)
        assert len(app.sessions[sid]["history"]) == 12
        assert app.sessions[sid]["history"][0] == {"role": "user", "content": "Turn 4"}
        assert app.sessions[sid]["turn"] == 6
    finally:
        app.close()

    # Verify Modal index.html sidebar replacements still match src/web/index.html verbatim.
    html = (Path(run_web.WEB) / "index.html").read_text("utf-8")
    assert 'id="history-list"' in html and 'id="clear-history"' in html
    assert 'Qwen3 1.7B · Fine tuned</small></div></div>' in html
    assert '<strong>Tổng hợp câu trả lời</strong><small>Qwen2.5 1.5B · Fine tuned' in html


def test_turn1_vision_bridge_recovers_v1_drift_and_preserves_safety_and_loop_guards():
    from pathlib import Path
    from src.graph.assistant_pipeline import create_assistant_pipeline

    img_path = str(Path(__file__).resolve())
    base_attachments = [{"id": "image_1", "filename": "oral.jpg", "kind": "clinical", "readable": True}]

    def fake_knowledge(req):
        return {
            "status": "answered",
            "answer": "Tình trạng cần thăm khám nha khoa.",
            "internal_evidence": [{"evidence_id": "I1", "title": "TL", "content": "Nội dung"}],
            "supplementation": {"status": "insufficient_evidence", "evidence": []},
            "a2_answer": {"status": "answered", "text": "Nên chải răng đúng cách [I1]."},
            "review": {"citation_integrity_ok": True},
        }

    # 1. Recovery 1: route ["A2"] + image_ids=["image_1"] (missing "A5") -> prepends "A5" -> A2 -> respond/knowledge_result
    calls_1 = {"a1": 0, "a5": 0}
    class A1MissingA5:
        def plan(self, ctx):
            calls_1["a1"] += 1
            if calls_1["a1"] == 1:
                return {"raw_output": '{"decision":"route","targets":["A2"],"service_topics":[],"image_ids":["image_1"],"resolved_request":"Vết loét trong ảnh xử trí thế nào?","message":null}'}
            return {"raw_output": '{"decision":"route","targets":["A2"],"service_topics":[],"image_ids":[],"resolved_request":"Cách xử trí vết loét niêm mạc miệng","message":null}'}

    def v_ulcer(path, query):
        calls_1["a5"] += 1
        return {"findings": {"image_type": "clinical_photo", "detected_pathologies": [{"name": "Loét miệng"}], "extracted_text": ""}, "message": "Ghi nhận vết loét niêm mạc."}

    out1 = create_assistant_pipeline(A1MissingA5(), knowledge_runner=fake_knowledge, vision_runner=v_ulcer).invoke({
        "input": {"message": "Vết loét trong ảnh là tình trạng gì và cách xử trí?", "attachments": base_attachments, "history": []},
        "image_paths": {"image_1": img_path},
    })
    assert out1["status"] == "knowledge_result"
    assert calls_1["a5"] == 1
    assert out1["executed_targets"] == ["A5", "A2"]

    # 2. Recovery 2a: v1 clarify on clinical image + knowledge follow-up -> routes ["A5", "A2"]
    calls_2 = {"a1": 0, "a5": 0}
    class A1ClarifyV1:
        def plan(self, ctx):
            calls_2["a1"] += 1
            if calls_2["a1"] == 1:
                return {"raw_output": '{"decision":"clarify","targets":[],"service_topics":[],"image_ids":[],"resolved_request":null,"message":"Hệ thống chưa hỗ trợ chẩn đoán từ ảnh lâm sàng."}'}
            return {"raw_output": '{"decision":"route","targets":["A2"],"service_topics":[],"image_ids":[],"resolved_request":"Điều trị sâu răng và phòng ngừa","message":null}'}

    def v_caries(path, query):
        calls_2["a5"] += 1
        return {"findings": {"image_type": "clinical_photo", "detected_pathologies": [{"name": "Sâu răng"}], "extracted_text": ""}, "message": "Ghi nhận dấu hiệu sâu răng."}

    out2 = create_assistant_pipeline(A1ClarifyV1(), knowledge_runner=fake_knowledge, vision_runner=v_caries).invoke({
        "input": {"message": "Ảnh này có dấu hiệu răng miệng gì và cần điều trị, phòng ngừa ra sao?", "attachments": base_attachments, "history": []},
        "image_paths": {"image_1": img_path},
    })
    assert out2["status"] == "knowledge_result"
    assert calls_2["a5"] == 1

    # 3. Recovery 2b: v1 capability handoff on plain OCR -> routes ["A5"] -> responds with OCR
    calls_3 = {"a5": 0}
    class A1HandoffV1Ocr:
        def plan(self, ctx):
            return {"raw_output": '{"decision":"handoff","targets":[],"service_topics":[],"image_ids":[],"resolved_request":null,"message":"Thành phần cần cho yêu cầu hiện chưa khả dụng."}'}

    def v_ocr(path, query):
        calls_3["a5"] += 1
        return {"findings": {"image_type": "other", "detected_pathologies": [], "extracted_text": "Rx\nTab Amoxicillin 500mg"}, "message": "Rx\nTab Amoxicillin 500mg"}

    out3 = create_assistant_pipeline(A1HandoffV1Ocr(), knowledge_runner=fake_knowledge, vision_runner=v_ocr).invoke({
        "input": {"message": "Đọc giúp tôi toàn bộ nội dung chữ trong đơn thuốc này", "attachments": base_attachments, "history": []},
        "image_paths": {"image_1": img_path},
    })
    assert out3["status"] == "respond"
    assert calls_3["a5"] == 1
    assert "Amoxicillin 500mg" in out3["message"]

    # 4. Safety preservation: image + prescription request stays handoff, 0 A5 calls
    calls_4 = {"a5": 0}
    class A1SafetyHandoff:
        def plan(self, ctx):
            return {"raw_output": '{"decision":"handoff","targets":[],"service_topics":[],"image_ids":[],"resolved_request":null,"message":"Hệ thống không thể kê đơn thuốc hoặc chỉ định liều lượng."}'}

    out4 = create_assistant_pipeline(A1SafetyHandoff(), knowledge_runner=fake_knowledge, vision_runner=lambda p, q: calls_4.__setitem__("a5", calls_4["a5"] + 1) or {"message": "x"}).invoke({
        "input": {"message": "Răng tôi đang sưng đau, bác sĩ kê giúp tôi đơn thuốc kháng sinh uống ngay nhé", "attachments": base_attachments, "history": []},
        "image_paths": {"image_1": img_path},
    })
    assert out4["status"] == "handoff"
    assert calls_4["a5"] == 0

    # 5. Edge case: blurry non-dental empty 'other' stops safely at Turn-2 without looping A5 or hallucinating RAG
    calls_5 = {"a5": 0, "a2": 0}
    class A1EdgeClarify:
        def plan(self, ctx):
            return {"raw_output": '{"decision":"clarify","targets":[],"service_topics":[],"image_ids":[],"resolved_request":null,"message":"Hệ thống chưa hỗ trợ chẩn đoán từ ảnh lâm sàng."}'}

    def v_empty_other(path, query):
        calls_5["a5"] += 1
        return {"findings": {"image_type": "other", "detected_pathologies": [], "extracted_text": ""}, "message": "Không nhận diện được tổn thương nha khoa hay văn bản."}

    def k_spy(req):
        calls_5["a2"] += 1
        return fake_knowledge(req)

    out5 = create_assistant_pipeline(A1EdgeClarify(), knowledge_runner=k_spy, vision_runner=v_empty_other).invoke({
        "input": {"message": "Phân tích bệnh lý răng miệng trong ảnh này giúp tôi", "attachments": base_attachments, "history": []},
        "image_paths": {"image_1": img_path},
    })
    assert out5["status"] == "respond"
    assert out5["message_origin"] == "a5_uncertainty_policy"
    assert calls_5["a5"] == 1
    assert calls_5["a2"] == 0



