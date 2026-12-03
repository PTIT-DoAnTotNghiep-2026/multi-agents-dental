"""Kiểm thử Nguồn 2 PubMed trực tuyến, ưu tiên BYT trước -> PubMed sau và tương thích kiểm chứng/review."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agents.contracts import Draft, DraftClaim, EvidenceQuote, citation_of, evidence_bundle
from src.agents.evidence_review import audit_quote, body_start
from src.agents.public_retrieval import retrieve_public_evidence
from src.agents.synthesis import SynthesisAgent
from src.agents.verification import VerificationAgent
from src.graph.pipeline_review import review_run
from src.rag.base import DentalDocument
from src.rag.entailment import aggregate_predictions
from src.rag.public_retriever import TwoSourcePublicRetriever
from src.rag.pubmed_live import (
    PubMedArticle,
    PubMedLiveSearcher,
    article_to_documents,
    parse_europepmc_json,
    parse_ncbi_efetch_xml,
    score_article_priority,
)


SAMPLE_EFETCH_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>40000001</PMID>
      <Article>
        <Journal>
          <ISOAbbreviation>Int J Paediatr Dent</ISOAbbreviation>
          <JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Molar incisor hypomineralisation prevalence survey in primary school children.</ArticleTitle>
        <Abstract>
          <AbstractText Label="METHODS">Cross-sectional survey among 800 children aged 8 to 10 years showing hypomineralised lesions.</AbstractText>
        </Abstract>
        <PublicationTypeList>
          <PublicationType>Journal Article</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="pmid">40000001</ArticleId>
        <ArticleId IdType="doi">10.1111/test.001</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>40000002</PMID>
      <Article>
        <Journal>
          <ISOAbbreviation>Cochrane Database Syst Rev</ISOAbbreviation>
          <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Silver diamine fluoride for arresting dental caries in children: A systematic review.</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Silver diamine fluoride 38% is widely used to arrest active dentine caries lesions.</AbstractText>
          <AbstractText Label="RESULTS">Pooled clinical trial data show 38% silver diamine fluoride effectively arrests coronal caries.</AbstractText>
        </Abstract>
        <PublicationTypeList>
          <PublicationType>Journal Article</PublicationType>
          <PublicationType>Systematic Review</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="pmid">40000002</ArticleId>
        <ArticleId IdType="pmc">PMC9999999</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>40000003</PMID>
      <Article>
        <Journal>
          <ISOAbbreviation>J Dent Res</ISOAbbreviation>
          <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Retracted note on dental caries.</ArticleTitle>
        <Abstract>
          <AbstractText>This article has been retracted due to methodology issues in data collection.</AbstractText>
        </Abstract>
        <PublicationTypeList>
          <PublicationType>Retracted Publication</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


class FakeLocalRetriever:
    """Giả lập Nguồn 1 BYT ngoại tuyến (không cần nạp E5/Reranker thật)."""

    def __init__(self, docs_by_hit=None, stored_docs=None):
        self.hits = list(docs_by_hit or [])
        self.documents = list(stored_docs or self.hits)
        self.calls = []
        self.min_rerank_logit = None
        self.reranker = None

    def retrieve(self, query, top_k=2):
        self.calls.append((query, top_k, None))
        return [doc.model_copy(deep=True) for doc in self.hits[:top_k]]

    def retrieve_excluding(self, query, top_k=2, **options):
        self.calls.append((query, top_k, options))
        excluded_ids = set(options.get("document_ids", ()))
        excluded_sources = set(options.get("sources", ()))
        return [
            doc.model_copy(deep=True)
            for doc in self.hits
            if doc.metadata.get("document_id") not in excluded_ids
            and doc.metadata.get("source") not in excluded_sources
        ][:top_k]

    def rank_candidates(self, query, candidates, top_k=2):
        return sorted(candidates, key=lambda d: d.score, reverse=True)[:top_k]


def _make_byt_doc(doc_id="BYT-3108-2015", chunk_id="byt-c1", score=3.5):
    title = "Hướng dẫn chẩn đoán và điều trị một số bệnh về Răng Hàm Mặt"
    heading = ["Chương 1", "Điều trị tủy"]
    content = f"{title}\n{' > '.join(heading)}\nĐiều trị tủy răng nhằm loại bỏ mô tủy viêm nhiễm và hàn kín hệ thống ống tủy."
    return DentalDocument(
        id=chunk_id,
        title=title,
        content=content,
        category="byt",
        score=score,
        metadata={
            "warehouse": "public",
            "source_type": "public",
            "source": "byt",
            "document_id": doc_id,
            "chunk_id": chunk_id,
            "heading_path": heading,
            "language": "vi",
            "source_url": "file://byt.pdf",
        },
    )


def test_parse_ncbi_efetch_xml_filters_retracted_and_preserves_structured_abstract():
    articles = parse_ncbi_efetch_xml(SAMPLE_EFETCH_XML)
    assert [a.pmid for a in articles] == ["40000001", "40000002"]
    sr = articles[1]
    assert sr.publication_year == 2025
    assert "Systematic Review" in sr.publication_types
    assert sr.pmcid == "PMC9999999"
    assert "BACKGROUND:" in sr.abstract and "RESULTS:" in sr.abstract


def test_parse_europepmc_json_parses_fields_cleanly():
    payload = {
        "resultList": {
            "result": [
                {
                    "pmid": "39111111",
                    "title": "<i>Management</i> of molar incisor hypomineralisation: clinical guideline.",
                    "abstractText": "<p>Clinical recommendations for managing MIH affected first permanent molars in paediatric patients.</p>",
                    "pubYear": "2024",
                    "firstPublicationDate": "2024-06-01",
                    "pubTypeList": {"pubType": ["Practice Guideline", "Journal Article"]},
                    "journalInfo": {"journal": {"medlineAbbreviation": "Eur Arch Paediatr Dent"}},
                    "doi": "10.1007/epmc.1",
                }
            ]
        }
    }
    articles = parse_europepmc_json(payload)
    assert len(articles) == 1
    art = articles[0]
    assert art.pmid == "39111111"
    assert art.title == "Management of molar incisor hypomineralisation: clinical guideline"
    assert "<i>" not in art.title and "<p>" not in art.abstract
    assert art.journal == "Eur Arch Paediatr Dent"


def test_priority_scoring_prefers_guideline_and_systematic_review_and_recent():
    old_article = PubMedArticle("1", "Caries study", "Long enough abstract text about dental caries treatment.", publication_year=2008, publication_types=("Journal Article",))
    old_review = PubMedArticle("2", "Caries review", "Long enough abstract text about dental caries review.", publication_year=2010, publication_types=("Review",))
    recent_sr = PubMedArticle("3", "Caries SR", "Long enough abstract text about systematic review.", publication_year=2025, publication_types=("Systematic Review",))
    guideline = PubMedArticle("4", "Caries guideline", "Long enough abstract text about clinical practice guideline.", publication_year=2025, publication_types=("Practice Guideline",))
    assert score_article_priority(guideline, 2026) > score_article_priority(recent_sr, 2026)
    assert score_article_priority(recent_sr, 2026) > score_article_priority(old_review, 2026)
    assert score_article_priority(old_review, 2026) > score_article_priority(old_article, 2026)


def test_article_to_documents_matches_evidence_review_contract():
    long_sentences = " ".join(f"Sentence {i} shows silver diamine fluoride arrests dentine caries lesions." for i in range(60))
    article = PubMedArticle(
        pmid="40000002",
        title="Silver diamine fluoride guideline",
        abstract=long_sentences,
        journal="J Dent",
        publication_year=2025,
        publication_types=("Practice Guideline",),
    )
    docs = article_to_documents(article, max_words_per_chunk=120)
    assert len(docs) >= 2
    for doc in docs:
        ev = evidence_bundle([doc], "P", "public")[0]
        start = body_start(ev)
        assert start > len(doc.title)
        quote_text = doc.content[start : start + 40]
        assert audit_quote(ev, EvidenceQuote(evidence_id=ev.evidence_id, text=quote_text)) is not None
        assert doc.metadata["source_url"] == "https://pubmed.ncbi.nlm.nih.gov/40000002/"
        assert doc.metadata["document_id"] == "PMID-40000002"
        assert doc.metadata["language"] == "en"


def test_pubmed_searcher_handles_timeout_and_falls_back_to_europepmc():
    calls = []

    def flaky_http(url, timeout):
        calls.append((url, timeout))
        if "eutils.ncbi.nlm.nih.gov" in url:
            raise TimeoutError("NCBI timed out")
        return json.dumps({
            "resultList": {
                "result": [
                    {
                        "pmid": "39555555",
                        "title": "MIH systematic review.",
                        "abstractText": "Comprehensive systematic review of molar incisor hypomineralisation prevalence globally.",
                        "pubYear": "2025",
                        "pubTypeList": {"pubType": ["Systematic Review"]},
                        "journalTitle": "Caries Res",
                    }
                ]
            }
        }).encode("utf-8")

    searcher = PubMedLiveSearcher(
        timeout_seconds=3.0,
        query_translator=lambda q: "molar incisor hypomineralisation prevalence" if "kém khoáng" in q else q,
        http_get=flaky_http,
    )
    docs = searcher.search_documents("Tỉ lệ hiện mắc răng kém khoáng hóa MIH")
    assert len(docs) == 1
    assert docs[0].metadata["pmid"] == "39555555"
    assert docs[0].metadata["provider"] == "europepmc"
    assert searcher.last_trace["timed_out"] is True
    assert searcher.last_trace["providers_tried"] == ["ncbi", "europepmc"]


def test_pubmed_searcher_returns_empty_on_total_failure():
    def dead_http(url, timeout):
        raise TimeoutError("offline")

    searcher = PubMedLiveSearcher(timeout_seconds=1.5, http_get=dead_http)
    assert searcher.search_documents("silver diamine fluoride") == []
    assert searcher.last_trace["timed_out"] is True
    assert searcher.last_trace["returned_articles"] == 0


def test_two_source_retriever_never_calls_pubmed_when_byt_matches():
    http_calls = []
    searcher = PubMedLiveSearcher(
        timeout_seconds=2.0,
        http_get=lambda url, timeout: http_calls.append(url) or b"{}",
    )
    byt_doc = _make_byt_doc(score=2.5)
    local = FakeLocalRetriever(docs_by_hit=[byt_doc])
    retriever = TwoSourcePublicRetriever(local, searcher, min_rerank_logit=-1.0)

    selected, trace = retrieve_public_evidence(retriever, "Điều trị tủy răng thế nào?", "Lấy tủy loại bỏ mô viêm.")
    assert len(selected) == 1
    assert selected[0].id == "byt-c1"
    assert http_calls == []
    assert retriever.last_trace["pubmed_triggered"] is False
    assert trace["selected_chunk_ids"] == ["byt-c1"]


def test_two_source_retriever_triggers_pubmed_after_byt_returns_empty_and_passes_review():
    http_calls = []

    def fake_http(url, timeout):
        http_calls.append(url)
        if "esearch.fcgi" in url:
            return json.dumps({"esearchresult": {"idlist": ["40000001", "40000002", "40000003"]}}).encode("utf-8")
        return SAMPLE_EFETCH_XML

    searcher = PubMedLiveSearcher(timeout_seconds=3.0, http_get=fake_http)
    weak_byt = _make_byt_doc(score=-3.0)
    local = FakeLocalRetriever(docs_by_hit=[weak_byt], stored_docs=[weak_byt])
    retriever = TwoSourcePublicRetriever(local, searcher, min_rerank_logit=-0.5)

    selected, trace = retrieve_public_evidence(
        retriever,
        "silver diamine fluoride arresting dentine caries",
        "Silver diamine fluoride 38% arrests active dentine caries lesions.",
    )
    assert len(http_calls) == 2
    assert selected[0].metadata["source"] == "pubmed"
    assert selected[0].metadata["document_id"] == "PMID-40000002"
    assert retriever.last_trace["pubmed_triggered"] is True
    assert trace["selection"] == "pubmed_live_fallback"

    # Kiểm tra tích hợp pipeline_review với catalog đã cập nhật live_documents
    internal_doc = _make_byt_doc(doc_id="INT-1", chunk_id="int-c1")
    internal_doc.metadata["warehouse"] = "internal"
    internal_doc.metadata["source"] = "rhm1"
    internal_ev = evidence_bundle([internal_doc], "I", "internal")[0]
    pub_ev = evidence_bundle([selected[0]], "P", "public")[0]
    quote = "Silver diamine fluoride 38% is widely used to arrest active dentine caries lesions."
    state = {
        "question": "silver diamine fluoride arresting dentine caries",
        "internal_evidence": [internal_ev.model_dump()],
        "draft": Draft(
            status="draft",
            claims=[DraftClaim(claim_id="c1", text="SDF arrests caries.", citations=[citation_of(internal_ev)])],
        ).model_dump(),
        "verification": {
            "checks": [
                {
                    "claim_id": "c1",
                    "status": "supported",
                    "internal_support": "supported",
                    "public_support": "supported",
                    "internal_evidence": [internal_ev.model_dump()],
                    "public_evidence": [pub_ev.model_dump()],
                    "supporting_quotes": [
                        {
                            "evidence_id": pub_ev.evidence_id,
                            "chunk_id": pub_ev.chunk_id,
                            "document_id": pub_ev.metadata["document_id"],
                            "quote": quote,
                        }
                    ],
                }
            ]
        },
        "answer": {
            "answer": "Silver diamine fluoride giúp chặn sâu ngà tiến triển.",
            "citations": [citation_of(internal_ev).model_dump(), citation_of(pub_ev).model_dump()],
        },
        "trace": [],
    }
    review = review_run(state, {"int-c1": internal_doc}, retriever.document_catalog())
    assert review["citation_integrity_ok"] is True, json.dumps(review, ensure_ascii=False)


def test_verification_and_synthesis_work_end_to_end_with_pubmed_live_hit():
    def fake_http(url, timeout):
        if "esearch.fcgi" in url:
            return json.dumps({"esearchresult": {"idlist": ["40000002"]}}).encode("utf-8")
        return SAMPLE_EFETCH_XML

    searcher = PubMedLiveSearcher(timeout_seconds=3.0, http_get=fake_http)
    retriever = TwoSourcePublicRetriever(FakeLocalRetriever(docs_by_hit=[]), searcher, min_rerank_logit=0.0)
    internal_doc = _make_byt_doc(doc_id="INT-1", chunk_id="int-c1")
    internal_doc.metadata["warehouse"] = "internal"
    internal_doc.metadata["source"] = "rhm1"
    internal_ev = evidence_bundle([internal_doc], "I", "internal")[0]
    draft = Draft(
        status="draft",
        claims=[DraftClaim(claim_id="c1", text="Silver diamine fluoride 38% arrests coronal caries.", citations=[citation_of(internal_ev)])],
    )
    quote = "Pooled clinical trial data show 38% silver diamine fluoride effectively arrests coronal caries."

    def fake_llm(payload):
        return {
            "draft_support": "supported",
            "public_support": "supported",
            "public_evidence_ids": ["P1"],
            "public_quotes": [{"evidence_id": "P1", "text": quote}],
            "reason": "Khớp với systematic review PubMed.",
        }

    class FakeLLM:
        def invoke(self, _messages):
            return SimpleNamespace(content=json.dumps(fake_llm(None)))

        def with_structured_output(self, schema):
            class Runner:
                def invoke(self, _messages):
                    return schema.model_validate(fake_llm(None))

            return Runner()

    class FakeNLI:
        identity = {"model": "fake-nli"}
        threshold = 0.85

        def assess(self, claim, evidence):
            return aggregate_predictions([
                {
                    "evidence_id": ev.evidence_id,
                    "truncated": False,
                    "scores": {"entailment": 0.95, "contradiction": 0.01, "neutral": 0.04},
                }
                for ev in evidence
            ])

    verifier = VerificationAgent(FakeLLM(), retriever, entailment=FakeNLI())
    verification = verifier.run(
        "Is silver diamine fluoride effective for arresting coronal caries?",
        draft,
        [internal_ev],
    )
    check = verification["checks"][0]
    assert check["status"] == "supported", check
    assert check["public_evidence"][0]["metadata"]["source"] == "pubmed"
    audited = check.get("public_quote_checks", [])
    assert audited and any(quote in (q.get("quote") or "") for q in audited), json.dumps(check, ensure_ascii=False)

    state = {
        "question": "Is silver diamine fluoride effective for arresting coronal caries?",
        "status": verification["status"],
        "internal_evidence": [internal_ev.model_dump()],
        "draft": draft.model_dump(),
        "verification": verification,
        "trace": [{"step": "a3_verify", "status": verification["status"], "milliseconds": 5.0}],
    }
    state["review"] = review_run(state, {"int-c1": internal_doc}, retriever.document_catalog())
    assert state["review"]["citation_integrity_ok"] is True, json.dumps(state["review"], ensure_ascii=False)
    assert state["review"]["audited_quote_count"] >= 1
    answer = SynthesisAgent().run(state)
    assert answer["status"] == "answered", answer
    assert any("pubmed.ncbi.nlm.nih.gov/40000002" in (s.get("url") or "") for s in answer["sources"]), answer


def test_two_source_retriever_caches_pubmed_queries_and_respects_source_exclusions():
    calls = []

    def fake_http(url, timeout):
        calls.append(url)
        if "esearch.fcgi" in url:
            return json.dumps({"esearchresult": {"idlist": ["40000002"]}}).encode("utf-8")
        return SAMPLE_EFETCH_XML

    translator = SimpleNamespace(
        translator=SimpleNamespace(
            translate=lambda text, src, tgt: "silver diamine fluoride caries" if (src, tgt) == ("vi", "en") else text
        )
    )
    searcher = PubMedLiveSearcher(timeout_seconds=3.0, query_translator=translator, http_get=fake_http)
    byt_doc = _make_byt_doc(score=2.5)
    local = FakeLocalRetriever(docs_by_hit=[byt_doc], stored_docs=[byt_doc])
    retriever = TwoSourcePublicRetriever(local, searcher, min_rerank_logit=0.0)

    # Nếu loại trừ PubMed và BYT không đạt / bị loại thì không gọi HTTP
    hits_no_pubmed, _ = retrieve_public_evidence(
        retriever, "silver diamine fluoride", "SDF arrests caries", sources=("byt", "pubmed")
    )
    assert hits_no_pubmed == [] and calls == []

    # Nếu loại trừ BYT -> phải gọi PubMed (qua translator vi->en) và cache lại ở lần gọi lặp tiếp theo
    hits1, _ = retrieve_public_evidence(
        retriever, "bạc diamine fluoride chặn sâu răng", "SDF 38% ngừng sâu ngà", sources=("byt",)
    )
    assert len(hits1) == 2 and hits1[0].metadata["pmid"] == "40000002"
    assert "silver" in calls[0] and "fluoride" in calls[0]
    first_call_count = len(calls)
    assert first_call_count == 3

    hits2, _ = retrieve_public_evidence(
        retriever, "bạc diamine fluoride chặn sâu răng", "Claim thứ hai dùng lại query", sources=("byt",)
    )
    assert len(hits2) == 2 and len(calls) == first_call_count


def test_bilingual_translator_preserves_medical_acronym_when_dropped_by_nllb():
    class FakeBilingual:
        def __init__(self):
            self.translator = SimpleNamespace(
                translate=lambda text, src, tgt: "Prevalence of hypomineralised teeth in children"
            )

        def protect_terms(self, text):
            return text, []

        def __call__(self, text):
            return {
                "queries": [{"text": text, "language": "vi"}],
                "error": "ValueError: Bản dịch truy vấn làm mất mã viết tắt",
            }

    searcher = PubMedLiveSearcher(query_translator=FakeBilingual(), http_get=lambda _u, _t: b"{}")
    english = searcher.to_english_query("Tỉ lệ hiện mắc răng kém khoáng hóa MIH ở trẻ em?")
    assert "MIH" in english and "hypomineralised" in english


def test_slow_translator_does_not_exhaust_pubmed_http_timeout():
    import time

    def slow_translator(_q):
        time.sleep(0.25)
        return "molar incisor hypomineralisation"

    recorded_timeouts = []

    def fake_http(url, timeout):
        recorded_timeouts.append(timeout)
        if "esearch.fcgi" in url:
            return json.dumps({"esearchresult": {"idlist": ["40000001", "40000002", "40000003"]}}).encode("utf-8")
        return SAMPLE_EFETCH_XML

    searcher = PubMedLiveSearcher(timeout_seconds=0.2, query_translator=slow_translator, http_get=fake_http)
    articles = searcher.search_articles("Câu hỏi tiếng Việt cần dịch chậm")
    assert len(articles) == 2
    assert recorded_timeouts and recorded_timeouts[0] > 0.15


def test_two_source_retriever_delegates_nested_documents_and_reranks_priority():
    byt_doc = _make_byt_doc()
    inner = SimpleNamespace(documents=[byt_doc], dense_retriever=SimpleNamespace(_disk_index=SimpleNamespace(encoder="ok")))
    fake_reranker = SimpleNamespace(score=lambda _q, docs: [2.0 for _ in docs])
    wrapper = SimpleNamespace(
        retriever=inner,
        reranker=fake_reranker,
        retrieve=lambda _q, top_k=2: [],
        retrieve_excluding=lambda _q, top_k=2, **_kw: [],
        rank_candidates=lambda _q, docs, top_k=2: docs[:top_k],
    )
    retriever = TwoSourcePublicRetriever(wrapper, PubMedLiveSearcher(http_get=lambda _u, _t: b"{}"))
    assert [doc.id for doc in retriever.documents] == [byt_doc.id]
    assert byt_doc.id in retriever.document_catalog()

    old_article = article_to_documents(
        PubMedArticle("1", "Caries study", "Standard longitudinal study on coronal caries treatment outcomes.", publication_year=2008, publication_types=("Journal Article",))
    )[0]
    guideline = article_to_documents(
        PubMedArticle("2", "Caries guideline", "Evidence-based clinical practice guideline on coronal caries management.", publication_year=2025, publication_types=("Practice Guideline",))
    )[0]
    ranked = retriever.rank_candidates("coronal caries management", [old_article, guideline], top_k=2)
    assert [doc.metadata["pmid"] for doc in ranked] == ["2", "1"]


def test_two_source_retriever_deduplicates_chunks_per_pubmed_article():
    long_abs = " ".join(f"Sentence {i} discusses silver diamine fluoride clinical efficacy." for i in range(60))
    long_docs = article_to_documents(
        PubMedArticle("100", "Long review", long_abs, publication_year=2025, publication_types=("Systematic Review",)),
        max_words_per_chunk=120,
    )
    assert len(long_docs) >= 2
    other_doc = article_to_documents(
        PubMedArticle("200", "Second article", "Short focused abstract about dental caries outcomes.", publication_year=2024, publication_types=("Review",))
    )[0]
    fake_reranker = SimpleNamespace(score=lambda _q, docs: [2.0 for _ in docs])
    wrapper = SimpleNamespace(
        retriever=SimpleNamespace(documents=[]),
        reranker=fake_reranker,
        retrieve=lambda _q, top_k=2: [],
        rank_candidates=lambda _q, docs, top_k=2: docs[:top_k],
    )
    retriever = TwoSourcePublicRetriever(wrapper, PubMedLiveSearcher(http_get=lambda _u, _t: b"{}"))
    ranked = retriever.rank_candidates("silver diamine fluoride", [*long_docs, other_doc], top_k=2)
    assert [doc.metadata["pmid"] for doc in ranked] == ["100", "200"]


def test_load_runtime_wires_two_source_public_retriever(monkeypatch, tmp_path):
    from src.graph import runtime as runtime_mod

    disk_files = []
    for sub in ("internal", "public"):
        d = tmp_path / sub
        d.mkdir()
        for fn in ("manifest.json", "records.jsonl", "vectors.npy"):
            (d / fn).write_text("{}", encoding="utf-8")
        disk_files.append(d)

    fake_doc = _make_byt_doc()
    fake_ret = SimpleNamespace(
        retriever=SimpleNamespace(documents=[fake_doc], dense_retriever=SimpleNamespace(_disk_index=SimpleNamespace(encoder="enc"))),
        reranker=None,
        min_rerank_logit=None,
        query_expander=None,
        context_neighbors=0,
    )
    fake_pub = SimpleNamespace(
        retriever=SimpleNamespace(documents=[fake_doc], dense_retriever=SimpleNamespace(_disk_index=SimpleNamespace(encoder="enc"))),
        reranker=None,
        min_rerank_logit=None,
        query_expander=None,
        context_neighbors=0,
    )
    rets = iter([fake_ret, fake_pub])

    monkeypatch.setattr(runtime_mod, "LocalE5Embeddings", lambda: "enc")
    monkeypatch.setattr(runtime_mod, "LocalReranker", lambda: "rer")
    monkeypatch.setattr(runtime_mod, "LocalEntailment", lambda: "nli")
    monkeypatch.setattr(runtime_mod, "get_llm", lambda **kw: "llm")
    monkeypatch.setattr(runtime_mod.RerankedRetriever, "from_disk", lambda *a, **kw: next(rets))
    monkeypatch.setattr(runtime_mod, "create_knowledge_pipeline", lambda *a, **kw: "graph")

    rt = runtime_mod.load_runtime(
        {"internal": disk_files[0], "public": disk_files[1]},
        candidate_k=5,
        public_min_rerank_logit=0.0,
        pubmed_live={"enabled": True, "timeout_seconds": 3.5},
    )
    assert isinstance(rt.public, TwoSourcePublicRetriever)
    assert rt.public.min_rerank_logit == 0.0
    assert rt.public.pubmed_searcher.timeout_seconds == 3.5
    assert rt.public.documents[0].id == fake_doc.id


def test_clean_byt_corpus_contains_strictly_all_three_byt_documents():
    corpus_dir = Path("data/processed/public_byt_v1/corpus")
    if not (corpus_dir / "manifest.json").exists():
        pytest.skip("Kho public_byt_v1 chưa được dựng trên máy")
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sources"] == ["byt"]
    assert set(manifest["document_ids"]) == {"BYT-3108-2015", "BYT-3634-2025", "BYT-3635-2025"}
    assert set(manifest["source_counts"]) == {"byt"}
    assert manifest.get("compacted") is True
    assert manifest["total_chunks"] == sum(info["chunks"] for info in manifest["per_document"].values())
    assert manifest["total_chunks"] < 3000


def test_two_source_retriever_uses_local_reranker_rerank_contract():
    from src.rag.reranker import RetrievalQueryTooLong

    class FakeRealReranker:
        def rerank(self, query, documents, top_k=5):
            if len(query.split()) > 65:
                raise RetrievalQueryTooLong("too long")
            assert len({d.id for d in documents}) == len(documents)
            scored = []
            for d in documents:
                logit = 2.5 if d.metadata["pmid"] == "200" else -0.5
                scored.append(d.model_copy(deep=True, update={"score": logit}))
            return sorted(scored, key=lambda d: d.score, reverse=True)[:top_k]

    doc1 = article_to_documents(PubMedArticle("100", "First review", "Abstract about endodontics.", publication_year=2024, publication_types=("Review",)))[0]
    doc2 = article_to_documents(PubMedArticle("200", "Second systematic review", "Abstract about SDF arresting caries.", publication_year=2025, publication_types=("Systematic Review",)))[0]
    wrapper = SimpleNamespace(
        retriever=SimpleNamespace(documents=[]),
        reranker=FakeRealReranker(),
        retrieve=lambda _q, top_k=2: [],
        rank_candidates=lambda _q, docs, top_k=2: docs[:top_k],
    )
    retriever = TwoSourcePublicRetriever(wrapper, PubMedLiveSearcher(http_get=lambda _u, _t: b"{}"))
    long_query = "silver diamine fluoride " * 40
    ranked = retriever.rank_candidates(long_query, [doc1, doc2, doc1], top_k=2)
    assert [doc.metadata["pmid"] for doc in ranked] == ["200", "100"]
    assert ranked[0].metadata["semantic_rerank_logit"] == 2.5


def test_two_source_falls_back_to_pubmed_when_claim_only_hit_fails_question_rerank():
    def fake_http(url, timeout):
        if "esearch.fcgi" in url:
            return json.dumps({"esearchresult": {"idlist": ["40000002"]}}).encode("utf-8")
        return SAMPLE_EFETCH_XML

    byt_doc = _make_byt_doc(doc_id="BYT-3108-2015", chunk_id="byt-c1", score=0.4)

    class ClaimOnlyLocal:
        documents = [byt_doc]
        reranker = None
        min_rerank_logit = 0.0

        def retrieve(self, query, top_k=2):
            if "probiotic" in query.lower() and "bổ trợ" in query.lower():
                return []
            return [byt_doc.model_copy(deep=True, update={"score": 0.4})]

        def rank_candidates(self, query, candidates, top_k=2):
            # Khi chấm lại ứng viên BYT theo câu hỏi gốc (có probiotic), điểm rơi xuống âm < 0.0
            return [c.model_copy(deep=True, update={"score": -1.9}) for c in candidates][:top_k]

    searcher = PubMedLiveSearcher(timeout_seconds=3.0, http_get=fake_http)
    retriever = TwoSourcePublicRetriever(ClaimOnlyLocal(), searcher, min_rerank_logit=0.0)
    selected, trace = retrieve_public_evidence(
        retriever,
        "Probiotic bổ trợ trong điều trị viêm quanh implant",
        "Probiotic hỗ trợ điều trị viêm quanh implant.",
    )
    assert selected and selected[0].metadata["source"] == "pubmed"
    assert retriever.last_trace["pubmed_triggered"] is True
    assert trace["selection"] == "pubmed_live_fallback"


def test_two_source_strictly_rejects_low_relevance_pubmed_and_keeps_full_abstract():
    import urllib.parse
    seen_urls = []

    def fake_http(url, timeout):
        seen_urls.append(url)
        if "esearch.fcgi" in url:
            return json.dumps({"esearchresult": {"idlist": ["40000002"]}}).encode("utf-8")
        return SAMPLE_EFETCH_XML

    class LowScoringReranker:
        def score(self, query, docs):
            return [-0.5 for _ in docs]

    searcher = PubMedLiveSearcher(timeout_seconds=3.0, http_get=fake_http)
    wrapper = SimpleNamespace(retriever=SimpleNamespace(documents=[]), reranker=LowScoringReranker())
    retriever = TwoSourcePublicRetriever(wrapper, searcher, min_rerank_logit=0.4, pubmed_min_rerank_logit=0.0)
    assert retriever.search_pubmed("unrelated question", top_k=2) == []
    assert any("Animals" in urllib.parse.unquote(u) for u in seen_urls if "esearch.fcgi" in u)

    docs = searcher.search_documents("silver diamine fluoride")
    assert docs and "BACKGROUND:" in docs[0].metadata.get("full_abstract", "")


def test_is_excluded_article_filters_non_human_animals_but_keeps_human_canine_teeth():
    from src.rag.pubmed_live import is_excluded_article

    long_abs = " ".join(["clinical"] * 50)
    assert is_excluded_article(["Review"], "Periodontal disease in cats: back to basics", long_abs) is True
    assert is_excluded_article(["Journal Article"], "Equine temporomandibular joint disorders", long_abs) is True
    assert is_excluded_article(["Review"], "Management of impacted maxillary canine teeth in adolescents", long_abs) is False


def test_pubmed_live_retries_once_on_ncbi_429():
    import urllib.error

    attempts = {"count": 0}

    def fake_http(url, timeout):
        attempts["count"] += 1
        if "esearch.fcgi" in url and attempts["count"] == 1:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        if "esearch.fcgi" in url:
            return json.dumps({"esearchresult": {"idlist": ["40000002"]}}).encode("utf-8")
        return SAMPLE_EFETCH_XML

    searcher = PubMedLiveSearcher(timeout_seconds=5.0, http_get=fake_http)
    articles = searcher.search_articles("silver diamine fluoride")
    assert len(articles) == 2
    assert attempts["count"] >= 3
