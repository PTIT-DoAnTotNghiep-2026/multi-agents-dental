"""A2 retrieves three internal chunks and answers; A3 has no approval gate."""
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.protocols.evidence import evidence_bundle
from src.agents.internal import InternalAnswerAgent, PROTOCOL


class InternalState(TypedDict, total=False):
    question: str
    retrieval_query: str
    conversation: dict
    status: str
    workflow: str
    internal_evidence: list[dict]
    internal_retrieval: dict
    a2_answer: dict
    supplementation: dict
    trace: list[dict]
    model_calls: list[dict]
    error: str


def create_internal_answer_pipeline(retriever, llm, supplement_agent=None, evidence_selector=None, message_builder=None,
                                    protocol=PROTOCOL):
    agent = InternalAnswerAgent(llm, evidence_selector=evidence_selector, message_builder=message_builder, protocol=protocol)

    def retrieve(state):
        started = time.perf_counter()
        evidence = evidence_bundle(retriever.retrieve(state.get("retrieval_query", state["question"]), top_k=3), "I", "internal")
        if len(evidence) > 3:
            raise ValueError("Retriever A2 trả quá 3 đoạn")
        return dict(status="retrieved", workflow=protocol,
            internal_evidence=[e.model_dump() for e in evidence],
            internal_retrieval=getattr(retriever, "last_run", {}), a2_answer={},
            # Extension point for a future open-RAG A3, not a verifier result.
            supplementation={"status": "not_configured", "role": "add_information", "can_veto_a2": False},
            trace=[*state.get("trace", []), dict(step="a2_retrieve", status="retrieved", milliseconds=(time.perf_counter()-started)*1000)])

    def answer(state):
        from src.protocols.evidence import Evidence
        started = time.perf_counter()
        try:
            result = agent.run(state["question"], [Evidence.model_validate(e) for e in state["internal_evidence"]],
                               history=(state.get("conversation") or {}).get("history"))
            update = dict(a2_answer=result.model_dump(), status=result.status)
        except (ValueError, RuntimeError) as exc:
            update = dict(a2_answer={}, status="needs_review", error=str(exc))
        update["trace"] = [*state.get("trace", []), dict(step="a2_answer", status=update["status"], milliseconds=(time.perf_counter()-started)*1000)]
        update["model_calls"] = [*state.get("model_calls", []), dict(stage="a2_answer", calls=agent.last_trace)]
        return update

    graph = StateGraph(InternalState)
    graph.add_node("a2_retrieve", retrieve)
    graph.add_node("a2_answer", answer)
    graph.add_edge(START, "a2_retrieve")
    graph.add_edge("a2_retrieve", "a2_answer")
    if supplement_agent is not None:
        def supplement(state):
            start = time.perf_counter()
            a2 = state.get("a2_answer", {})
            draft = a2.get("supported_text")
            if protocol == PROTOCOL:
                result = supplement_agent.run(state.get("retrieval_query", state["question"]), a2.get("text", ""))
            else:
                result = supplement_agent.run(state["question"], draft or "",
                                              retrieval_query=state.get("retrieval_query"),
                                              missing_aspects=a2.get("missing_aspects", []))
            return {"supplementation": result, 'trace': [*state.get('trace', []),
                dict(step='a3_supplement', status=result['status'], milliseconds=(time.perf_counter()-start)*1000)]}
        graph.add_node("a3_supplement", supplement)
        graph.add_edge("a2_answer", "a3_supplement")
        graph.add_edge("a3_supplement", END)
    else:
        graph.add_edge("a2_answer", END)
    return graph.compile()
