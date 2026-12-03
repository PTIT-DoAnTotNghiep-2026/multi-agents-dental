"""A2 retrieves three internal chunks and answers; A3 has no approval gate."""
from concurrent.futures import ThreadPoolExecutor
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.contracts import evidence_bundle
from src.agents.internal_answer import InternalAnswerAgent, PROTOCOL


class InternalState(TypedDict, total=False):
    question: str
    retrieval_query: str
    question_resolved: bool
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


def create_internal_answer_pipeline(retriever, llm, supplement_agent=None, protocol=PROTOCOL, *, parallel_a3=False):
    agent = InternalAnswerAgent(llm, protocol=protocol)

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
        from src.agents.contracts import Evidence
        started = time.perf_counter()
        a2_history = None if (protocol == "a2_thinking_v2" and state.get("question_resolved")) else (state.get("conversation") or {}).get("history")
        try:
            result = agent.run(state["question"], [Evidence.model_validate(e) for e in state["internal_evidence"]],
                               history=a2_history)
            update = dict(a2_answer=result.model_dump(), status=result.status)
        except (ValueError, RuntimeError) as exc:
            update = dict(a2_answer={}, status="needs_review", error=str(exc))
        update["trace"] = [*state.get("trace", []), dict(step="a2_answer", status=update["status"], milliseconds=(time.perf_counter()-started)*1000)]
        update["model_calls"] = [*state.get("model_calls", []), dict(stage="a2_answer", calls=agent.last_trace)]
        return update

    graph = StateGraph(InternalState)
    graph.add_node("a2_retrieve", retrieve)
    graph.add_edge(START, "a2_retrieve")
    if supplement_agent is not None and parallel_a3:
        def answer_and_supplement_parallel(state):
            """Run A2 LLM generation and A3 supplementation concurrently (A3 v5 is independent of A2 draft;
            a2_retrieve already finished so shared encoder/reranker have zero thread contention).
            """
            a2_history = None if (protocol == "a2_thinking_v2" and state.get("question_resolved")) else (state.get("conversation") or {}).get("history")
            a3_query = state.get("retrieval_query", state["question"])
            pre_local = None
            if hasattr(supplement_agent, "retriever") and hasattr(supplement_agent.retriever, "search_local"):
                pre_local = supplement_agent.retriever.search_local(a3_query, top_k=3)

            def _run_a2():
                from src.agents.contracts import Evidence
                t0 = time.perf_counter()
                try:
                    res = agent.run(state["question"], [Evidence.model_validate(e) for e in state["internal_evidence"]],
                                    history=a2_history)
                    return dict(a2_answer=res.model_dump(), status=res.status), (time.perf_counter() - t0) * 1000
                except (ValueError, RuntimeError) as exc:
                    return dict(a2_answer={}, status="needs_review", error=str(exc)), (time.perf_counter() - t0) * 1000

            def _run_a3():
                t0 = time.perf_counter()
                if pre_local is not None:
                    res = supplement_agent.run(a3_query, "", pre_retrieved_local=pre_local)
                else:
                    res = supplement_agent.run(a3_query, "")
                return res, (time.perf_counter() - t0) * 1000

            t_par = time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_a2 = pool.submit(_run_a2)
                f_a3 = pool.submit(_run_a3)
                a2_upd, a2_ms = f_a2.result()
                a3_res, a3_ms = f_a3.result()
            wall_ms = (time.perf_counter() - t_par) * 1000
            a2_upd["supplementation"] = a3_res
            a2_upd["trace"] = [
                *state.get("trace", []),
                dict(step="a2_answer", status=a2_upd["status"], milliseconds=a2_ms, parallel=True),
                dict(step="a3_supplement", status=a3_res["status"], milliseconds=a3_ms, parallel=True, parallel_wall_ms=wall_ms),
            ]
            a2_upd["model_calls"] = [*state.get("model_calls", []), dict(stage="a2_answer", calls=agent.last_trace)]
            return a2_upd

        graph.add_node("a2_a3_parallel", answer_and_supplement_parallel)
        graph.add_edge("a2_retrieve", "a2_a3_parallel")
        graph.add_edge("a2_a3_parallel", END)
    else:
        graph.add_node("a2_answer", answer)
        graph.add_edge("a2_retrieve", "a2_answer")
        if supplement_agent is not None:
            def supplement(state):
                start = time.perf_counter()
                result = supplement_agent.run(state.get('retrieval_query', state['question']), state.get("a2_answer", {}).get("text", ""))
                return {"supplementation": result, 'trace': [*state.get('trace', []),
                    dict(step='a3_supplement', status=result['status'], milliseconds=(time.perf_counter()-start)*1000)]}
            graph.add_node("a3_supplement", supplement)
            graph.add_edge("a2_answer", "a3_supplement")
            graph.add_edge("a3_supplement", END)
        else:
            graph.add_edge("a2_answer", END)
    return graph.compile()
