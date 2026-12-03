"""Four text agents share Qwen3 on GPU; retrieval and NLI run on CPU."""
import json
from pathlib import Path

from src.core.a1_process import A1ProcessClient,ROOT
from src.graph.assistant_pipeline import create_assistant_pipeline


def select_retrieval_query(question,history,accepts,*,routing_hint=None,use_routing_hint=False):
    if not accepts(question):
        raise ValueError("KNOWLEDGE_INPUT_TOO_LONG: cần rút gọn câu hỏi để truy xuất")
    from src.agents.question_context import extract_dental_topic, is_contextual_followup, parse_request, resolve_followup_query
    if use_routing_hint and history and routing_hint:
        resolved = resolve_followup_query(question, routing_hint, history)
        if resolved and accepts(resolved):
            return resolved, "a1_resolved_request"
    if parse_request(question)[0] or (extract_dental_topic(question) and not is_contextual_followup(question, history)):
        return question, 'explicit_current_topic'
    previous=next((turn["content"] for turn in reversed(history) if turn["role"]=="user"),None)
    if previous and previous!=question:
        candidate=question+"\n"+previous
        if accepts(candidate):
            return candidate,"current_and_previous_user"
    return question,"current_user"


class LazyKnowledgeBackend:
    def __init__(self,index_dir,internal_index=None,public_index=None,candidate_k=10,loader=None,internal_only=False,use_routing_hint=False):
        from src.graph.runtime import index_paths,load_runtime
        self.paths=index_paths(index_dir,internal_index,public_index,internal_only=internal_only)
        self.candidate_k=candidate_k
        self.loader=loader or load_runtime
        self.use_routing_hint=bool(use_routing_hint)
        self.runtime=None
        self.catalogs=None
        self.progress_callback=None

    def __call__(self,request):
        self.warmup()
        def accepts(text):
            return ((self.runtime.reranker is None or len(self.runtime.reranker.tokenizer(text,add_special_tokens=False)["input_ids"])<=128)
                    and self.runtime.encoder.token_lengths(["query: "+text])[0]<=512)
        query,strategy=select_retrieval_query(
            request["question"],
            request["history"],
            accepts,
            routing_hint=request.get("routing_hint"),
            use_routing_hint=self.use_routing_hint,
        )
        effective_question = query if strategy == "a1_resolved_request" else request["question"]
        conversation={"history":request["history"]} if request["history"] else None
        initial={"question":effective_question,"conversation":conversation,
                 "question_resolved":strategy in ("a1_resolved_request", "explicit_current_topic"),
                 "retrieval_query":query,"trace":[],"model_calls":[]}
        if self.progress_callback is None:
            state=self.runtime.pipeline.invoke(initial)
        else:
            state=initial.copy()
            for event in self.runtime.pipeline.stream(initial,stream_mode="updates"):
                for node,update in event.items():
                    state.update(update)
                    self.progress_callback(node,update.get("status"))
        from src.graph.pipeline_review import review_run
        public_catalog = (
            self.runtime.public.document_catalog()
            if hasattr(self.runtime.public, "document_catalog")
            else self.catalogs[1]
        )
        state["review"] = review_run(state, self.catalogs[0], public_catalog)
        supplement = state.get('supplementation', {})
        if supplement.get('status') == 'added':
            from src.training.a3_v2_protocol import extract_public_citations
            items = {e['context_id']: e for e in supplement.get('evidence', [])}
            used = extract_public_citations(supplement.get('text',''))
            valid = bool(used)
            for key in used:
                item = items.get(key)
                original = public_catalog.get(item['id']) if item else None
                valid = valid and original is not None and item['content'] == original.content and item['title'] == original.title and {
                    k:v for k,v in item['metadata'].items() if k != 'retrieval'} == {
                    k:v for k,v in original.metadata.items() if k != 'retrieval'}
            supplement['citation_integrity_ok'] = bool(valid)
            if not valid:
                supplement.update(status='error',error='Nguồn A3 không khớp kết quả truy xuất')
        state["models"]=self.runtime.models
        state["indices"]=self.runtime.indices
        state["retrieval_context"]={
            "query":query,"strategy":strategy,"history_messages":len(request["history"]),
            "public_source":getattr(self.runtime.public, "last_trace", None),
        }
        if not state["review"]["citation_integrity_ok"]:
            state["status"]="needs_review"
        return state

    def warmup(self):
        if self.runtime is None:
            self.runtime=self.loader(self.paths,self.candidate_k,"huggingface")
            internal = self.runtime.internal
            int_catalog = (
                internal.document_catalog()
                if hasattr(internal, "document_catalog")
                else {doc.id: doc for doc in getattr(internal, "retriever", internal).documents}
            )
            pub = self.runtime.public
            if pub is None:
                pub_catalog = {}
            elif hasattr(pub, "document_catalog"):
                pub_catalog = pub.document_catalog()
            else:
                pub_catalog = {doc.id: doc for doc in pub.retriever.documents}
            self.catalogs = (int_catalog, pub_catalog)
        return self.runtime


def load_assistant(config_path):
    config=json.loads(Path(config_path).read_text(encoding="utf-8"))
    if {"text_models","knowledge"} <= set(config):
        bundle=AssistantBundle(config_path,config)
        return bundle.graph,config
    if set(config)!={"a1","knowledge"}:
        raise ValueError("Cấu hình assistant chỉ nhận a1 và knowledge")
    a1=config["a1"]
    client=A1ProcessClient(ROOT/a1["python"],ROOT/a1["run_dir"],
                           a1.get("timeout_seconds",180),a1.get("max_input_tokens",1536))
    knowledge=config["knowledge"]
    backend=LazyKnowledgeBackend(ROOT/knowledge["index_dir"],
        ROOT/knowledge["internal_index"] if knowledge.get("internal_index") else None,
        ROOT/knowledge["public_index"] if knowledge.get("public_index") else None,
        knowledge.get("candidate_k",10))
    return create_assistant_pipeline(client,backend),config


class AssistantBundle:
    def __init__(self,config_path,config=None):
        from src.core.shared_qwen import SharedQwenClient,AgentChatModel
        from src.agents.teammate_synthesis import TeammateSynthesisAgent
        from src.graph.runtime import load_runtime
        self.config=config or json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.on_progress=None
        if not {"text_models","knowledge"} <= set(self.config):
            raise ValueError("Web dùng cấu hình text_models và knowledge")
        self.client=SharedQwenClient(config_path)
        self.models={role:AgentChatModel(self.client,role) for role in ("A1","A2","A3","A4")}
        knowledge=self.config["knowledge"]
        spec_4b = self.config.get("a2_a3_4b", {}) if self.config.get("a2_a3_4b", {}).get("enabled") else {}
        a2_proto = spec_4b.get("a2_protocol") or self.config["text_models"].get("a2_protocol")
        a3_proto = spec_4b.get("a3_protocol") or self.config["text_models"].get("a3_protocol")
        if knowledge.get("workflow") == "internal_answer_v1" and a2_proto not in ("internal_answer_v1", "a2_thinking_v2"):
            raise ValueError("A2 cần model/prompt theo giao thức internal_answer_v1 hoặc a2_thinking_v2")
        def loader(paths,candidate_k,provider):
            if knowledge.get("workflow") == "internal_answer_v1":
                return load_runtime(paths, candidate_k, provider, draft_llm=self.models["A2"], workflow="internal_answer_v1",
                    supplementation_llm=self.models['A3'] if knowledge.get('a3_open_rag') else None, open_config=knowledge,
                    a2_protocol=a2_proto, a3_protocol=a3_proto)
            planner = None
            if knowledge.get('bilingual_queries'):
                from src.rag.bilingual_queries import BilingualQueries, NllbTranslator
                planner = BilingualQueries(NllbTranslator(ROOT/knowledge['query_translation_dir']))
            return load_runtime(paths,candidate_k,provider,draft_llm=self.models["A2"],
                verification_llm=self.models["A3"],prefer_model=True,verification_quote_selection=True,
                query_expander=planner,context_neighbors=knowledge.get('context_neighbors',0),
                internal_min_rerank_logit=knowledge.get('internal_min_rerank_logit'),
                draft_sentence_selection=self.config['text_models'].get('a2_protocol') == 'sentence_selection_v4',
                public_min_rerank_logit=knowledge.get('public_min_rerank_logit'),
                pubmed_live=knowledge.get('pubmed_live'))
        self.backend=LazyKnowledgeBackend(ROOT/knowledge["index_dir"],
            ROOT/knowledge["internal_index"],ROOT/knowledge["public_index"],
            knowledge.get("candidate_k",10),loader=loader,
            internal_only=knowledge.get("workflow") == "internal_answer_v1" and not knowledge.get('a3_open_rag'),
            use_routing_hint=bool(knowledge.get("use_a1_resolved_request", False)))
        self.backend.progress_callback=lambda node,status:self.on_progress(node,status) if self.on_progress else None
        if knowledge.get("workflow") == "internal_answer_v1":
            if knowledge.get('a3_open_rag'):
                from src.agents.supplement_synthesis import SupplementSynthesisAgent
                a4_proto = spec_4b.get("a4_protocol") or self.config.get("synthesis", {}).get("protocol") or "supplement_synthesis_v1"
                synthesis=SupplementSynthesisAgent(self.models['A4'], protocol=a4_proto)
            else:
                from src.agents.internal_answer_renderer import InternalAnswerRenderer
                synthesis=InternalAnswerRenderer()
        else:
            synthesis=TeammateSynthesisAgent(self.models["A4"],lambda:self.backend.warmup().entailment)
        self.graph=create_assistant_pipeline(self.client,self.backend,synthesis_agent=synthesis,
            vision_runner=self.analyze_image if self.config.get('vision',{}).get('enabled') else None)

    def warmup(self):
        self.client.ensure_started()
        self.backend.warmup()
        return self.client.identity

    def close(self):
        self.client.close()

    def analyze_image(self, path, question):
        from src.agents.local_vision import analyze_image
        return analyze_image(self.client, path, question)
