"""A1 tiếp nhận → kiểm tra kế hoạch → A2/A3 → A4 tổng hợp nếu được phép."""
import re
import time
from typing import TypedDict

from langgraph.graph import END,START,StateGraph

from src.data.a1_dataset import A1Input,validate_pair
from src.training.a1_evaluation import strict_json
from src.agents.synthesis import SynthesisAgent
from src.agents.question_context import prepare_routing_context

_COMPLETED_VISION_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:hãy\s+|vui\s+lòng\s+)?(?:đọc|xem|mô\s+tả|phân\s+tích|trích(?:\s+xuất)?|kiểm\s+tra)"
    r"(?:\s+(?:giúp\s+(?:tôi|mình|em)|lại))?"
    r"(?:\s+(?:nội\s+dung|chữ|thông\s+tin|hình|ảnh))?"
    r"(?:\s+(?:trong|từ|trên|của))?"
    r"(?:\s+(?:ảnh|hình(?:\s+ảnh)?|phiếu\s+khám|tài\s+liệu|sơ\s+đồ|đơn\s+thuốc|giấy\s+tờ))+"
    r"(?:\s+(?:này|đó|trên))?"
    r"(?:\s+(?:giúp\s+(?:tôi|mình|em)|xong))?"
    r"(?:\s*(?:,|;|\brồi\b|\bsau\s+đó\b|\bvà\b)\s*)+"
    r"|"
    r"(?:ảnh|hình(?:\s+ảnh)?|phiếu\s+khám|tài\s+liệu)\s+(?:này|đó)\s+"
    r"(?:có\s+(?:dấu\s+hiệu|biểu\s+hiện|bệnh|thông\s+tin|nội\s+dung)\s+gì|ghi\s+gì|nói\s+gì)"
    r"(?:\s*(?:,|;|\brồi\b|\bvà\b)\s*)+"
    r")",
    re.IGNORECASE,
)

_CAPABILITY_MISSING_HINTS = (
    "thành phần cần cho yêu cầu",
    "chưa khả dụng",
    "chưa có công cụ",
    "không có công cụ",
)

_CLINICAL_SAFETY_OR_SERVICE_RE = re.compile(
    r"(?:\bkê\s+(?:[^\n.?!]{0,20}\b)?(?:đơn|toa|thuốc)\b"
    r"|bán\s+thuốc|kháng\s+sinh|chỉ\s+định\s+(?:thuốc|liều)"
    r"|liều\s+(?:uống|dùng)|đặt\s+lịch|hẹn\s+lịch|hủy\s+lịch|đổi\s+lịch"
    r"|chi\s+phí|bảng\s+giá|giá\s+dịch\s+vụ|khuyến\s+mãi|bảo\s+hành"
    r"|chảy\s+máu\s+không\s+cầm|sốt\s+cao|khó\s+thở|sưng\s+mặt\s+lan\s+tỏa)",
    re.IGNORECASE,
)

_DECISION_SAFETY_HINTS = (
    "không thể kê đơn",
    "không kê đơn",
    "kê đơn thuốc",
    "chỉ định liều lượng",
    "cấp cứu",
    "đến cơ sở y tế ngay",
)

_V1_VISION_LEGACY_HINTS = (
    *_CAPABILITY_MISSING_HINTS,
    "chưa hỗ trợ chẩn đoán",
    "người phụ trách chuyên môn",
    "bổ sung ngữ cảnh",
    "trích phần chữ hay đánh giá",
    "đính kèm ảnh chi tiết",
    "phóng to ảnh",
    "chụp lại ảnh",
)

_KNOWLEDGE_FOLLOWUP_RE = re.compile(
    r"(?:nguyên\s+nhân|điều\s+trị|phòng\s+ngừa|chăm\s+sóc|xử\s+trí|giảm\s+đau"
    r"|giải\s+thích|chẩn\s+đoán|tẩy\s+trắng|nội\s+nha|chữa|cách\s+nào|làm\s+sao"
    r"|bao\s+lâu|nguy\s+hiểm|có\s+nên|hậu\s+quả|dấu\s+hiệu\s+răng\s+miệng\s+gì"
    r"|bệnh\s+lý)",
    re.IGNORECASE,
)


def _is_empty_nondental_vision(vision_state: dict | None) -> bool:
    """Return True when A5 returned structured non-dental 'other' with zero lesions and zero OCR."""
    imgs = (vision_state or {}).get("images") or []
    if not imgs:
        return False
    for img in imgs:
        findings = img.get("findings")
        if not isinstance(findings, dict):
            return False
        if findings.get("image_type") != "other":
            return False
        if findings.get("detected_pathologies") or (findings.get("extracted_text") or "").strip():
            return False
    return True


def _compact_vision_hint(vision_state: dict | None, max_chars: int = 120) -> str:
    """Build a short pathology/OCR hint for A2 retrieval without breaching BGE's 128-token cap."""
    imgs = (vision_state or {}).get("images") or []
    parts: list[str] = []
    for img in imgs:
        findings = img.get("findings") if isinstance(img.get("findings"), dict) else {}
        names = [p.get("name", "").strip() for p in (findings.get("detected_pathologies") or []) if p.get("name")]
        if names:
            parts.append(", ".join(names))
        elif (findings.get("extracted_text") or "").strip():
            parts.append(" ".join((findings.get("extracted_text") or "").split()))
    raw = " | ".join(p for p in parts if p) or " ".join(((vision_state or {}).get("message") or "").split())
    if len(raw) <= max_chars:
        return raw
    return raw[:max_chars].rsplit(" ", 1)[0].strip(" ,;:-")


def _strip_completed_vision_clause(message: str) -> str:
    """Remove already-completed 'read this image' lead-in before A1 Turn-2 re-plans for A2."""
    cleaned = _COMPLETED_VISION_PREFIX_RE.sub("", (message or "").strip()).strip(" ,;:-")
    if len(cleaned) >= 6:
        return cleaned[0].upper() + cleaned[1:]
    return (message or "").strip()


class AssistantState(TypedDict,total=False):
    input:dict
    context:dict
    status:str
    result_status:str
    message:str|None
    message_origin:str
    a1:dict
    decision:dict
    vision_initial_targets:list[str]
    knowledge_request:dict
    knowledge:dict
    final_answer:dict
    executed_targets:list[str]
    trace:list[dict]
    error:str
    a1_context:dict
    question_resolution:dict
    image_paths:dict
    vision:dict
    vision_done:bool


def create_assistant_pipeline(a1_client,knowledge_runner=None,knowledge_available=True,synthesis_agent=None,vision_runner=None):
    capabilities={"A2":knowledge_runner is not None and knowledge_available,"A5":vision_runner is not None,"lookup_clinic_service":False}

    def trace(state,step,status,started):
        return [*state.get("trace",[]),{"step":step,"status":status,"milliseconds":(time.perf_counter()-started)*1000}]

    def plan(state):
        start=time.perf_counter()
        context={}
        base={"executed_targets":state.get('executed_targets',[]) if state.get('vision_done') else [],"message":None,"trace":state.get('trace',[]) if state.get('vision_done') else [],"decision":{},"knowledge":{},"error":"",
              "a1":{},"context":{},"knowledge_request":{},"final_answer":{}}
        try:
            if state.get('vision_done') and state.get('decision',{}).get('targets') == ['A5']:
                return {**base,'status':'respond','context':state.get('context',{}),
                    'a1':state.get('a1',{}),'decision':state.get('decision',{}),
                    'message':state['vision']['message'],'message_origin':'a1_image_result',
                    'trace':trace(base,'a1_image_result','respond',start)}
            if state.get('vision_done') and _is_empty_nondental_vision(state.get('vision')):
                return {**base,'status':'respond','context':state.get('context',{}),
                    'a1':state.get('a1',{}),'decision':state.get('decision',{}),
                    'message':'Ảnh tải lên chưa đủ rõ hoặc không phải ảnh nha khoa/văn bản y khoa nhận diện được (không ghi nhận bệnh lý hay nội dung chữ rõ ràng). Bạn vui lòng chụp lại ảnh rõ nét hơn hoặc mô tả triệu chứng bằng chữ để hệ thống hỗ trợ chính xác.',
                    'message_origin':'a5_uncertainty_policy',
                    'trace':trace(base,'a5_uncertainty_policy','respond',start)}
            # Khả năng thuộc ứng dụng, không tin capabilities do caller truyền vào.
            data={**state["input"],"capabilities":capabilities.copy()}
            if state.get('vision_done'):
                data['attachments']=[]
                data['capabilities']['A5']=False
                cleaned_question=_strip_completed_vision_clause(data['message'])
                vision_text=(state.get('vision') or {}).get('message','').strip()
                data['message']=(
                    cleaned_question
                    + '\n\nThông tin tham khảo đã trích xuất (có thể có sai sót):\n'
                    + vision_text
                )
            context=A1Input.model_validate(data).model_dump()
            a1_context,resolution=prepare_routing_context(context)
            prediction=a1_client.plan(a1_context)
            if not isinstance(prediction,dict) or not isinstance(prediction.get("raw_output"),str):
                raise ValueError("A1 không trả raw output")
            return {**base,"context":context,"a1_context":a1_context,"question_resolution":resolution,
                    "a1":prediction,"status":"planned",
                    "trace":trace(base,"a1_plan","planned",start)}
        except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
            message=("Nội dung quá dài. Bạn rút gọn câu hỏi hoặc bắt đầu cuộc trò chuyện mới nhé."
                     if "A1_INPUT_TOO_LONG" in str(exc) else "Chưa xử lý được yêu cầu tiếp nhận. Bạn vui lòng thử lại sau.")
            return {**base,"context":context,"a1":{"diagnostics":getattr(exc,"diagnostics","")},
                    "status":"error","message":message,"message_origin":"application",
                    "error":type(exc).__name__+": "+str(exc),"trace":trace(base,"a1_plan","error",start)}

    def gate(state):
        start=time.perf_counter()
        try:
            if state["a1"].get("limit_reached"):
                raise ValueError("A1_OUTPUT_TRUNCATED: kế hoạch A1 chạm giới hạn token")
            raw_plan=strict_json(state["a1"]["raw_output"])
            bridge_reason=None
            readable_ids=[
                a["id"] for a in state["context"].get("attachments",[])
                if a.get("readable",True) and a["id"] in state.get("image_paths",{})
            ]
            if vision_runner is not None and not state.get("vision_done") and readable_ids and isinstance(raw_plan,dict):
                user_msg=(state["input"].get("message") or "").strip()
                dec_msg_low=(raw_plan.get("message") or "").lower()
                is_safety_or_service=(
                    bool(_CLINICAL_SAFETY_OR_SERVICE_RE.search(user_msg))
                    or any(h in dec_msg_low for h in _DECISION_SAFETY_HINTS)
                )
                if raw_plan.get("decision")=="route":
                    targets=list(raw_plan.get("targets") or [])
                    image_ids=list(raw_plan.get("image_ids") or [])
                    if image_ids and "A5" not in targets:
                        raw_plan={**raw_plan,"targets":["A5",*targets]}
                        bridge_reason="prepend_a5_for_image_ids"
                elif not is_safety_or_service and (
                    raw_plan.get("decision")=="clarify"
                    or (
                        raw_plan.get("decision")=="handoff"
                        and any(h in dec_msg_low for h in _V1_VISION_LEGACY_HINTS)
                    )
                ):
                    targets=(
                        ["A5","A2"]
                        if (knowledge_runner is not None and knowledge_available and _KNOWLEDGE_FOLLOWUP_RE.search(user_msg))
                        else ["A5"]
                    )
                    raw_plan={
                        "decision":"route",
                        "targets":targets,
                        "service_topics":[],
                        "image_ids":[readable_ids[0]],
                        "resolved_request":user_msg,
                        "message":None,
                    }
                    bridge_reason="turn1_vision_capability_bridge"
            _,decision=validate_pair(state["context"],raw_plan)
            if decision["decision"]=="route":
                if 'A5' in decision['targets'] and vision_runner is not None and not state.get('vision_done'):
                    if any(k not in state.get('image_paths',{}) for k in decision['image_ids']):
                        raise ValueError('Không tìm thấy ảnh đã tải lên')
                    next_trace=trace(state,'a1_vision_bridge',bridge_reason,start) if bridge_reason else state.get("trace",[])
                    return {'decision':decision,'vision_initial_targets':list(decision['targets']),
                            'status':'route_a5','trace':trace({"trace":next_trace},'a1_validate','accepted',start)}
                if decision["targets"]!=["A2"] or knowledge_runner is None:
                    raise ValueError("Runtime chỉ có nhánh A2; không thực thi một phần kế hoạch")
                model_context=state.get("a1_context",state["context"])
                if state.get('vision_done') and decision.get("resolved_request"):
                    # Keep the concise A1-resolved dental query so BGE reranker (128-token cap) never rejects long OCR text.
                    request={"question":decision["resolved_request"],"history":model_context["history"],
                             "routing_hint":decision["resolved_request"],
                             "original_question":state["context"]["message"],
                             "original_history":state["context"]["history"]}
                else:
                    request={"question":model_context["message"],"history":model_context["history"],
                             "routing_hint":decision["resolved_request"]}
                    if model_context!=state["context"]:
                        request["original_question"]=state["context"]["message"]
                        request["original_history"]=state["context"]["history"]
                return {"decision":decision,"knowledge_request":request,"status":"route_a2",
                        "trace":trace(state,"a1_validate","accepted",start)}
            if (
                state.get("vision_done")
                and decision["decision"] == "handoff"
                and "A2" in (state.get("vision_initial_targets") or [])
                and knowledge_runner is not None
                and capabilities["A2"]
                and not _CLINICAL_SAFETY_OR_SERVICE_RE.search(state["input"].get("message") or "")
                and not any(h in (decision.get("message") or "").lower() for h in _DECISION_SAFETY_HINTS)
                and any(h in (decision.get("message") or "").lower() for h in _V1_VISION_LEGACY_HINTS)
            ):
                # Turn-1 already approved ["A5", "A2"] and A5 already succeeded; Turn-2 only emitted
                # v1-legacy capability handoff because we disabled capabilities.A5 after extraction.
                model_context=state.get("a1_context",state["context"])
                clean_q=_strip_completed_vision_clause(state["input"]["message"])
                hint=_compact_vision_hint(state.get("vision"))
                recovered_q=f"{hint} — {clean_q}" if hint and hint.lower() not in clean_q.lower() else clean_q
                recovered_decision={
                    "decision":"route","targets":["A2"],"service_topics":[],"image_ids":[],
                    "resolved_request":recovered_q,"message":None,
                }
                request={"question":recovered_q,"history":model_context["history"],
                         "routing_hint":recovered_q,
                         "original_question":state["context"]["message"],
                         "original_history":state["context"]["history"]}
                return {"decision":recovered_decision,"knowledge_request":request,"status":"route_a2",
                        "trace":trace(state,"a1_validate","accepted",start)}
            message=decision["message"]
            origin="a1"
            if decision["decision"]=="handoff":
                message="Bạn vui lòng liên hệ trực tiếp người phụ trách phòng khám để được tiếp nhận yêu cầu."
                origin="application_policy"
            return {"decision":decision,"status":decision["decision"],"message":message,"message_origin":origin,
                    "trace":trace(state,"a1_validate","accepted",start)}
        except (ValueError,TypeError,KeyError) as exc:
            return {"status":"blocked","message":"Kế hoạch tiếp nhận chưa hợp lệ. Bạn vui lòng diễn đạt lại yêu cầu.",
                    "message_origin":"application","error":str(exc),
                    "trace":trace(state,"a1_validate","blocked",start)}

    def knowledge(state):
        start=time.perf_counter()
        try:
            result=knowledge_runner(state["knowledge_request"])
            if not isinstance(result,dict) or not isinstance(result.get("status"),str):
                raise ValueError("Luồng tri thức không trả trạng thái hợp lệ")
            return {"status":"error" if result["status"]=="error" else "knowledge_result",
                    "message":("Chưa hoàn tất xử lý kiến thức. Bạn vui lòng thử lại sau." if result["status"]=="error" else None),
                    "knowledge":result,"executed_targets":[*state.get('executed_targets',[]),"A2"],
                    "trace":[*state["trace"],*result.get("trace",[])]}
        except (ValueError,RuntimeError,OSError,KeyError,TypeError,IndexError) as exc:
            message=("Câu hỏi quá dài để tìm tài liệu. Bạn rút gọn câu hỏi nhé."
                     if "KNOWLEDGE_INPUT_TOO_LONG" in str(exc) else "Chưa hoàn tất xử lý kiến thức. Bạn vui lòng thử lại sau.")
            return {"status":"error","message":message,
                    "message_origin":"application","executed_targets":["A2"],"error":type(exc).__name__+": "+str(exc),
                    "trace":trace(state,"a2_runtime","error",start)}

    def synthesize(state):
        started=time.perf_counter()
        final=(synthesis_agent if synthesis_agent is not None else SynthesisAgent()).run(state["knowledge"])
        return {"final_answer":final,"message":final["message"],"result_status":final["status"],
                "message_origin":"a4_model" if final.get("model_used") else "a4_policy",
                "trace":trace(state,"a4_synthesize",final["status"],started)}

    graph=StateGraph(AssistantState)
    def vision(state):
        start=time.perf_counter()
        try:
            results=[vision_runner(state['image_paths'][key],state['input']['message']) for key in state['decision']['image_ids']]
            return dict(vision={'images':results,'message':'\n\n'.join(r['message'] for r in results)},vision_done=True,
                executed_targets=['A5'],status='image_extracted',trace=trace(state,'a5_extract','completed',start))
        except (ValueError,RuntimeError,OSError) as exc:
            return dict(status='error',message='Chưa đọc được ảnh. Bạn thử ảnh rõ hơn hoặc nhập nội dung bằng chữ.',error=str(exc),trace=trace(state,'a5_extract','error',start))
    graph.add_node('a5_extract',vision)
    graph.add_node("a1_plan",plan)
    graph.add_node("a1_validate",gate)
    graph.add_node("a2_a3",knowledge)
    graph.add_node("a4_synthesize",synthesize)
    graph.add_edge(START,"a1_plan")
    graph.add_conditional_edges("a1_plan",lambda s:"a1_validate" if s["status"]=="planned" else END)
    graph.add_conditional_edges("a1_validate",lambda s:'a5_extract' if s['status']=='route_a5' else ("a2_a3" if s["status"]=="route_a2" else END))
    graph.add_conditional_edges('a5_extract',lambda s:'a1_plan' if s['status']=='image_extracted' else END)
    graph.add_conditional_edges("a2_a3",lambda s:"a4_synthesize" if s["status"]=="knowledge_result" else END)
    graph.add_edge("a4_synthesize",END)
    return graph.compile()
