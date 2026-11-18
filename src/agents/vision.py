"""Experimental image findings; separate from the source-verified text answer."""
import json
import re
from typing import Literal
from src.protocols.evidence import StrictModel
from src.protocols.json_output import parse_json


class Pathology(StrictModel):
    name: str
    location: str
    severity: Literal['mild', 'moderate', 'severe']
    visual_evidence: str


class VisionFindings(StrictModel):
    image_type: Literal['clinical_photo', 'panoramic_xray', 'periapical_xray', 'anatomical_diagram', 'other']
    anatomical_regions: list[str]
    teeth_involved: list[str]
    detected_pathologies: list[Pathology]
    preliminary_impression: str
    clinical_urgency: Literal['low', 'medium', 'high'] | None = None
    extracted_text: str = ''


PROMPT = """Đọc nội dung hình ảnh nha khoa và chuyển thành văn bản, trả DUY NHẤT một JSON theo schema.
Nếu có chữ, bảng hoặc sơ đồ, chép lại nội dung đọc được vào extracted_text. Phần không rõ phải ghi rõ, không đoán số liệu.
Chỉ mô tả đặc điểm quan sát được. Không suy ra từ tên tệp, không kê thuốc hoặc quyết định điều trị.
Nếu ảnh không rõ hoặc không phải ảnh nha khoa, ghi rõ hạn chế; không bịa tổn thương.
Schema:
""" + json.dumps(VisionFindings.model_json_schema(), ensure_ascii=False)


def _format_clinical_findings(findings: VisionFindings) -> str:
    parts = []
    if findings.extracted_text and findings.extracted_text.strip():
        parts.append(findings.extracted_text.strip())
    if findings.preliminary_impression and findings.preliminary_impression.strip():
        parts.append(f"Ghi nhận hình ảnh: {findings.preliminary_impression.strip()}")
    if findings.detected_pathologies:
        pathology_lines = []
        for p in findings.detected_pathologies:
            line = f"- {p.name} ({p.location}, mức độ: {p.severity}): {p.visual_evidence}"
            pathology_lines.append(line)
        parts.append("Các đặc điểm quan sát được:\n" + "\n".join(pathology_lines))
    if findings.teeth_involved:
        parts.append(f"Vị trí răng liên quan: {', '.join(findings.teeth_involved)}")
    return "\n\n".join(parts)


def _extract_document_text(client, path: str, question: str):
    prompt = "Chép lại toàn bộ văn bản trong bức ảnh này (tiêu đề, tên bệnh nhân, tên thuốc, liều lượng, chữ ký...):"
    fallback = client.generate('A5', image_path=str(path), variant='base', prompt=prompt, max_new_tokens=1024)
    raw = fallback.get('raw_output', '').strip()

    text = ""
    data = {}
    try:
        data = parse_json(raw)
        if isinstance(data, dict):
            text = str(
                data.get('extracted_text')
                or data.get('text')
                or data.get('content')
                or data.get('result')
                or ''
            ).strip()
            if not text and len(data) == 1:
                text = str(list(data.values())[0]).strip()
    except Exception:
        data = {}

    if not text:
        cleaned = re.sub(r'^```(?:json|markdown|text)?\s*', '', raw, flags=re.I)
        cleaned = re.sub(r'\s*```$', '', cleaned).strip()
        cleaned = re.sub(r'^(?:certainly!|here is|dưới đây là).*?:\s*(?:---\s*)?', '', cleaned, flags=re.I | re.S).strip()
        if cleaned:
            text = cleaned

    if not text:
        limitations = data.get('limitations') if isinstance(data, dict) else ''
        raise ValueError('Không đọc được chữ trong ảnh: ' + str(limitations or 'hình ảnh không có văn bản rõ ràng'))

    return text, fallback, data


def analyze_image(client, path, question):
    q_lower = question.lower()
    ocr_keywords = ('chữ', 'đọc', 'ocr', 'văn bản', 'đơn thuốc', 'phiếu', 'kết quả', 'trích xuất', 'tài liệu', 'chép lại', 'nội dung chữ')
    is_ocr_request = any(k in q_lower for k in ocr_keywords)

    if is_ocr_request:
        text, fallback, data = _extract_document_text(client, path, question)
        return dict(
            findings=data or {'extracted_text': text},
            model_call=fallback,
            verification_status='image_text_only',
            message=text
        )

    response = client.generate('A5', image_path=str(path), prompt=PROMPT + '\nYêu cầu kèm ảnh: ' + question)
    if response.get('limit_reached'):
        raise ValueError('A5_OUTPUT_TRUNCATED: chưa đọc xong ảnh')
    try:
        findings = VisionFindings.model_validate(parse_json(response['raw_output']))
    except (ValueError, TypeError):
        findings = None

    if findings is not None and (findings.extracted_text.strip() or findings.preliminary_impression.strip() or findings.detected_pathologies):
        msg = _format_clinical_findings(findings)
        return {
            'findings': findings.model_dump(),
            'model_call': response,
            'verification_status': 'image_observations_only',
            'message': msg
        }

    text, fallback, data = _extract_document_text(client, path, question)
    return dict(
        findings=data or {'extracted_text': text},
        model_call=fallback,
        adapter_attempt=response,
        fallback_reason='Clinical adapter did not extract findings; used base VLM for document text extraction.',
        verification_status='image_text_only',
        message=text
    )

