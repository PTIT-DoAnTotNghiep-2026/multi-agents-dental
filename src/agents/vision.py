"""Experimental image findings; separate from the source-verified text answer."""
import json
from typing import Literal
from pydantic import Field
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


def analyze_image(client, path, question):
    response = client.generate('A5', image_path=str(path), prompt=PROMPT + '\nYêu cầu kèm ảnh: ' + question)
    if response.get('limit_reached'):
        raise ValueError('A5_OUTPUT_TRUNCATED: chưa đọc xong ảnh')
    try:
        findings = VisionFindings.model_validate(parse_json(response['raw_output']))
    except (ValueError,TypeError):
        findings = None
    if findings is None or not findings.extracted_text.strip():
        # The supplied clinical adapter was not trained for OCR. Never feed its
        # disease labels into A1 as if they were text read from a document.
        fallback = client.generate('A5', image_path=str(path), variant='base', prompt=(
            'Read the image and extract the visible text requested by the user. '
            'Do not diagnose diseases. Do not invent words or measurements. '
            'Return ONLY JSON with extracted_text (string) and limitations (string). '
            'If the requested text is unreadable, leave extracted_text empty and explain in limitations. '
            'User request: '+question))
        if fallback.get('limit_reached'):
            raise ValueError('A5 chưa trích xuất xong nội dung ảnh')
        data=parse_json(fallback['raw_output'])
        text=str(data.get('extracted_text','')).strip()
        if not text:
            raise ValueError('Không đọc được chữ trong ảnh: '+str(data.get('limitations','')))
        return dict(findings=data, model_call=fallback, adapter_attempt=response,
            fallback_reason='Clinical adapter did not extract text; used base VLM for document text extraction.',
            verification_status='image_text_only',message=text)
    return {'findings': findings.model_dump(), 'model_call': response,
            'verification_status': 'image_observations_only',
            'message': findings.extracted_text}
