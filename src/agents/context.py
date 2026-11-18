from copy import deepcopy
import re
import unicodedata
from src.agents.definitions import definition_subject

def plain(text):
    text = unicodedata.normalize('NFD', text.casefold().replace('đ', 'd'))
    return re.sub('\\s+', ' ', ''.join((c for c in text if not unicodedata.combining(c)))).strip().rstrip('?!. ')
ASPECTS = {
    'treatment': ('Điều trị {topic} như thế nào?', {'chua the nao', 'chua nhu the nao', 'dieu tri the nao', 'dieu tri ra sao', 'chua ra sao', 'dieu tri nhu nao', 'chua nhu nao'}),
    'cause': ('Nguyên nhân {topic} là gì?', {'nguyen nhan la gi', 'tai sao lai bi', 'vi sao bi'}),
    'symptoms': ('Triệu chứng {topic} là gì?', {'trieu chung la gi', 'bieu hien the nao', 'co bieu hien gi', 'trieu chung nhu nao', 'bieu hien nhu nao'}),
    'prevention': ('Phòng ngừa {topic} như thế nào?', {'phong ngua the nao', 'phong tranh the nao', 'ngan ngua ra sao', 'phong ngua nhu nao', 'phong tranh nhu nao'})
}

def short_aspect(question):
    value = plain(question)
    return next((key for key, (_, forms) in ASPECTS.items() if value in forms), None)

def parse_request(question):
    text = re.sub('\\s+', ' ', question).strip().rstrip('?!. ')
    for aspect, prefix in [
        ('treatment', '(?:cách\\s+)?(?:điều trị|chữa)'),
        ('cause', 'nguyên nhân(?:\\s+gây)?'),
        ('symptoms', '(?:triệu chứng|biểu hiện)(?:\\s+của)?'),
        ('prevention', '(?:cách\\s+)?(?:phòng ngừa|phòng tránh|ngăn ngừa)')
    ]:
        match = re.fullmatch(prefix + '\\s+(.{2,120}?)(?:\\s+(?:như thế nào|thế nào|ra sao|là gì|như nào|làm sao))?', text, re.I)
        if match:
            return (match[1].strip(), aspect)
    topic = definition_subject(question)
    if topic:
        return (topic, 'definition')
    return (None, None)

def normalize_question_aspect(text: str) -> str:
    cleaned = text.strip()
    # Normalize colloquial question endings into standard forms that A1 was trained on
    cleaned = re.sub(r'\bnhư nào\s*\??$', 'như thế nào?', cleaned, flags=re.I)
    cleaned = re.sub(r'\bra sao\s*\??$', 'như thế nào?', cleaned, flags=re.I)
    return cleaned

def compact_history(history):
    result = deepcopy(history)
    for turn in result:
        if turn['role'] != 'assistant':
            continue
        lines = turn['content'].splitlines()
        for i, line in enumerate(lines):
            if line.strip() not in ('Nguồn công khai:', 'Nguồn tham khảo:'):
                continue
            tail = [s for s in lines[i + 1:] if s.strip()]
            if tail and all((re.match('^\\[\\d+\\]\\s+', s) for s in tail)):
                content = '\n'.join(lines[:i]).strip()
                turn['content'] = re.sub('\\s*\\[\\d+(?:,\\s*\\d+)*\\]', '', content)
                break
    return result

def prepare_routing_context(context):
    projected = deepcopy(context)
    projected['history'] = compact_history(context['history'])
    normalized_message = normalize_question_aspect(context['message'])
    projected['message'] = normalized_message
    detail = {
        'original_question': context['message'],
        'resolved_question': normalized_message,
        'strategy': 'current_user',
        'bibliography_removed': projected['history'] != context['history']
    }
    aspect = short_aspect(context['message'])
    if aspect and (not context['attachments']):
        for turn in reversed(context['history']):
            if turn['role'] != 'user':
                continue
            topic, _ = parse_request(turn['content'])
            if topic:
                projected['message'] = ASPECTS[aspect][0].format(topic=topic)
                detail.update(resolved_question=projected['message'], strategy='previous_user_topic', source_user_question=turn['content'])
                break
            if not short_aspect(turn['content']):
                break
    return (projected, detail)
