"""Research-only question plan, not an evidence sufficiency judge.

The v8 six-question pilot regressed with this writer prompt. Keep it opt-in;
do not enable it in production based on format tests alone.
"""
import re
from src.agents.internal import make_messages


def question_parts(question):
    parts = re.split(r';|\?\s+|\bvà\b|\bcòn\b', question, flags=re.I)
    meaningful = [p.strip(' ,?') for p in parts
                  if len(p.split()) >= 3 and re.search(r'gì|nào|sao|bao|cần|phải|không', p, re.I)]
    if len(meaningful) < 2:
        return [question.strip()]
    return list(dict.fromkeys(meaningful))[:4]


def planned_messages(question, evidence, history=None):
    messages = make_messages(question, evidence, history)
    parts = question_parts(question)
    plan = '\n'.join(f'{i}. {part}' for i,part in enumerate(parts,1))
    messages[0]['content'] += (
        '\nCách trả lời: kiểm tra lần lượt các ý trong câu hỏi; trả lời phần có căn cứ, '
        'không bỏ cả câu khi chỉ thiếu một phần. Nếu đủ thông tin, trả lời trực tiếp, không mở đầu bằng báo thiếu. '
        'Phân biệt mô tả đặc điểm/nguyên nhân với chỉ định, điều kiện hay cách xử trí; '
        'không suy ra quan hệ khác chỉ vì đoạn có cùng từ khóa. '
        'Mỗi ý được hỏi có một đoạn trả lời ngắn kèm nguồn; '
        'phần chưa có căn cứ ghi riêng "Thông tin còn thiếu:". '
        'Nếu không ý nào có căn cứ thì chỉ thông báo chưa đủ thông tin. '
        'Không in phần tự kiểm tra hay các bước suy luận.')
    # Generated only from the question; never fills slots using references/answers.
    messages[1]['content'] += '\n\nCác ý cần kiểm tra theo câu hỏi:\n' + plan
    return messages
