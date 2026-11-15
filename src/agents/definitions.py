import re

def definition_subject(question):
    question = re.sub('\\s+', ' ', question).strip().rstrip('?!. ')
    match = re.fullmatch('(.{2,120}?)\\s+là\\s+gì', question, re.I)
    if not match:
        match = re.fullmatch('(?:thế nào là|định nghĩa)\\s+(.{2,120})', question, re.I)
    return match[1].strip() if match else None
