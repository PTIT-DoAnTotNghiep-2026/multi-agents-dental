import json

def strict_json(text):

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Trùng khóa JSON: ' + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError('Hằng số không thuộc JSON: ' + value)
    return json.loads(text.strip(), object_pairs_hook=pairs, parse_constant=constant)

import json

def parse_json(text):
    text = text.strip()
    if text.startswith('```json\n') and text.endswith('```'):
        text = text[8:-3].strip()
    elif text.startswith('```\n') and text.endswith('```'):
        text = text[4:-3].strip()
    return json.loads(text)
