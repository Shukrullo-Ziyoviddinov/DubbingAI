"""Job-local reuse of exact inputs. Missing or invalid records are cache misses."""
import hashlib
import json


def fingerprint(*values):
    encoded = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def read_records(path):
    try:
        if path.is_file() and path.resolve() == path:
            data = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return {}


def rejected_takes(root, context):
    if not hasattr(context, '_rejected_keys'):
        records = read_records(root / 'tts/rejected.json')
        context._rejected_keys = {key: True for key, value in records.items() if value is True}
    return context._rejected_keys


def reject(root, context, key):
    keys = rejected_takes(root, context)
    keys[key] = True
    while len(keys) > 2048:
        del keys[next(iter(keys))]
    path = root / 'tts/rejected.json'
    tmp = path.with_suffix('.tmp')
    if tmp.resolve() != tmp:
        return
    try:
        tmp.write_text(json.dumps(keys), encoding='utf-8')
        tmp.replace(path)
    except OSError:
        # Caching is optional and must not block the selected take.
        pass
