"""Install only pinned public data files. No access to credentials or job data."""
import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

REVISION = '1700405babad45ba4b669b597b96c28284289ffe'
BASE = f'https://huggingface.co/AlexAnoshka/wav2vec2-xls-r-uzbek-cv8/resolve/{REVISION}'
FILES = {
    'config.json': '3412b6613cd87f4a3cb247c80075439825206bcccab1014dcfe3aa842cda34eb',
    'vocab.json': '17ac4dd947b4706d68a88ae77236798de977e92c2ab98338e2b8dad538f3cce4',
    'preprocessor_config.json': '8f9f560daa144e525174a9ce159ac4d168e010006d6c3e46cad02cae72a6c5ad',
    'README.md': 'a26f0f5f287e7e527eeddf9659b8826f84fcd7419f68d3c732d86aa200e486e8',
    'model.safetensors': '38ec9d2c746fbd495c5a508da8461ce42f59b5140b0ff4f8939a6bbce1a507f9',
}


def digest(path):
    with path.open('rb') as reader:
        return hashlib.file_digest(reader, 'sha256').hexdigest()


def install(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = folder / name
        if path.is_file() and digest(path) == expected:
            print('OK', name)
            continue
        print('Downloading', name, flush=True)
        temp = path.with_suffix(path.suffix + '.part')
        with urlopen(f'{BASE}/{name}', timeout=120) as response, temp.open('wb') as out:
            copyfileobj(response, out, length=1024 * 1024)
        if digest(temp) != expected:
            raise RuntimeError(f'SHA-256 mismatch: {name}')
        temp.replace(path)


if __name__ == '__main__':
    install(Path(__file__).resolve().parent / 'ai_models/uzbek-ctc')
