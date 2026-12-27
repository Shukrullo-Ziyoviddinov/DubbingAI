"""Install the pinned multilingual Whisper weights without accessing any movie or credential."""
import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

SHA256 = '9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794'
URL = f'https://openaipublic.azureedge.net/main/whisper/models/{SHA256}/small.pt'


def valid(path):
    if not path.is_file():
        return False
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() == SHA256


def install(path):
    if not valid(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.download')
        with urlopen(URL, timeout=120) as response, tmp.open('wb') as out:
            copyfileobj(response, out, length=1024 * 1024)
        if not valid(tmp):
            raise RuntimeError('Invalid SHA-256 for Whisper Small')
        tmp.replace(path)
    print('Verified', path.name)


if __name__ == '__main__':
    install(Path(__file__).resolve().parent / 'ai_models/whisper/small.pt')

