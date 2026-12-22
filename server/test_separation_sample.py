"""Explicit local smoke test using the user's supplied video."""
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
from app.core.config import ROOT, settings
from app.services.separation_service import separate


if __name__ == '__main__':
    source = next((ROOT/'temp').glob('*.mp4'))
    root = ROOT/'temp'/'separation_sample'
    for folder in ('input', 'audio/original', 'stems'):
        (root/folder).mkdir(parents=True, exist_ok=True)
    wav = root/'audio/original/part_000000.wav'
    subprocess.run([settings.ffmpeg_path, '-y', '-v', 'error', '-ss', '30', '-i', str(source),
                    '-t', '30', '-vn', '-ac', '2', '-ar', '44100', '-c:a', 'pcm_f32le', str(wav)], check=True)
    context = SimpleNamespace(results={'extracting_audio': {'output': {'parts': [{'file': wav.name}]}}},
                              check_stop=lambda: None, report=lambda n: print('Progress', n, flush=True))
    result = separate(root/'input/video.mp4', context)
    (root/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result)
