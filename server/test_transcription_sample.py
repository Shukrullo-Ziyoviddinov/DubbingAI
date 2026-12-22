"""Explicit real Gemini smoke test. Sends the existing 30-second dialogue sample."""
import json
from types import SimpleNamespace
from app.core.config import ROOT
from app.services.gemini_client import GeminiClient
from app.services.transcription import transcribe


if __name__ == '__main__':
    root=ROOT/'temp/separation_sample'
    client=GeminiClient(root)
    context=SimpleNamespace(doc={'sourceLanguage':'auto'},
        results={'separating_dialogue':{'output':{'parts':[{'dialogue':'part_000000_dialogue.wav'}]}}},
        generate=lambda workspace,model,payload,**usage:client.generate(model,payload,**usage),
        check_stop=lambda:None,report=lambda n:print('Progress',n,flush=True))
    try:
        print(json.dumps(transcribe(root/'input/video.mp4',context),ensure_ascii=True))
        print(json.dumps(client.summary()))
    finally:
        client.close()
