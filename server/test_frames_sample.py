"""Local-only scene extraction on the existing consented sample timeline."""
import json
import subprocess
from types import SimpleNamespace
from app.core.config import ROOT,settings
from app.services.frame_extractor import extract_frames


if __name__=='__main__':
    root=ROOT/'temp/separation_sample'
    (root/'input').mkdir(exist_ok=True)
    video=root/'input/frame_sample.mp4'
    source=next((ROOT/'temp').glob('*.mp4'))
    subprocess.run([settings.ffmpeg_path,'-y','-v','error','-ss','30','-i',str(source),
                    '-t','30','-an','-c:v','libx264','-preset','fast',str(video)],check=True)
    context=SimpleNamespace(check_stop=lambda:None,report=lambda n:print('Progress',n,flush=True))
    print(json.dumps(extract_frames(video,context)))
