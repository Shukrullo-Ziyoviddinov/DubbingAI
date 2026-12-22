import json
from types import SimpleNamespace
import subprocess
from app.core.config import settings
from app.services.frame_extractor import extract_frames,candidates


def test_budget():
    scenes=[(i,i+1) for i in range(100)]
    selected,total=candidates(scenes,[dict(id='a',start=70,end=71)],5)
    assert total==100 and len(selected)==5
    assert any('a' in item['segmentIds'] for item in selected)


def test_cuts_and_duplicates(tmp_path):
    (tmp_path/'input').mkdir()
    (tmp_path/'transcripts').mkdir()
    path=tmp_path/'input/video.mp4'
    subprocess.run([settings.ffmpeg_path,'-v','error','-f','lavfi','-i',
        'color=red:size=320x240:duration=2:rate=10','-f','lavfi','-i',
        'testsrc2=size=320x240:duration=2:rate=10','-filter_complex','[0:v][1:v]concat=n=2:v=1:a=0',
        '-c:v','mpeg4',str(path)],check=True)
    (tmp_path/'transcripts/transcript.json').write_text(json.dumps({'segments':[
        {'id':'a','start':.2,'end':1.5},{'id':'b','start':2.2,'end':3.5}]}))
    context=SimpleNamespace(check_stop=lambda:None,report=lambda n:None)
    result=extract_frames(path,context)
    manifest=json.loads((tmp_path/result['file']).read_text())
    assert result['sceneCount']>=2 and result['frameCount']>=1
    assert all(f['bytes']<=settings.frame_max_bytes and max(f['width'],f['height'])<=768 for f in manifest['frames'])
    assert all((tmp_path/f['file']).is_file() for f in manifest['frames'])
