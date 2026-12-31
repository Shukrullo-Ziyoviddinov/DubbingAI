"""Local scene detection and bounded dialogue-aware image selection."""
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor, wait
from time import perf_counter
from uuid import uuid4

from app.core.config import settings


def difference_hash(frame):
    import cv2
    gray=cv2.cvtColor(cv2.resize(frame,(9,8)),cv2.COLOR_BGR2GRAY)
    result=0
    for value in (gray[:,1:]>gray[:,:-1]).flat:
        result=(result<<1)|int(value)
    return result


def candidates(scenes,segments,limit):
    chosen=[]
    for start,end in scenes:
        matches=[s for s in segments if s['start']<end and s['end']>start]
        if matches:
            # First and last utterance supply context while bounding images per shot.
            for seg in (matches[0],matches[-1]):
                timestamp=(max(start,seg['start'])+min(end,seg['end']))/2
                if not chosen or abs(chosen[-1]['time']-timestamp)>.1:
                    chosen.append(dict(time=timestamp,reason='dialogue',segmentIds=[seg['id']]))
        elif end>start:
            chosen.append(dict(time=(start+end)/2,reason='scene',segmentIds=[]))
    preferred=[c for c in chosen if c['reason']=='dialogue']
    others=[c for c in chosen if c['reason']=='scene']
    # Reserve the budget for dialogue, then spread remaining context evenly.
    selected=[]
    for group in (preferred,others):
        count=min(len(group),limit-len(selected))
        if count:
            selected.extend(group[min(len(group)-1,int(i*len(group)/count))] for i in range(count))
    return sorted(selected,key=lambda c:c['time']),len(chosen)


def _read_small_frames(capture):
    """One decoder reader, with at most two batches of small frames in RAM."""
    import cv2
    batch = []
    for _ in range(12):
        ok, frame = capture.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        batch.append(cv2.resize(frame, (320, max(1, round(height * 320 / width)))))
    return batch


def detect_scenes(path, check_stop=None, report=None) -> dict:
    import cv2
    from scenedetect import ContentDetector, FrameTimecode

    capture=cv2.VideoCapture(str(path))
    try:
        fps=capture.get(cv2.CAP_PROP_FPS)
        total=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not math.isfinite(fps) or fps<=0 or total<=0:
            raise ValueError('Video cannot be decoded')
        duration=total/fps
        detector=ContentDetector(threshold=settings.scene_threshold,min_scene_len=max(1,int(fps*.5)))
        cuts=[0]
        count=0
        with ThreadPoolExecutor(max_workers=1) as reader:
            pending = reader.submit(_read_small_frames, capture)
            while batch := pending.result():
                pending = reader.submit(_read_small_frames, capture)
                for small in batch:
                    if check_stop:
                        check_stop()
                    cuts.extend(c.frame_num for c in detector.process_frame(FrameTimecode(count,fps),small))
                    count+=1
                    if report and count%max(1,int(fps))==0:
                        report(min(69,int(70*count/total)))
        cuts.extend(c.frame_num for c in detector.post_process(FrameTimecode(count,fps)))
        if count < total-2:
            raise ValueError('Video decoding stopped early')
        cuts=sorted(set([c for c in cuts if 0<=c<count]+[count]))
        scenes=[(a/fps,b/fps) for a,b in zip(cuts,cuts[1:])]
        return {'count': count, 'fps': fps, 'duration': duration, 'scenes': scenes}
    finally:
        capture.release()


def precompute_scenes(path, root, stop=None):
    """Scan concurrently. On failure the foreground frame stage retries."""
    started = perf_counter()
    def check():
        if stop is not None and stop.is_set():
            raise InterruptedError()
    try:
        directory = root / 'frames'
        directory.mkdir(exist_ok=True)
        if directory.resolve() != directory or directory.is_junction():
            return
        target = directory / 'scenes.json'
        if target.is_file():
            return
        data = detect_scenes(path, check_stop=check)
        tmp = directory / f'scenes.{uuid4().hex}.tmp'
        tmp.write_text(json.dumps(data), encoding='utf-8')
        tmp.replace(target)
        return round(perf_counter() - started, 3)
    except Exception:
        return


def extract_frames(path,context):
    import cv2
    root=path.parent.parent
    directory=root/'frames'
    directory.mkdir(exist_ok=True)
    if directory.resolve()!=directory or directory.is_junction():
        raise ValueError('Invalid frame directory')
    transcript=json.loads((root/'transcripts/transcript.json').read_text(encoding='utf-8'))
    scenes_cache=directory/'scenes.json'
    scan = getattr(context, 'scene_future', None)
    while scan is not None and not wait([scan], timeout=.5).done:
        context.check_stop()
    scan_seconds = scan.result() if scan is not None else None
    context.check_stop()
    if scenes_cache.is_file():
        cached=json.loads(scenes_cache.read_text(encoding='utf-8'))
        count=int(cached['count'])
        fps=float(cached['fps'])
        duration=float(cached['duration'])
        scenes=[tuple(s) for s in cached['scenes']]
    else:
        computed=detect_scenes(path,check_stop=context.check_stop,report=context.report)
        count=computed['count']
        fps=computed['fps']
        duration=computed['duration']
        scenes=computed['scenes']
    capture=cv2.VideoCapture(str(path))
    output=directory/('images-'+uuid4().hex)
    output.mkdir()
    committed=False
    try:
        if not capture.isOpened():
            raise ValueError('Video cannot be decoded')
        selected,available=candidates(scenes,transcript['segments'],settings.max_analysis_frames)
        saved=[]
        next_frame = 0
        for index,item in enumerate(selected):
            context.check_stop()
            context.report(70+int(29*index/max(1,len(selected))))
            frame_number=min(count-1,round(item['time']*fps))
            # A seek decodes from a keyframe. For nearby timestamps continue
            # decoding in order, without copying skipped frames to Python.
            if 0 <= frame_number - next_frame <= fps * 2:
                for _ in range(frame_number - next_frame):
                    if not capture.grab():
                        raise ValueError('Candidate frame missing')
            else:
                capture.set(cv2.CAP_PROP_POS_FRAMES,frame_number)
            ok,frame=capture.read()
            next_frame = frame_number + 1
            if not ok:
                raise ValueError('Candidate frame missing')
            signature=difference_hash(frame)
            mean_color=[float(v) for v in cv2.mean(frame)[:3]]
            duplicate=next((s for s in saved if (signature^int(s['hash'],16)).bit_count()<=4
                            and sum(abs(a-b) for a,b in zip(mean_color,s['meanColor']))/3<12),None)
            if duplicate:
                duplicate['references'].append(item)
                continue
            height,width=frame.shape[:2]
            scale=min(1,settings.frame_max_dimension/max(height,width))
            frame=cv2.resize(frame,(max(1,round(width*scale)),max(1,round(height*scale))))
            quality=82
            while True:
                ok,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,quality])
                if not ok:
                    raise ValueError('JPEG encoding failed')
                if len(encoded)<=settings.frame_max_bytes:
                    break
                if quality>45:
                    quality-=10
                else:
                    frame=cv2.resize(frame,(max(1,frame.shape[1]*3//4),max(1,frame.shape[0]*3//4)))
            name=f'frame_{len(saved)+1:04d}.jpg'
            (output/name).write_bytes(encoded.tobytes())
            saved.append(dict(file=f'frames/{output.name}/{name}',time=round(frame_number/fps,3),
                width=frame.shape[1],height=frame.shape[0],bytes=len(encoded),
                hash=f'{signature:016x}',meanColor=mean_color,references=[item]))
        manifest=dict(frames=saved,sceneCount=len(scenes),scenes=[dict(start=a,end=b) for a,b in scenes],
            candidates=available,selected=len(selected),frameCount=len(saved),durationSeconds=duration,
            droppedByBudget=max(0,available-len(selected)),maxFrames=settings.max_analysis_frames,
            method='scenedetect-content-dhash',timing='OpenCV frame index / FPS; approximate for VFR')
        temporary=directory/'manifest.tmp'
        temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(directory/'manifest.json')
        committed=True
        return dict(file='frames/manifest.json',frameCount=len(saved),sceneCount=len(scenes),
                    candidates=available,droppedByBudget=manifest['droppedByBudget'],
                    backgroundScanSeconds=scan_seconds)
    finally:
        capture.release()
        if not committed:
            shutil.rmtree(output)
