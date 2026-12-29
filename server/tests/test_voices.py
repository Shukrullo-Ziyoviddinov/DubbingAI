import pytest
from app.services.voice_manager import cast, VOICE_PROFILES, VOICE_STYLES
from test_api import client


@pytest.mark.parametrize('provider, voice', [('navoiy','navoiy_female_young'), ('gemini','Kore')])
def test_new_take_keeps_script_and_invalidates_only_this_preview(client, provider, voice):
    import json
    import main
    import mongomock
    db = main.app.state.jobs = mongomock.MongoClient(tz_aware=True).dubbing.jobs
    uid = client.post('/api/jobs', json={'ttsProvider': provider}).json()['jobId']
    db.update_one({'jobId': uid}, {'$set': {'status': 'ready'}})
    root = main.app.state.store.path(uid)
    try:
        (root / 'translated').mkdir(exist_ok=True)
        (root / 'tts').mkdir(exist_ok=True)
        script = root / 'translated/dialogue_uz.json'
        segments = [dict(id=sid, text='Salom', annotatedText='[xursand]Salom[/xursand]',
                         voiceOverride=voice) for sid in ('a', 'b')]
        script.write_text(json.dumps(dict(segments=segments)))
        items = [dict(segmentId=sid, voice=voice, status='done',
                      cacheKey='cache', scriptText='Salom') for sid in ('a', 'b')]
        (root / 'tts/manifest.json').write_text(json.dumps(dict(segments=items)))
        url = f'/api/jobs/{uid}/dialogue'
        assert client.get(url).json()['segments'][0]['audioKey'] == 'cache'
        (root / 'sync/segments').mkdir(parents=True, exist_ok=True)
        (root / 'sync/segments/a.wav').write_bytes(b'RIFF')
        (root / 'sync/manifest.json').write_text(json.dumps(dict(segments=[
            dict(segmentId='a', sourceKey='cache'), dict(segmentId='b', sourceKey='stale')])))
        assert [s['synced'] for s in client.get(url).json()['segments']] == [True, False]
        assert client.get(f'/api/jobs/{uid}/sync/segments/a').content == b'RIFF'
        assert client.get(f'/api/jobs/{uid}/sync/segments/b').status_code == 404
        assert client.patch(url + '/a', json={'newTake': True}).json()['pendingTake']
        lines = client.get(url).json()['segments']
        assert lines[0]['pendingTake'] and lines[0]['audioKey'] is None
        assert not lines[1]['pendingTake'] and lines[1]['audioKey'] == 'cache'
        segments[0]['takeRevision'] = 1
        assert json.loads(script.read_text())['segments'] == segments
    finally:
        main.app.state.store.remove(uid)


def test_gender_and_age_casting():
    people = [
        dict(id='SPEAKER_01', gender='female', ageGroup='child', description='bright'),
        dict(id='SPEAKER_02', gender='female', ageGroup='senior', description='gentle'),
        dict(id='SPEAKER_03', gender='male', ageGroup='young', description='upbeat'),
        dict(id='SPEAKER_04', gender='male', ageGroup='senior', description='gravelly'),
    ]
    result = cast(people, {}, 'model')
    assert VOICE_PROFILES[result['SPEAKER_01']['voice']][0] == 'female'
    assert VOICE_PROFILES[result['SPEAKER_01']['voice']][1] == 'young'
    assert result['SPEAKER_01']['pitchShiftSemitones'] == 2.5
    assert VOICE_PROFILES[result['SPEAKER_02']['voice']] == ('female', 'senior', 'gentle')
    assert VOICE_PROFILES[result['SPEAKER_03']['voice']] == ('male', 'young', 'upbeat')
    assert VOICE_PROFILES[result['SPEAKER_04']['voice']] == ('male', 'senior', 'gravelly')


def test_distinct_stable_assignments():
    people=[dict(id='SPEAKER_01',description='warm delivery'),dict(id='SPEAKER_02',description='firm')]
    result=cast(people,{},'model')
    assert result['SPEAKER_01']['voice']=='Sulafat'
    assert result['SPEAKER_02']['voice']!=result['SPEAKER_01']['voice']
    changed={**result,'SPEAKER_01':{**result['SPEAKER_01'],'voice':'Puck','source':'manual'}}
    assert cast(people,changed,'new-model')==changed


def test_voice_exhaustion_is_explicit():
    with pytest.raises(ValueError):
        cast([dict(id=f'SPEAKER_{i}',description='') for i in range(len(VOICE_STYLES)+1)],{},'model')


def test_manual_change_and_revision(client):
    import mongomock
    import main
    db=main.app.state.jobs=mongomock.MongoClient(tz_aware=True).dubbing.jobs
    job=client.post('/api/jobs',json={}).json()
    uid=job['jobId']
    mapping=cast([dict(id='SPEAKER_01',description='warm'),dict(id='SPEAKER_02',description='firm')],{},'model')
    db.update_one({'jobId':uid},{'$set':{'status':'ready','voiceAssignments':mapping}})
    url='/api/jobs/'+uid+'/voices/SPEAKER_01'
    try:
        assert len(client.get('/api/voices').json()['voices'])==30
        assert client.patch(url,json={'voice':mapping['SPEAKER_02']['voice'],'revision':0}).status_code==409
        assert client.patch(url,json={'voice':'Puck','revision':0}).status_code==200
        assert client.patch(url,json={'voice':'Leda','revision':0}).status_code==409
        assert client.get('/api/jobs/'+uid).json()['voiceAssignments']['SPEAKER_01']['voice']=='Puck'
    finally:
        main.app.state.store.remove(uid)
