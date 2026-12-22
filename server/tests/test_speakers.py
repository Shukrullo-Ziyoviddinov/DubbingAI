import pytest
from app.services.speaker_detection import Diarization,integrate


def test_stable_ids_and_uncertainty():
    registry,turns={},[]
    first=Diarization.model_validate(dict(voices=[dict(label='NEW_1',description='Low pitch')],turns=[
        dict(start=1,end=3,label='NEW_1',uncertain=False)]))
    integrate(first,registry,turns,0,10)
    second=Diarization.model_validate(dict(voices=[],turns=[
        dict(start=0,end=2,label='SPEAKER_01',uncertain=False),
        dict(start=1,end=3,label='UNKNOWN',uncertain=True)]))
    integrate(second,registry,turns,60,10)
    assert len(registry)==1 and turns[1]['speakerId']=='SPEAKER_01'
    assert turns[1]['start']==60 and turns[2]['speakerId'] is None


def test_invalid_model_result_is_not_saved():
    registry,turns={},[]
    result=Diarization.model_validate(dict(voices=[],turns=[
        dict(start=4,end=3,label='UNKNOWN',uncertain=False)]))
    with pytest.raises(ValueError):integrate(result,registry,turns,0,5)
    assert registry=={} and turns==[]
