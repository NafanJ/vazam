from consumer_eval import metrics, validate_manifest
import pytest

def test_same_actor_wrong_character_does_not_pass_joint_precision():
    rows=[{'expected_character':1,'actor_correct':True,'character_correct':False,'level':'confident','seconds':1}]
    report=metrics(rows,[1])
    assert report['actor_top1']==1
    assert report['character_top1']==0
    assert report['strong_precision']==0
    assert not report['passed']

def test_empty_benchmark_cannot_pass():
    report=metrics([],[])
    assert not report['passed']
    assert report['strong_precision'] is None

def test_duplicate_reference_and_heldout_audio_rejected(tmp_path):
    (tmp_path/'one.wav').write_bytes(b'identical reference audio')
    (tmp_path/'two.wav').write_bytes(b'identical reference audio')
    with pytest.raises(ValueError,match='Duplicate audio'):
        validate_manifest({'clips':[{'path':'one.wav','split':'reference'},{'path':'two.wav','split':'heldout'}]},tmp_path)
