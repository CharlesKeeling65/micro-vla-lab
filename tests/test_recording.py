"""Only invented offline frame records are used."""
import json
import pytest
from hardware.recording_audit import audit, example, rows


def test_clean_capture_and_anonymous_report():
    r=list(example())
    r[0]['private_note']='private-camera-alias'
    result=audit(r,50,15)
    text=json.dumps(result)
    assert not result['errors'] and result['episodes']==2 and result['success_labels']==1
    assert result['timing']['front_age']['p95_ms']==18
    assert result['timing']['camera_skew']['p50_ms']==4
    assert 'private-camera-alias' not in text and 'move red' not in text and 'demo-0' not in text


def test_diagnose_arrival_causality_and_split_leak():
    result=audit(example(True),50,15)
    assert result['flagged_records']==4
    assert result['sample_lines']==dict(front_unavailable=[3],wrist_stale=[5],wrist_backwards=[5],
          camera_skew=[5],invalid_six_vector=[10],session_in_multiple_splits=[12],episode_label_changed=[12])
    assert result['success_labels'] is None


def test_missing_and_nonfinite():
    stream=['{"a":0,"a":1}','null','{','{}']
    result=audit(rows(stream))
    assert result['flagged_records']==4
    assert audit([])['errors']=={'empty_file':1}
    x=list(example())
    x[0]['action'][1]=float('nan')
    x[1]['state'][3]=False
    x[2]['frame_id']=1
    x[3]['front_us']=x[2]['front_us']
    x[5]['joints']=x[5]['joints'][::-1]
    res=audit(x)
    assert res['errors']['invalid_six_vector']==2
    assert res['errors']['joint_order']==1 and res['errors']['frame_sequence']==2
    assert res['repeats']['front']==1
    with pytest.raises(ValueError):
        audit(x,-1)


def test_late_or_mixed_and_control_order():
    x=list(example())
    x[1]['state_arrived_us']=x[1]['state_us']-1
    x[3]['unit']='not_the_same_unit'
    x[4]['command_us']=0
    x[5]['wrist_us']=None
    result=audit(x)
    assert set(result['errors']) >= {'command_before_decision','state_clock','mixed_units',
                                     'control_clock','episode_label_changed','invalid_field'}
