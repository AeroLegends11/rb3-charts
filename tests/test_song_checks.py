import copy
import gzip
import json
import struct

import numpy as np
import pytest

from rb3charts.song_checks import analyze, read_guitar_features, write_song_checks


def event(t, lane=0, end=None):
    return {'start':t,'end':t if end is None else end,'lanes':[lane], 'source_id':f'n{t}'}


def changing_features():
    features=np.full((240,8),-20.)
    for i in range(10,230,10):features[i:i+3]=0
    return features


def test_active_gap_and_hold_flagged_without_modifying_notes():
    notes=[event(0,end=8),event(11)]
    before=copy.deepcopy(notes)
    findings=analyze(notes,changing_features(),.05,12)
    assert any(f['kind']=='possible_missing_activity' and f['start']==0 and f['end']==11 for f in findings)
    assert notes==before
    assert findings[0]['source_ids']==['n0']


@pytest.mark.parametrize('level',[-90.,0.])
def test_silence_and_steady_sustain_not_treated_as_missing_attacks(level):
    assert analyze([event(0,end=12)],np.full((240,8),level),.05,12)==[]


def test_regular_attacks_do_not_trigger_gap_check():
    notes=[event(t) for t in np.arange(0,12,.5)]
    assert not any(f['kind']=='possible_missing_activity' for f in analyze(notes,changing_features(),.05,12))


def test_repeated_audio_with_changed_contour_flagged_but_uniform_shift_not():
    t=np.arange(80)*.05
    block=np.stack([-20+10*np.sin(t*(i+1)*1.7) for i in range(8)],axis=1)
    features=np.tile(block,(3,1))
    first=[event(.2+i*.4,i%3) for i in range(9)]
    same=[event(8+.2+i*.4,1+i%3) for i in range(9)]
    altered=[event(8+.2+i*.4,2-i%3) for i in range(9)]
    findings=analyze(first+altered,features,.05,12)
    assert any(f['kind']=='possible_pattern_inconsistency' and f['reference_start']==0 and f['start']==8 for f in findings)
    assert not any(f['kind']=='possible_pattern_inconsistency' for f in analyze(first+same,features,.05,12))


def test_mel_format_reader_and_unavailable_evidence(tmp_path):
    header=json.dumps({'format':'autochart-mel-tables','version':1,'recipe':'transcriber-mel-80',
                       'channels':['guitar'],'shapes':[[2,3]],'peak':0}).encode()
    # Rows encoded using signed differences modulo 65536, including a downward step.
    values=np.array([[256,256,65536-128],[512,65536-256,256]],dtype='<u2')
    raw=struct.pack('<I',len(header))+header+b'\0'*(len(header)%2)+values.tobytes()
    path=tmp_path/'mel-tables.bin';path.write_bytes(gzip.compress(raw))
    features,step=read_guitar_features(path)
    np.testing.assert_allclose(features,[[-79,-78],[-78,-79],[-78.5,-78]])
    assert step==512/22050
    result=write_song_checks(tmp_path,{'events':[]},10)
    assert result['status']=='unavailable' and not result['notes_changed']
    path.write_bytes(gzip.compress(raw[:-1]))
    with pytest.raises(ValueError,match='Truncated'):read_guitar_features(path)


def test_invalid_features_rejected():
    with pytest.raises(ValueError):analyze([],np.array([[0.],[float('nan')]]),.1,1)
