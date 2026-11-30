import json
import mido
import pytest
from rb3charts.training.farm import collect_jamendo, license_allowed, parse_cc_license, read_ledger
from rb3charts.training.midi_lanes import map_to_lanes, midi_to_tokens
from rb3charts.chart_tokens import decode_chart
from rb3charts.model import TempoMap


@pytest.mark.parametrize("value,ok", [
    ("https://creativecommons.org/licenses/by/4.0/", True),
    ("https://creativecommons.org/licenses/by-sa/3.0/", True),
    ("https://creativecommons.org/publicdomain/zero/1.0/", True),
    ("https://creativecommons.org/licenses/by-nc/4.0/", False),
    ("https://creativecommons.org/licenses/by-nd/4.0/", False),
    ("https://creativecommons.org/licenses/by-nc-sa/4.0/", False),
    ("all rights reserved", False), ("", False), (None, False)])
def test_license_gate(value, ok):
    assert license_allowed(value) is ok


def test_collect_filters_licenses_and_never_redownloads(tmp_path):
    tracks = {"results": [
        {"id": 1, "name": "a", "artist_name": "x", "artist_id": 9, "audiodownload_allowed": True,
         "audiodownload": "u1", "license_ccurl": "https://creativecommons.org/licenses/by/4.0/"},
        {"id": 2, "name": "b", "artist_name": "y", "artist_id": 8, "audiodownload_allowed": True,
         "audiodownload": "u2", "license_ccurl": "https://creativecommons.org/licenses/by-nc/4.0/"},
        {"id": 3, "name": "c", "artist_name": "z", "artist_id": 7, "audiodownload_allowed": False,
         "audiodownload": "u3", "license_ccurl": "https://creativecommons.org/licenses/by/4.0/"}]}
    downloaded = []
    download = lambda url, path: (downloaded.append(url), path.write_bytes(b"audio"))
    rows = collect_jamendo("cid", tmp_path, lambda url: tracks, download, sleep=0)
    assert [r["id"] for r in rows] == ["jamendo:1"] and downloaded == ["u1"]
    assert collect_jamendo("cid", tmp_path, lambda url: tracks, download, sleep=0) == []
    assert read_ledger(tmp_path/"ledger.jsonl")[0]["license"] == "by"


def _midi(path, pitches):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    for i, pitch in enumerate(pitches):
        track.append(mido.Message("note_on", note=pitch, velocity=90, time=0 if i == 0 else 240))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    midi.tracks.append(track)
    midi.save(path)


def test_lane_mapping_is_transposition_invariant_and_deterministic(tmp_path):
    riff = [40, 43, 45, 47, 50, 47, 45, 43]*3
    _midi(tmp_path/"a.mid", riff)
    _midi(tmp_path/"b.mid", [p+7 for p in riff])
    a = midi_to_tokens(tmp_path/"a.mid", "bass")
    assert a == midi_to_tokens(tmp_path/"a.mid", "bass")
    assert a == midi_to_tokens(tmp_path/"b.mid", "bass")
    notes, instrument, _ = decode_chart(a, TempoMap([float(i) for i in range(40)]))
    assert instrument == "bass" and len(notes) == 24
    assert all(len(n.lanes) == 1 for n in notes) and len({n.lanes[0] for n in notes}) >= 4


def test_library_split_is_by_artist_and_sync_detects_shift(tmp_path):
    import numpy as np
    from rb3charts.training.library import read_pairs, split_for, sync_offset
    assert split_for("Some Band") == split_for(" some band ")
    csv_path = tmp_path/"pairs.csv"
    csv_path.write_text("audio,chart,artist,title,permission\na.mp3,a.mid,X,Y,\n", encoding="utf-8")
    try:
        read_pairs(csv_path)
        raise AssertionError("missing permission should fail")
    except ValueError:
        pass
    sr = 22050
    y = np.zeros(sr*40, "float32")
    times = np.arange(1.0, 38.0, 0.5)
    for t in times:
        y[int(t*sr):int(t*sr)+200] = 1.0
    shift, ratio = sync_offset(y, times)
    assert abs(shift) <= 0.02 and ratio > 1.05
    shift, _ = sync_offset(y, times-0.2)
    assert abs(shift-0.2) <= 0.02
