import pytest
from rb3charts.model import Note, TempoMap
from rb3charts.chart_tokens import encode_chart, decode_chart, VOCAB_SIZE
from rb3charts.compare import compare_to_reference, compare_systems

TEMPO = TempoMap([i*.5 for i in range(40)])


def test_token_round_trip_preserves_timing_lanes_and_sustains():
    notes = [Note(.5, .55, (0,)), Note(1.0, 1.0+.5*96/48, (2, 4)), Note(1.75, 1.8, (1,))]
    tokens = encode_chart(notes, TEMPO, "bass", "expert")
    assert max(tokens) < VOCAB_SIZE
    decoded, instrument, difficulty = decode_chart(tokens, TEMPO)
    assert (instrument, difficulty) == ("bass", "expert")
    assert [n.lanes for n in decoded] == [n.lanes for n in notes]
    assert [n.start for n in decoded] == pytest.approx([n.start for n in notes], abs=.01)
    assert decoded[1].end-decoded[1].start == pytest.approx(1.0, rel=.1)
    assert decoded[0].end-decoded[0].start < .1


def test_decode_rejects_malformed_streams():
    with pytest.raises(ValueError):
        decode_chart([5, 4, 7, 2], TEMPO)
    with pytest.raises(ValueError):
        decode_chart([1, 4, 7, 3, VOCAB_SIZE+5, 2], TEMPO)
    with pytest.raises(ValueError):
        decode_chart([1, 4, 7, 3, 60, 2], TEMPO)  # NOTE without POS


def test_compare_ranks_closer_system_first():
    reference = [Note(i*.5, i*.5+.1, (i % 3,)) for i in range(8)]
    good = [Note(n.start+.01, n.end, n.lanes) for n in reference]
    bad = [Note(n.start+.2, n.end, ((n.lanes[0]+2) % 5,)) for n in reference]
    result = compare_systems({"heuristic": bad, "model": good}, reference, TEMPO)
    assert result["ranking"] == ["model", "heuristic"]
    assert result["scores"]["model"]["lane_exact_on_matched"] == 1.0
    assert compare_to_reference(bad, reference, TEMPO)["onset_f1"] == 0.0


def test_compare_runs_reads_run_folders(tmp_path):
    import mido
    from rb3charts.compare import compare_runs

    def write(folder, lanes):
        (folder/"midi").mkdir(parents=True)
        midi = mido.MidiFile(ticks_per_beat=480)
        track = mido.MidiTrack([mido.MetaMessage("track_name", name="PART BASS", time=0)])
        for i, lane in enumerate(lanes):
            track.append(mido.Message("note_on", note=96+lane, velocity=100, time=0 if i == 0 else 240))
            track.append(mido.Message("note_off", note=96+lane, velocity=0, time=240))
        midi.tracks.append(track)
        midi.save(folder/"midi"/"notes.mid")

    write(tmp_path/"a", [0, 1, 2, 3])
    write(tmp_path/"b", [0, 1, 2, 4])
    result = compare_runs(tmp_path/"a", tmp_path/"b", ("bass",))
    assert result["bass"]["onset_f1"] == 1.0
    assert result["bass"]["lane_exact_on_matched"] == .75


def test_build_example_requires_permission_and_makes_manifest(tmp_path):
    import numpy as np
    from rb3charts.neural_chart.build import add_example, beat_mel, chart_tokens_from_midi
    from rb3charts.neural_chart.data import read_manifest
    import mido
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack([mido.MetaMessage("track_name", name="PART BASS", time=0)])
    for i in range(6):
        track.append(mido.Message("note_on", note=96+i % 5, velocity=100, time=0 if i == 0 else 240))
        track.append(mido.Message("note_off", note=96+i % 5, velocity=0, time=240))
    midi.tracks.append(track)
    midi.save(tmp_path/"c.mid")
    (tmp_path/"a.wav").write_bytes(b"audio")
    y = np.random.default_rng(0).normal(size=22050*4).astype("float32")*.1
    mel = beat_mel({"mix": y, "bass": y}, [i*.5 for i in range(8)])
    assert mel.shape == (7, 6, 80, 32) and mel.min() >= -1 and mel.max() <= 1
    tokens = chart_tokens_from_midi(tmp_path/"c.mid", "bass", "expert")
    kw = dict(instrument="bass", difficulty="expert", split="train", group="g1", audio_path=tmp_path/"a.wav", chart_path=tmp_path/"c.mid")
    with pytest.raises(ValueError):
        add_example(tmp_path, "s1", mel, tokens, permission=" ", **kw)
    add_example(tmp_path, "s1", mel, tokens, permission="email 2026-01-02", **kw)
    assert read_manifest(tmp_path/"manifest.jsonl")[0]["beats"] == 7
