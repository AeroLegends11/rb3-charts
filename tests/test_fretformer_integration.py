"""Opt-in Fretformer 2 Guitar backend: strict RB3 policy and pipeline selection."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rb3charts import fretformer as ff, pipeline
from rb3charts.fretformer_compat import adapt_expert
from rb3charts.midi import note_times, write_midi
from rb3charts.model import DIFFICULTIES, Note, Options, TempoMap
from tests.test_assisted_guitar import audio_file, mock_models
from tests.test_fretformer import chart


def parsed(notes, duration=3):
    return ff.parse_expert_chart(chart(notes, sync="0 = B 120000"), "id", duration)


CLEAN = "192 = N 0 0\n384 = N 1 96\n384 = N 2 96\n576 = N 0 192\n576 = N 2 48\n768 = N 3 192\n864 = N 1 0"


def test_documented_adaptations_are_recorded_with_before_and_after():
    result = adapt_expert(parsed(CLEAN))
    assert result["status"] == "adapted" and result["events_in"] == len(result["notes"]) == 5
    kinds = {d["kind"]: d for d in result["decisions"]}
    assert set(kinds) == {"attack_only_gem", "unequal_chord_sustains", "overlapping_sustain"}
    assert kinds["unequal_chord_sustains"]["before"] == pytest.approx({"0": 1.5+.5, "2": 1.5+.125})
    notes = result["notes"]
    assert notes[3].end == pytest.approx(notes[4].start) and notes[2].end == pytest.approx(1.625)
    assert all(n.end > n.start and n.pitch == 0 and n.confidence == 0 for n in notes)
    assert [n.source_id for n in notes] == [e["source_id"] for e in parsed(CLEAN)["events"]]


def test_exact_when_nothing_needs_adapting():
    result = adapt_expert(parsed("192 = N 0 96\n384 = N 1 96"))
    assert result["status"] == "exact" and not result["decisions"] and not result["blocked"]


@pytest.mark.parametrize("notes,reason", [
    ("192 = N 7 0", "open_note"), ("192 = N 1 0\n192 = N 6 0", "tap_marker"),
    ("192 = N 1 0\n192 = N 5 0", "force_marker"),
    ("192 = N 0 0\n192 = N 1 0\n192 = N 2 0\n192 = N 3 0", "too_many_frets"),
    ("192 = N 0 0\n192 = N 2 0\n192 = N 4 0", "green_orange_triad"),
])
def test_unsupported_semantics_block_instead_of_being_rewritten(notes, reason):
    result = adapt_expert(parsed(notes + "\n384 = N 1 0"))
    assert result["status"] == "blocked"
    assert result["blocked"][0]["reasons"] == [reason]
    assert len(result["notes"]) == 1


def test_adapted_notes_survive_midi_within_one_millisecond(tmp_path):
    beats = [0, .5, 1.02, 1.5, 2.1, 2.6, 3.0, 3.5]
    tempo = TempoMap(beats)
    notes = adapt_expert(parsed(CLEAN))["notes"]
    midi = tmp_path/"notes.mid"
    lead = write_midi(midi, tempo, {"guitar": {"expert": notes}}, 3.0, {})
    played = [t for t, pitch in note_times(midi) if 96 <= pitch <= 100]
    expected = sorted(n.start+lead for n in notes for _ in n.lanes)
    assert len(played) == len(expected)
    assert max(abs(a-b) for a, b in zip(sorted(played), expected)) <= .001


def fake_engine(monkeypatch, notes, calls):
    def generate(options, progress=print, cancel=None):
        calls.append(options)
        folder = options.output/"fretformer2-fake"
        folder.mkdir(parents=True)
        (folder/"expert-events.json").write_text(json.dumps(parsed(notes)), encoding="utf-8")
        (folder/"provenance.json").write_text(json.dumps({"backend": ff.GENERATOR, "production_admitted": False}))
        return {"status": "fretformer_review", "folder": str(folder)}
    monkeypatch.setattr(ff, "generate_fretformer", generate)


def run(tmp_path, monkeypatch, generator, notes=CLEAN, instruments=("guitar", "bass"), name="run"):
    mix = audio_file(tmp_path/"mix.wav")
    bass = audio_file(tmp_path/"bass.wav", channels=1)
    guitar = audio_file(tmp_path/"guitar.wav")
    mock_models(monkeypatch, {"guitar": guitar, "bass": bass, "other": mix,
                              "piano": mix, "drums": mix})
    monkeypatch.setattr(pipeline, "neural_drums", lambda *a, **k: [
        Note(.5 + i*.25, .6 + i*.25, (i % 5,), source_id=f"drums-{i}",
             toms=(i % 5,) if i % 5 in (2, 3, 4) else ())
        for i in range(8)
    ])
    calls = []
    fake_engine(monkeypatch, notes, calls)
    options = Options(source=mix, output=tmp_path/name, instruments=instruments, quality="balanced",
                      chart_profile="band", compile=False, guitar_generator=generator)
    return pipeline.generate(options, lambda _: None), calls


def test_default_never_invokes_fretformer_and_backend_replaces_only_guitar(tmp_path, monkeypatch):
    default, calls = run(tmp_path, monkeypatch, "current", name="a")
    assert calls == []
    result, calls = run(tmp_path, monkeypatch, "fretformer2", name="b")
    assert len(calls) == 1 and result["status"] == "draft_ready"
    old = json.loads((Path(default["folder"])/"analysis"/"charts.json").read_text())
    folder = Path(result["folder"])
    new = json.loads((folder/"analysis"/"charts.json").read_text())
    assert old["bass"] == new["bass"]
    assert [n["source_id"] for n in new["guitar"]["expert"]] == [
        e["source_id"] for e in parsed(CLEAN)["events"]]
    assert all(len(new["guitar"][d]) <= len(new["guitar"]["expert"]) for d in ("hard", "medium", "easy"))
    trace = json.loads((folder/"analysis"/"guitar-fretformer-trace.json").read_text())
    assert trace["audio_corroboration"].startswith("none") and len(trace["events"]) == 5
    assert any("Fretformer 2" in w for w in result["warnings"])
    assert not (folder/"analysis"/"guitar-guitar-events.json").exists()


def test_replay_reuses_cached_fretformer_expert_without_engine(tmp_path, monkeypatch):
    result, _ = run(tmp_path, monkeypatch, "fretformer2")
    monkeypatch.setattr(ff, "generate_fretformer", lambda *a, **k: pytest.fail("no inference in replay"))
    replay = pipeline.replay_cached(Path(result["folder"]), output=tmp_path/"replay", progress=lambda _: None)
    old = json.loads((Path(result["folder"])/"analysis"/"charts.json").read_text())
    new = json.loads((Path(replay["folder"])/"analysis"/"charts.json").read_text())
    assert old == new
    assert (Path(replay["folder"])/"analysis"/"guitar-fretformer-trace.json").is_file()


def test_full_band_backend_switch_and_replay_preserve_every_other_difficulty(tmp_path, monkeypatch):
    instruments = ("guitar", "bass", "drums", "keys")
    baseline, calls = run(tmp_path, monkeypatch, "current", instruments=instruments, name="baseline")
    assert calls == []
    candidate, calls = run(tmp_path, monkeypatch, "fretformer2", instruments=instruments, name="candidate")
    assert len(calls) == 1

    def charts(result):
        return json.loads((Path(result["folder"])/"analysis/charts.json").read_text())

    before, after = charts(baseline), charts(candidate)
    assert set(before) == set(after) == set(instruments)
    for instrument in ("bass", "drums", "keys"):
        assert set(before[instrument]) == set(DIFFICULTIES)
        for difficulty in DIFFICULTIES:
            assert before[instrument][difficulty], (instrument, difficulty)
            assert before[instrument][difficulty] == after[instrument][difficulty]

    monkeypatch.setattr(ff, "generate_fretformer", lambda *a, **k: pytest.fail("no inference in replay"))
    replay = pipeline.replay_cached(Path(candidate["folder"]), output=tmp_path/"replayed-band",
                                    progress=lambda _: None)
    assert charts(replay) == after


def test_blocked_output_fails_with_diagnostics_and_never_writes_midi(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="open_note"):
        run(tmp_path, monkeypatch, "fretformer2", notes="192 = N 7 0\n384 = N 1 0")
    folder = next((tmp_path/"run").glob("*/"))
    report = json.loads((folder/"analysis"/"guitar-fretformer-adaptation.json").read_text())
    assert report["status"] == "blocked" and not (folder/"midi"/"notes.mid").exists()


def test_fretformer_guitar_only_skips_separation_and_validates_options(tmp_path, monkeypatch):
    mix = audio_file(tmp_path/"mix.wav")
    mock_models(monkeypatch, {})
    monkeypatch.setattr(pipeline, "separate", lambda *a, **k: pytest.fail("separation not needed"))
    fake_engine(monkeypatch, CLEAN, [])
    options = Options(source=mix, output=tmp_path/"o", instruments=("guitar",), compile=False,
                      guitar_generator="fretformer2")
    assert pipeline.generate(options, lambda _: None)["status"] == "draft_ready"
    for change, message in ((dict(instruments=("bass",)), "requires Guitar"),
                            (dict(guitar_channel="left"), "assisted"),
                            (dict(guitar_generator="other"), "must be")):
        with pytest.raises(ValueError, match=message):
            pipeline.generate(Options(**{**options.__dict__, **change}), lambda _: None)
