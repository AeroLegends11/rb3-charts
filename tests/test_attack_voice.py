from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest
import soundfile as sf

from rb3charts import attack_voice, pipeline
from rb3charts.model import Note, TempoMap
from rb3charts.transcribe import _annotate_octave_alternatives


def family_fixture():
    notes = [
        Note(start + i * .2, start + i * .2 + .08, (i,), .8,
             f"{repeat}-{i}", pitch)
        for repeat, start in enumerate((1., 4., 7.))
        for i, pitch in enumerate((46, 46, 54, 49))
    ]
    raw = [
        {"source_id": n.source_id, "start": n.start, "end": n.end,
         "pitch": n.pitch, "confidence": n.confidence}
        for n in notes
    ]
    candidates = [
        dict(row, accepted=True, model_onset_strength=.8) for row in raw
    ]
    for index in (1, 5, 9):
        candidates[index]["octave_alternatives"] = [
            dict(candidates[index], source_id=f"alternate-{index}", pitch=58)
        ]
    return raw, notes, {"candidates": candidates}, TempoMap([i * .5 for i in range(40)])


def measure_supported(path, starts, candidates):
    return {
        start: {"pitch": 58.1, "probability": .8,
                "voiced_frames": 10, "status": "measured", "spectral_support": True}
        for start in starts
    }


def test_complete_family_changes_only_pitch_and_retains_provenance(monkeypatch):
    raw, notes, evidence, tempo = family_fixture()
    original = deepcopy(raw)
    monkeypatch.setattr(attack_voice, "_measure_attack_pitches", measure_supported)

    result, report = attack_voice.correct_repeated_attack_octaves(
        "unused.wav", raw, notes, evidence, tempo
    )

    assert raw == original
    assert report["proposed_corrections"] == 3
    assert report["applied_corrections"] == 0
    for index, (old, new) in enumerate(zip(raw, result)):
        if index in (1, 5, 9):
            assert new["pitch"] == 58
            assert new["attack_voice_original_pitch"] == 46
            assert new["attack_voice_evidence"]["alternative_source_ids"] == [
                f"alternate-{index}"
            ]
        else:
            assert new == old
        assert all(new[key] == old[key] for key in ("start", "end", "confidence", "source_id"))


@pytest.mark.parametrize("missing", ("candidate", "raw", "pitch_class", "chord"))
def test_incomplete_or_polyphonic_family_is_not_partially_changed(monkeypatch, missing):
    raw, notes, evidence, tempo = family_fixture()
    if missing == "candidate":
        evidence["candidates"][5].pop("octave_alternatives")
    elif missing == "raw":
        raw = [row for row in raw if row["source_id"] != "1-1"]
    elif missing == "pitch_class":
        evidence["candidates"].append(
            dict(evidence["candidates"][5], pitch=51, source_id="real-other-voice")
        )
    else:
        for index in (0, 4, 8):
            notes[index] = replace(notes[index], lanes=(0, 2))

    def unexpected_measurement(*args):
        pytest.fail("Incomplete candidate families must not load audio")

    monkeypatch.setattr(attack_voice, "_measure_attack_pitches", unexpected_measurement)
    result, report = attack_voice.correct_repeated_attack_octaves(
        "unused.wav", raw, notes, evidence, tempo
    )
    assert result == raw
    assert report["proposed_corrections"] == 0


@pytest.mark.parametrize("failure", ("different_pitch", "unvoiced", "low_probability", "weak_family", "harmonic_only"))
def test_one_unsupported_return_rolls_back_whole_family(monkeypatch, failure):
    raw, notes, evidence, tempo = family_fixture()

    def measure(path, starts, candidates):
        result = measure_supported(path, starts, candidates)
        final = result[max(result)]
        if failure == "different_pitch":
            final["pitch"] = 46.1
        elif failure == "unvoiced":
            final.update(pitch=None, voiced_frames=0)
        elif failure == "low_probability":
            final["probability"] = .01
        elif failure == "weak_family":
            for row in result.values():
                row["probability"] = .4
        else:
            for row in result.values():
                row["spectral_support"] = False
        return result

    monkeypatch.setattr(attack_voice, "_measure_attack_pitches", measure)
    result, report = attack_voice.correct_repeated_attack_octaves(
        "unused.wav", raw, notes, evidence, tempo
    )
    assert result == raw
    assert report["status"] == "evidence_rejected"
    assert not report["families"][0]["admitted"]


def test_octave_annotations_never_add_attacks_or_reuse_unrelated_alternatives():
    events = [{"start": 1., "pitch": 46, "source_id": "primary"}]
    alternatives = [
        {"start": start, "pitch": pitch, "confidence": confidence,
         "model_onset_strength": onset, "source_id": str(index)}
        for index, (start, pitch, confidence, onset) in enumerate((
            (1.02, 58, .7, .9), (1.02, 53, .8, .9),
            (1.2, 58, .8, .9), (1.02, 58, .3, .9), (1.02, 58, .7, .4),
        ))
    ]
    _annotate_octave_alternatives(events, alternatives)
    assert len(events) == 1
    assert events[0]["pitch"] == 46
    assert [row["source_id"] for row in events[0]["octave_alternatives"]] == ["0"]
    events[0]["octave_alternatives"][0]["pitch"] = 70
    assert alternatives[0]["pitch"] == 58


@pytest.mark.parametrize("enabled", (True, False))
def test_fresh_extraction_persists_optional_evidence_without_new_inference(
    tmp_path, monkeypatch, enabled
):
    import basic_pitch.inference as inference
    import basic_pitch.note_creation as creation
    from rb3charts import events, transcribe

    model = {"onset": np.full((200, 88), .9)}
    calls = []

    def predict(*args, **kwargs):
        calls.append("inference")
        return model, None, [(1., 1.2, 46, .8, None)]

    def extract(*args, **kwargs):
        calls.append("alternative_extraction")
        return None, [(1., 1.2, 58, .8, None)]

    def interpret(rows, *args):
        for row in rows:
            row["accepted"] = True
        return rows, {
            "events": rows, "accepted_count": len(rows), "candidate_count": len(rows),
        }

    monkeypatch.setattr(inference, "predict", predict)
    monkeypatch.setattr(creation, "model_output_to_notes", extract)
    monkeypatch.setattr(transcribe, "read_mono", lambda _: (np.zeros(44100), 22050))
    monkeypatch.setattr(transcribe, "refine_onset", lambda y, sr, start, **kw: start)
    monkeypatch.setattr(transcribe, "_refine_pitched_articulations", lambda rows, *args: rows)
    monkeypatch.setattr(events, "interpret_events", interpret)
    result = transcribe.pitched(
        "unused.wav", "guitar", .35, lambda _: None,
        refine_articulations=True, analysis_folder=tmp_path,
        octave_evidence=enabled,
    )
    saved = json.loads((tmp_path/"guitar-guitar-events.json").read_text())
    assert len(result) == len(saved["events"]) == 1
    assert saved["events"][0]["pitch"] == 46
    assert calls.count("inference") == 1
    if enabled:
        assert calls.count("alternative_extraction") == 1
        assert saved["octave_alternative_count"] == 1
        alternate = saved["events"][0]["octave_alternatives"][0]
        assert alternate["pitch"] == 58
        assert alternate["source_id"] == "guitar-octave-evidence-0"
    else:
        assert calls == ["inference"]
        assert "octave_alternatives" not in saved["events"][0]


@pytest.mark.parametrize("case", ("upper_attack", "lower_attack", "harmonics", "silence"))
def test_physical_attack_pitch_controls(tmp_path, case):
    sr = 22050
    times = np.arange(sr * 14) / sr

    def voice(pitch, start, strengths=None):
        relative = times - start
        active = np.maximum(relative, 0)
        envelope = np.exp(-active * 5) * np.minimum(active / .004, 1) * (relative >= 0)
        fundamental = 440 * 2 ** ((pitch - 69) / 12)
        strengths = 1 / np.arange(1, 13) if strengths is None else strengths
        return envelope * sum(
            strength * np.sin(2 * np.pi * fundamental * harmonic * active)
            for harmonic, strength in enumerate(strengths, 1)
        )

    events = [
        {"start": .5 + index, "pitch": 46 + index % 7, "confidence": .9}
        for index in range(10)
    ]
    calibration = sum(voice(row["pitch"], row["start"]) for row in events)
    start = 11.5
    expected = 46
    if case == "upper_attack":
        audio = .8 * voice(46, start - .35) + voice(58, start)
        expected = 58
    elif case == "lower_attack":
        audio = voice(46, start)
    elif case == "harmonics":
        strengths = 1 / np.arange(1, 13)
        strengths[0] *= .06
        strengths[::2] *= .1
        audio = voice(46, start, strengths)
    else:
        audio = np.zeros(len(times))
    path = tmp_path / "attack.wav"
    sf.write(path, audio + calibration, sr, subtype="FLOAT")
    events.append({"start": start, "pitch": 46, "confidence": .8})
    result = attack_voice._measure_attack_pitches(
        path, {start: (46, 58)}, events
    )[start]
    if case == "silence":
        assert result["pitch"] is None
        assert result["voiced_frames"] == 0
    elif case == "harmonics":
        assert not result["spectral_support"]
    else:
        assert abs(result["pitch"] - expected) <= .75
        assert result["voiced_frames"] >= 4
        assert result["spectral_support"] == (case == "upper_attack")


@pytest.mark.parametrize(("experimental","failure"), [(False,failure) for failure in (
    None, "timing", "duration", "identity", "confidence", "missing_note",
    "shape", "pitch", "lane_quality", "repeat", "existing_repeat", "projection",
)]+[(True,None)])
def test_downstream_authoring_is_atomic_and_safety_checked(monkeypatch, failure, experimental):
    raw, notes, evidence, tempo = family_fixture()
    quality = {
        key: 0 for key in (
            "collapsed_contour_runs", "long_same_lane_runs", "max_same_lane_run",
            "long_varied_pitch_runs", "max_varied_pitch_run",
        )
    }
    baseline = {
        "raw": raw, "notes": notes,
        "phrase_authoring": {
            "lane_quality": quality,
            "final_motif_consistency": {"inconsistent_exact_repeat_pairs": 0},
        },
    }
    if failure == "projection":
        for index in (2, 6, 10):
            notes[index].lanes = (0,)
        baseline["phrase_authoring"]["final_motif_consistency"]["matches"] = [{
            "source_ids": ["0-0"], "target_ids": ["0-2"], "transposition": 8,
        }]
    monkeypatch.setattr(attack_voice, "_measure_attack_pitches", measure_supported)

    def author(new_raw, *args, experimental_voice=False):
        assert experimental_voice is experimental
        candidate = deepcopy(baseline)
        candidate["raw"] = new_raw
        by_id = {row["source_id"]: row for row in new_raw}
        candidate["notes"] = [
            replace(n, pitch=by_id[n.source_id]["pitch"]) for n in notes
        ]
        if failure == "timing":
            candidate["notes"][0].start += .01
        elif failure == "duration":
            candidate["notes"][0].end += .01
        elif failure == "identity":
            candidate["notes"][0].source_id = "untraceable"
        elif failure == "confidence":
            candidate["notes"][0].confidence = .99
        elif failure == "missing_note":
            candidate["notes"].pop()
        elif failure == "shape":
            candidate["notes"][0].lanes = (0, 2)
        elif failure == "pitch":
            candidate["notes"][1].pitch = 46
        elif failure == "lane_quality":
            candidate["phrase_authoring"]["lane_quality"]["max_same_lane_run"] = 8
        elif failure == "repeat":
            candidate["phrase_authoring"]["final_motif_consistency"]["inconsistent_exact_repeat_pairs"] = 1
        elif failure == "existing_repeat":
            candidate["notes"][1].lanes = (4,)
        elif failure == "projection":
            for index in (2, 6, 10):
                candidate["notes"][index].lanes = (4,)
        return candidate

    monkeypatch.setattr(pipeline, "_author_band_guitar_candidate", author)
    result = pipeline._refine_band_guitar_attack_voice(
        "unused.wav", baseline, evidence, tempo, 10, experimental_voice=experimental
    )
    if failure is None:
        assert result["attack_voice"]["applied_corrections"] == 3
        assert result["notes"][1].pitch == 58
    else:
        assert result["notes"] is notes
        assert result["raw"] is raw
        assert result["attack_voice"]["status"] == "authoring_rejected"
        assert result["attack_voice"]["rejection_reasons"]
