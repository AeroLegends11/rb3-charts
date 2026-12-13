import json
from pathlib import Path
import sys
import threading

import pytest

from rb3charts import fretformer as ff


def chart(notes="0 = N 0 0\n192 = N 1 96", sync="0 = B 120000\n192 = B 60000", offset=0):
    return f'''[Song]
{{
 Resolution = 192
 Offset = {offset}
}}
[SyncTrack]
{{
 0 = TS 4
 {sync}
}}
[ExpertSingle]
{{
 {notes}
}}
'''


def test_variable_tempo_offset_sustain_and_raw_techniques():
    parsed = ff.parse_expert_chart(chart("0 = N 0 0\n192 = N 1 96\n192 = N 2 192\n192 = N 5 0\n576 = N 7 0\n576 = N 6 0", offset=.2), "identity", 5)
    events = parsed["events"]
    assert events[1]["start"] == pytest.approx(.7)
    assert events[1]["ends_by_lane"] == pytest.approx({"1": 1.2, "2": 1.7})
    assert events[1]["force"] and events[2]["open"] and events[2]["tap"]
    assert events[0]["start"] == events[0]["end"] == .2
    assert events[1]["confidence"] is None and events[1]["pitch"] is None
    assert parsed["counts"]["events"] == 3
    assert "unequal_chord_sustains" in parsed["compatibility_issues"][0]["reasons"]
    assert len({e["source_id"] for e in events}) == 3


@pytest.mark.parametrize("text", [
    chart(sync="192 = B 120000"), chart(sync="0 = B 0"), chart(sync="0 = B 120000\n0 = B 60000"),
    chart(sync="0 = B 120000\n192 = B NaN"), chart(offset="NaN"), chart(offset=-1),
    chart(notes="0 = N 5 0"), chart(notes="0 = N 7 0\n0 = N 0 0"),
    chart(notes="0 = N 0 0\n0 = N 0 0"), chart(notes="0 = N 8 0"),
    chart(notes="0 = N 0 -1"), chart(notes="0 = N 0 20000"),
    chart()+"\n[ExpertSingle]\n{\n0 = N 1 0\n}",
])
def test_parser_rejects_corrupt_or_ambiguous_input(text):
    with pytest.raises((ValueError, OverflowError)):
        ff.parse_expert_chart(text, "id", 5)


def test_long_variable_tempo_roundtrip_matches_shared_tempomap():
    from rb3charts.model import TempoMap
    changes = [(i*192, 60000 if i%2 else 120000) for i in range(5000)]
    beats = [0.0]
    for tick, bpm1000 in changes:
        beats.append(beats[-1]+60000/bpm1000)
    tempo = TempoMap(beats)
    parsed = ff.parse_expert_chart(chart(
        notes="\n".join(f"{i*192+96} = N {i%5} 48" for i in range(5000)),
        sync="\n".join(f"{tick} = B {bpm}" for tick, bpm in changes)), "long", beats[-1]+1)
    for i, e in enumerate(parsed["events"]):
        assert e["start"] == pytest.approx(tempo.seconds_at(i+.5), abs=1e-9)
        assert e["end"] == pytest.approx(tempo.seconds_at(i+.75), abs=1e-9)


def test_unsupported_chords_and_overlaps_preserved_for_review():
    parsed = ff.parse_expert_chart(chart("0 = N 0 384\n0 = N 1 384\n0 = N 2 384\n0 = N 4 384\n96 = N 3 0"), "id", 5)
    assert parsed["events"][0]["lanes"] == [0, 1, 2, 4]
    assert parsed["compatibility_issues"][0]["reasons"] == ["fret_hand_constraint", "overlapping_sustain"]


@pytest.fixture
def mock_engine(tmp_path, monkeypatch):
    source = tmp_path/"song.mp3"
    source.write_bytes(b"synthetic source identity, no model or audio decoder needed")
    runtime = {"node": "node", "ffmpeg": "ffmpeg", "entry": "entry", "engine_version": "test",
               "generator": {"id": ff.GENERATOR, "models": {"onnxFolder": "fretformer-v2"}}}
    monkeypatch.setattr(ff, "verify_installation", lambda *a: runtime)
    def run(command, folder, env, timeout, progress, cancel):
        job = json.loads((folder/"job.json").read_text())
        out = folder/"engine-output"
        (out/"chart").mkdir()
        (out/"chart/notes.chart").write_text(chart())
        report = {"generatorId": ff.GENERATOR, "difficulty": "expert", "seed": job["generation"]["resolved"]["seed"],
                  "timing": {"audioDuration": 5}, "event_count": 2, "decode_issues": {}, "chart_validation": {}}
        ff._save(out/"chart/full_song_report.json", report)
        ff._save(out/"result.json", {"status": "completed", "generatorId": ff.GENERATOR, "jobId": job["jobId"],
                                    "chartPath": str(out/"chart/notes.chart"), "reportPath": str(out/"chart/full_song_report.json")})
        assert "ELECTRON_RUN_AS_NODE" not in env
        assert job["generator"]["models"]["onnxFolder"] == "fretformer-v2"
        assert Path(job["demucsWorkspace"]).is_relative_to(Path(job["cacheDir"]))
        return .1
    monkeypatch.setattr(ff, "run_engine", run)
    return ff.FretformerOptions(source, output=tmp_path/"output"), run


def test_complete_review_is_separate_and_preserves_sources(mock_engine):
    options, _ = mock_engine
    original = options.source.read_bytes()
    results = [ff.generate_fretformer(options, lambda x: None) for _ in range(2)]
    assert results[0]["folder"] != results[1]["folder"]
    assert options.source.read_bytes() == original
    for result in results:
        folder = Path(result["folder"])
        assert result["status"] == "fretformer_review" and result["package"] is None
        assert not result["production_admitted"]
        assert not (folder/"midi").exists() and not (folder/"analysis/charts.json").exists()
        assert (folder/"review.html").is_file()
        assert json.loads((folder/"provenance.json").read_text())["source"]["sha256"] == ff.sha256(options.source)


@pytest.mark.parametrize("damage", ["path", "job", "seed", "decode", "count", "source"])
def test_bad_result_never_publishes_success(mock_engine, monkeypatch, damage):
    options, run = mock_engine
    def damaged(command, folder, *args):
        run(command, folder, *args)
        result_path = folder/"engine-output/result.json"
        result = ff._json(result_path)
        report_path = folder/"engine-output/chart/full_song_report.json"
        report = ff._json(report_path)
        if damage == "path": result["chartPath"] = str(options.source)
        if damage == "job": result["jobId"] = "wrong"
        if damage == "seed": report["seed"] = 999
        if damage == "decode": report["decode_issues"] = {"orphan_modifiers": 1}
        if damage == "count": report["event_count"] = 9
        if damage == "source": options.source.write_bytes(b"changed externally")
        ff._save(result_path, result)
        ff._save(report_path, report)
        return .1
    monkeypatch.setattr(ff, "run_engine", damaged)
    with pytest.raises(ValueError): ff.generate_fretformer(options, lambda x: None)
    folder = next(options.output.iterdir())
    assert (folder/"failure.json").exists()
    assert not (folder/"result.json").exists() and not (folder/"review.html").exists()


def test_truncation_is_explicit_incomplete_review(mock_engine, monkeypatch):
    options, run = mock_engine
    def truncated(command, folder, *args):
        run(command, folder, *args)
        path = folder/"engine-output/chart/full_song_report.json"
        report = ff._json(path)
        report["chart_validation"] = {"warnings": ["Only first beats charted"], "charted_until_seconds": 2}
        ff._save(path, report)
        return .1
    monkeypatch.setattr(ff, "run_engine", truncated)
    result = ff.generate_fretformer(options, lambda x: None)
    assert result["status"] == "fretformer_incomplete_review"
    assert "Only first beats charted" in Path(result["review"]).read_text()


def test_baseline_requires_exact_source_identity(mock_engine, tmp_path):
    options, _ = mock_engine
    baseline = tmp_path/"baseline"
    (baseline/"source").mkdir(parents=True)
    (baseline/"analysis").mkdir()
    ff._save(baseline/"source/source.json", {"sha256": "wrong"})
    options.baseline = baseline
    with pytest.raises(ValueError, match="SHA-256"): ff.generate_fretformer(options)
    assert not options.output.exists()
    ff._save(baseline/"source/source.json", {"sha256": ff.sha256(options.source)})
    ff._save(baseline/"analysis/charts.json", {"guitar": {"expert": [{"start": .5, "end": .6, "lanes": [0], "source_id": "baseline"}]}})
    before = ff.sha256(baseline/"analysis/charts.json")
    result = ff.generate_fretformer(options, lambda x: None)
    text = Path(result["review"]).read_text()
    assert '"baseline": {' in text and '"source_id": "baseline"' in text
    assert ff.sha256(baseline/"analysis/charts.json") == before


def test_preview_escapes_metadata(mock_engine):
    options, _ = mock_engine
    options.title = "</script><script>alert('x')</script>"
    result = ff.generate_fretformer(options, lambda x: None)
    text = Path(result["review"]).read_text()
    assert options.title not in text and "&lt;/script&gt;" in text
    assert "autoplay" not in text


def test_preflight_cancel_creates_no_run(mock_engine):
    options, _ = mock_engine
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ff.FretformerCancelled): ff.generate_fretformer(options, cancel=cancel)
    assert not options.output.exists()


def test_timeout_stops_real_child(tmp_path):
    with pytest.raises(TimeoutError):
        ff.run_engine([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path,
                      dict(__import__('os').environ), .2, lambda x: None, threading.Event())


def test_catalog_mismatch_rejected_before_executable_load(tmp_path):
    root = tmp_path/"resources/app/engine"
    root.mkdir(parents=True)
    (root/"catalog.json").write_text('{}')
    with pytest.raises(ValueError, match="Unsupported Autochart"):
        ff.verify_installation(tmp_path, tmp_path/"models")


def test_cached_review_runs_without_runtime_and_rejects_changed_chart(mock_engine, monkeypatch):
    options, _ = mock_engine
    result = ff.generate_fretformer(options, lambda x: None)
    run = Path(result["folder"])
    before = ff.sha256(run/"review.html")
    def forbidden(*args): raise AssertionError("Cached review must not run inference")
    monkeypatch.setattr(ff, "run_engine", forbidden)
    replay = ff.review_fretformer(run, options.output)
    assert replay["mode"] == "cached_output_no_inference"
    assert ff.sha256(run/"review.html") == before
    assert ff._json(Path(replay["folder"])/"expert-events.json") == ff._json(run/"expert-events.json")
    (run/"engine-output/chart/notes.chart").write_text(chart("0 = N 4 0"))
    with pytest.raises(ValueError, match="changed"):
        ff.review_fretformer(run, options.output)


def test_original_chart_is_not_sent_through_project_guitar_rules(mock_engine, monkeypatch):
    from rb3charts import pipeline, fretformer_compat
    options, _ = mock_engine
    original_runner = ff.run_engine
    original_text = chart("0 = N 0 384\n0 = N 4 192\n96 = N 1 0\n96 = N 5 0\n192 = N 7 0\n192 = N 6 0")
    def runner(command, folder, *args):
        elapsed = original_runner(command, folder, *args)
        (folder/"engine-output/chart/notes.chart").write_text(original_text)
        report_path = folder/"engine-output/chart/full_song_report.json"
        report = ff._json(report_path)
        report["event_count"] = 3
        ff._save(report_path, report)
        return elapsed
    def forbidden(*args, **kwargs):
        pytest.fail("Original Autochart output must bypass project guitar rules and RB3 adaptation")
    monkeypatch.setattr(ff, "run_engine", runner)
    monkeypatch.setattr(pipeline, "generate", forbidden)
    monkeypatch.setattr(fretformer_compat, "adapt_expert", forbidden)
    result = ff.generate_fretformer(options, lambda _: None)
    assert result["status"] == "fretformer_review"
    assert Path(result["chart"]).read_text() == original_text
    events = ff._json(Path(result["folder"])/"expert-events.json")["events"]
    assert events[0]["ends_by_lane"] == {"0": 1.5, "4": .5}
    assert events[1]["start"] == events[1]["end"] == .25
    assert events[1]["force"] and events[2]["open"] and events[2]["tap"]
    assert result["package"] is None
    assert ff._json(Path(result["folder"])/"provenance.json")["authoring_policy"]["project_guitar_rules_applied"] is False


def test_audio_end_overrun_is_preserved_but_never_export_admitted(mock_engine, monkeypatch):
    options, _ = mock_engine
    original_runner = ff.run_engine
    text = chart("0 = N 0 0\n1728 = N 1 384", sync="0 = B 120000")
    def runner(command, folder, *args):
        elapsed = original_runner(command, folder, *args)
        (folder/"engine-output/chart/notes.chart").write_text(text)
        return elapsed
    monkeypatch.setattr(ff,"run_engine",runner)
    result=ff.generate_fretformer(options,lambda _:None)
    assert result["status"]=="fretformer_incomplete_review" and result["package"] is None
    parsed=ff._json(Path(result["folder"])/"expert-events.json")
    assert parsed["events"][-1]["end"]==5.5
    assert parsed["source_bounds_issues"][0]["seconds_past_audio"]==.5
    assert Path(result["chart"]).read_text()==text
    from rb3charts import pipeline
    from rb3charts.model import Options
    monkeypatch.setattr(ff,"generate_fretformer",lambda *a,**k:result)
    with pytest.raises(RuntimeError,match="incomplete"):
        pipeline._fretformer_guitar_expert(Options(source=options.source),options.source,options.output,lambda _:None)


def test_recover_old_audio_end_rejection_without_inference_or_rewriting_run(mock_engine, monkeypatch):
    options, _=mock_engine
    original_runner, original_parser=ff.run_engine, ff.parse_expert_chart
    def runner(command, folder, *args):
        elapsed=original_runner(command,folder,*args)
        (folder/"engine-output/chart/notes.chart").write_text(chart("0 = N 0 0\n1728 = N 1 384",sync="0 = B 120000"))
        return elapsed
    monkeypatch.setattr(ff,"run_engine",runner)
    monkeypatch.setattr(ff,"parse_expert_chart",lambda text,identity,duration,**kw:original_parser(text,identity,duration))
    with pytest.raises(ValueError,match="outside original audio"):
        ff.generate_fretformer(options,lambda _:None)
    run=next(options.output.glob("fretformer2-*"))
    before={str(p.relative_to(run)):ff.sha256(p) for p in run.rglob('*') if p.is_file()}
    monkeypatch.setattr(ff,"parse_expert_chart",original_parser)
    monkeypatch.setattr(ff,"run_engine",lambda *a,**k:pytest.fail("Recovery cannot run the model"))
    recovered=ff.review_fretformer(run,options.output)
    assert recovered["status"]=="fretformer_incomplete_review"
    assert ff._json(Path(recovered["folder"])/"expert-events.json")["events"][-1]["end"]==5.5
    assert before=={str(p.relative_to(run)):ff.sha256(p) for p in run.rglob('*') if p.is_file()}
