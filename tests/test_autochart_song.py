import json
import threading
from pathlib import Path

import pytest

from rb3charts import autochart_song as song, fretformer as ff, pipeline
from tests.test_fretformer import mock_engine


@pytest.fixture
def band(monkeypatch):
    calls = []
    def generate(options, progress):
        calls.append(options)
        assert not options.compile and "guitar" not in options.instruments
        progress("Mock other-instrument model")
        folder = options.output/"band-fixture"
        (folder/"source").mkdir(parents=True)
        (folder/"analysis").mkdir()
        ff._save(folder/"source/source.json", {"sha256": ff.sha256(options.source)})
        charts = {i:{d:[{"start": .5, "end": .55, "lanes": [0,1] if i=="drums" else [2],
                         "source_id": i+":source", "toms": []}]
                      for d in ("expert","hard","medium","easy")} for i in options.instruments}
        ff._save(folder/"analysis/charts.json", charts)
        (folder/"review.html").write_text("Synthetic band review")
        result = {"status": "draft_ready", "folder": str(folder), "review": str(folder/"review.html"), "warnings": []}
        ff._save(folder/"result.json", result)
        return result
    monkeypatch.setattr(pipeline, "generate", generate)
    return calls


def options(mock_engine, instruments=("guitar","bass","drums","keys")):
    base, _ = mock_engine
    return song.AutochartSongOptions(**base.__dict__, instruments=instruments)


def test_one_action_preserves_original_guitar_and_every_other_part(mock_engine, band):
    result = song.generate_autochart_song(options(mock_engine), lambda _: None)
    folder = Path(result["folder"])
    assert len(band)==1 and band[0].instruments==("bass","drums","keys")
    assert result["status"]=="autochart_song_review"
    assert set(result["counts"])=={"guitar","bass","drums","keys"}
    assert result["package"] is None and not result["package_ready"]
    assert set(result["counts"]["guitar"])=={"expert"}
    for part in ("bass","drums","keys"):
        assert set(result["counts"][part])=={"expert","hard","medium","easy"}
    guitar = Path(result["guitar_review"]).parent
    assert (folder/"expert-events.json").read_bytes()==(guitar/"expert-events.json").read_bytes()
    assert ff.sha256(folder/"engine-output/chart/notes.chart")==ff.sha256(guitar/"engine-output/chart/notes.chart")
    original_band = Path(result["backing_review"]).parent/"analysis/charts.json"
    assert ff._json(folder/"band-charts.json")==ff._json(original_band)
    assert '"parts": {"bass":' in (folder/"review.html").read_text()
    assert not (folder/"midi/notes.mid").exists()


def test_guitar_only_does_not_start_other_generators(mock_engine, band):
    result = song.generate_autochart_song(options(mock_engine,("guitar",)), lambda _:None)
    assert not band and result["backing_review"] is None
    assert set(result["counts"])=={"guitar"}


def test_cached_song_review_verifies_sources_and_does_not_run_models(mock_engine, band, monkeypatch):
    opt=options(mock_engine)
    result=song.generate_autochart_song(opt, lambda _:None)
    guitar=Path(result["guitar_review"]).parent
    backing=Path(result["backing_review"]).parent
    before=ff.sha256(backing/"analysis/charts.json")
    def forbidden(*a,**k):pytest.fail("Cached review must not run inference")
    monkeypatch.setattr(ff,"generate_fretformer",forbidden)
    monkeypatch.setattr(pipeline,"generate",forbidden)
    cached=song.review_autochart_song(guitar,backing,opt.output,instruments=opt.instruments)
    assert cached["counts"]==result["counts"] and cached["mode"]=="cached_reviews_no_inference"
    assert ff.sha256(backing/"analysis/charts.json")==before
    ff._save(backing/"source/source.json",{"sha256":"different"})
    with pytest.raises(ValueError,match="different source"):
        song.review_autochart_song(guitar,backing,opt.output)


def test_failure_retains_guitar_but_does_not_publish_full_song_success(mock_engine, monkeypatch):
    opt=options(mock_engine)
    def fail(*a,**k):raise RuntimeError("drum model unavailable")
    monkeypatch.setattr(pipeline,"generate",fail)
    with pytest.raises(RuntimeError,match="drum model"):
        song.generate_autochart_song(opt,lambda _:None)
    folder=next(opt.output.glob("autochart-song-*"))
    failure=ff._json(folder/"failure.json")
    assert Path(failure["guitar_review"]).exists() and not (folder/"result.json").exists()


def test_missing_selected_part_is_explicitly_incomplete(mock_engine, band, monkeypatch):
    original=pipeline.generate
    def omit(options, progress):
        result=original(options,progress)
        path=Path(result["folder"])/"analysis/charts.json"
        charts=ff._json(path);del charts["drums"];ff._save(path,charts)
        return result
    monkeypatch.setattr(pipeline,"generate",omit)
    result=song.generate_autochart_song(options(mock_engine),lambda _:None)
    assert result["status"]=="autochart_song_incomplete" and result["missing_instruments"]==["drums"]


def test_cancellation_between_models_never_publishes_success(mock_engine, monkeypatch):
    cancel=threading.Event()
    def cancel_model(options, progress):
        cancel.set();progress("Next model step")
    monkeypatch.setattr(pipeline,"generate",cancel_model)
    opt=options(mock_engine)
    with pytest.raises(ff.FretformerCancelled):
        song.generate_autochart_song(opt,lambda _:None,cancel)
    assert not list(opt.output.glob("autochart-song-*/result.json"))
