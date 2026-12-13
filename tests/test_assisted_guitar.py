"""Assisted inputs change only the requested Guitar source, never its timing."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rb3charts.audio import fingerprint, prepare_guitar_audio
from rb3charts.model import Options, TempoMap
from rb3charts import audio, pipeline


def audio_file(path, channels=2, seconds=3, rate=44100):
    time=np.arange(round(seconds*rate))/rate
    left=.2*np.sin(2*np.pi*220*time)
    audio=left if channels==1 else np.column_stack((left,.1*np.sin(2*np.pi*440*time)))
    sf.write(path,audio,rate,subtype="FLOAT")
    return path


def test_prepared_guitar_preserves_channel_samples_and_source_grid(tmp_path):
    source=audio_file(tmp_path/"stereo.wav")
    samples,rate=sf.read(source,dtype="float32")
    samples[100,1]=1.2
    sf.write(source,samples,rate,subtype="FLOAT")
    digest=fingerprint(source)
    target=tmp_path/"prepared.wav"
    report=prepare_guitar_audio(source,source,target,lambda _:None,"right")
    actual,actual_rate=sf.read(target,dtype="float32")
    assert actual_rate==rate
    assert np.allclose(actual,samples[:,1],atol=1e-6)
    assert actual[100]>1
    assert fingerprint(source)==digest==report["input_sha256"]
    assert report["prepared_sha256"]==fingerprint(target)
    assert report["frame_difference"]==0
    assert report["channel"]=="right"


@pytest.mark.parametrize("existing",["destination","channel-temp","input-hardlink"])
def test_prepared_guitar_preserves_existing_outputs_and_input_aliases(tmp_path,existing):
    source=audio_file(tmp_path/"source.wav")
    destination=tmp_path/"prepared.wav"
    selected=tmp_path/"prepared-channel.wav"
    if existing=="input-hardlink":
        os.link(source,destination)
        preserved=destination
    else:
        preserved=selected if existing=="channel-temp" else destination
        audio_file(preserved,channels=1)
    before={path:fingerprint(path) for path in (source,preserved)}
    with pytest.raises(FileExistsError,match="Preserving existing assisted guitar output"):
        prepare_guitar_audio(source,source,destination,lambda _:None,"left")
    assert {path:fingerprint(path) for path in before}==before
    if existing=="channel-temp":
        assert not destination.exists()


def test_prepared_guitar_refuses_output_created_after_preflight(tmp_path,monkeypatch):
    source=audio_file(tmp_path/"source.wav")
    destination=tmp_path/"prepared.wav"
    original=fingerprint(source)
    def competing_output(path):
        digest=fingerprint(path)
        if Path(path)==source and not destination.exists():
            destination.write_bytes(b"Preserve another writer's output")
        return digest
    monkeypatch.setattr(audio,"fingerprint",competing_output)
    with pytest.raises(FileExistsError):
        prepare_guitar_audio(source,source,destination,lambda _:None)
    assert destination.read_bytes()==b"Preserve another writer's output"
    assert fingerprint(source)==original


@pytest.mark.parametrize("problem",["short","mono-channel","silent","nonfinite"])
def test_prepared_guitar_rejects_invalid_assistance(tmp_path,problem):
    reference=audio_file(tmp_path/"reference.wav")
    source=audio_file(
        tmp_path/"guitar.wav",channels=1 if problem=="mono-channel" else 2,
        seconds=2.5 if problem=="short" else 3,
    )
    channel="left" if problem=="mono-channel" else None
    if problem in ("silent","nonfinite"):
        samples,rate=sf.read(source,dtype="float32")
        samples[:]=0 if problem=="silent" else np.nan
        sf.write(source,samples,rate,subtype="FLOAT")
    message={"short":"full source","mono-channel":"two-channel",
             "silent":"silent","nonfinite":"nonfinite"}[problem]
    with pytest.raises(ValueError,match=message):
        prepare_guitar_audio(source,reference,tmp_path/"prepared.wav",lambda _:None,channel)


def mock_models(monkeypatch,stems):
    seen=[]
    monkeypatch.setattr(pipeline,"separate",lambda *args:dict(stems))
    monkeypatch.setattr(pipeline,"analyze_tempo",lambda *args,**kwargs:TempoMap(
        np.arange(0,5,.5).tolist(),confidence=1,
    ))
    def pitched(path,instrument,confidence,log,source_label=None,*args,**kwargs):
        seen.append((instrument,Path(path),source_label))
        events=[
            {"start":.5+index*.25,"end":.6+index*.25,
             "pitch":pitch,"confidence":.9,"source_id":f"{instrument}-{index}"}
            for index,pitch in enumerate((48,50,52,53,55,53,52,50))
        ]
        label=source_label or instrument
        (kwargs["analysis_folder"]/f"{instrument}-{label}-events.json").write_text(
            json.dumps({"events":[dict(row,accepted=True) for row in events]}),
            encoding="utf-8",
        )
        return events
    monkeypatch.setattr(pipeline,"pitched",pitched)
    monkeypatch.setattr(pipeline,"band_guitar_lead_events",
                        lambda path,events,*args,**kwargs:(events,{}))
    return seen


@pytest.mark.parametrize("profile",["band","electronic"])
def test_assisted_generation_and_replay_preserve_other_sources(tmp_path,monkeypatch,profile):
    mix=audio_file(tmp_path/"mix.wav")
    original=audio_file(tmp_path/"original.wav")
    bass=audio_file(tmp_path/"bass.wav",channels=1)
    alternative=audio_file(tmp_path/"alternative.wav",channels=1)
    other=audio_file(tmp_path/"other.wav")
    inputs={path:fingerprint(path) for path in (mix,original,bass,alternative,other)}
    seen=mock_models(monkeypatch,{"guitar":original,"bass":bass,"other":other})
    common=dict(source=mix,quality="balanced",instruments=("guitar","bass"),
                chart_profile=profile,compile=False)
    before=pipeline.generate(Options(**common,output=tmp_path/"before"),lambda _:None)
    seen.clear()
    result=pipeline.generate(
        Options(**common,output=tmp_path/"after",guitar_audio=alternative),
        lambda _:None,
    )
    folder=Path(result["folder"])
    guitar_calls=[row for row in seen if row[0]=="guitar"]
    assert len(guitar_calls)==1
    assert guitar_calls[0][1].name=="guitar.wav"
    selected,_=sf.read(guitar_calls[0][1],dtype="float32",always_2d=True)
    expected,_=sf.read(alternative,dtype="float32",always_2d=True)
    assert np.allclose(selected,expected)
    paths=json.loads((folder/"analysis"/"stems.json").read_text())
    assert fingerprint(paths["guitar-unassisted"])==inputs[original]
    assert fingerprint(paths["bass"])==inputs[bass]
    old=json.loads((Path(before["folder"])/"analysis"/"charts.json").read_text())
    new=json.loads((folder/"analysis"/"charts.json").read_text())
    assert old["bass"]==new["bass"]
    assert "Assisted Guitar:" in (folder/"review.html").read_text(encoding="utf-8")
    assert all(fingerprint(path)==digest for path,digest in inputs.items())
    replay=pipeline.replay_cached(folder,output=tmp_path/"replay",progress=lambda _:None)
    replay_folder=Path(replay["folder"])
    assert (replay_folder/"analysis"/"guitar-source.json").read_bytes()==(
        folder/"analysis"/"guitar-source.json").read_bytes()
    assert "Assisted Guitar:" in (replay_folder/"review.html").read_text(encoding="utf-8")
    sf.write(paths["guitar"],np.zeros_like(selected),44100,subtype="FLOAT")
    with pytest.raises(RuntimeError,match="changed since generation"):
        pipeline.replay_cached(folder,output=tmp_path/"tampered",progress=lambda _:None)


def test_guitar_only_assistance_skips_separation_and_rejects_batch(tmp_path,monkeypatch):
    source=audio_file(tmp_path/"mix.wav")
    guitar=audio_file(tmp_path/"guitar.wav")
    mock_models(monkeypatch,{})
    def no_separator(*args,**kwargs):
        pytest.fail("Assisted guitar-only generation must not run separation")
    monkeypatch.setattr(pipeline,"separate",no_separator)
    options=Options(
        source=source,output=tmp_path/"runs",guitar_audio=guitar,
        instruments=("guitar",),quality="balanced",compile=False,
    )
    result=pipeline.generate(options,lambda _:None)
    assert result["status"]=="draft_ready"
    with pytest.raises(ValueError,match="single-song"):
        pipeline.batch(options)
    options.instruments=("bass",)
    with pytest.raises(ValueError,match="Guitar to be selected"):
        pipeline.generate(options,lambda _:None)


@pytest.mark.parametrize("experimental",[False,True])
def test_concurrent_voice_policy_is_preserved_in_fresh_and_replay(tmp_path,monkeypatch,experimental):
    source=audio_file(tmp_path/"mix.wav")
    mock_models(monkeypatch,{"guitar":source})
    policies=[]
    chord_policies=[]
    original_author=pipeline.author_guitar_phrases
    def author(*args,**kwargs):
        chord_policies.append(kwargs.get("experimental_voice",False))
        return original_author(*args,**kwargs)
    def focus(path,events,beat_period,concurrent_voice=False):
        policies.append(concurrent_voice)
        return events,{}
    monkeypatch.setattr(pipeline,"band_guitar_lead_events",focus)
    monkeypatch.setattr(pipeline,"author_guitar_phrases",author)
    result=pipeline.generate(
        Options(source=source,output=tmp_path/"runs",quality="balanced",
                instruments=("guitar",),chart_profile="band",compile=False,
                experimental_guitar_voice=experimental),
        lambda _:None,
    )
    run=Path(result["folder"])
    replay=pipeline.replay_cached(run,output=tmp_path/"replay",progress=lambda _:None)
    assert policies==[experimental,experimental]
    assert chord_policies==policies
    for folder in (run,Path(replay["folder"])):
        text=(folder/"review.html").read_text(encoding="utf-8")
        assert ("This experiment was rejected by listening review." in text)==experimental
    original_options=(run/"metadata"/"options.json").read_bytes()
    override=pipeline.replay_cached(
        run,output=tmp_path/"override",progress=lambda _:None,
        experimental_guitar_voice=not experimental,
    )
    assert policies==[experimental,experimental,not experimental]
    assert chord_policies==policies
    assert (run/"metadata"/"options.json").read_bytes()==original_options
    overridden=Path(override["folder"])
    settings=json.loads((overridden/"metadata"/"options.json").read_text())
    assert settings["experimental_guitar_voice"] is not experimental
    text=(overridden/"review.html").read_text(encoding="utf-8")
    assert ("This experiment was rejected by listening review." in text) is not experimental
