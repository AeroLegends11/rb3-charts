import builtins
import json
import sys
import types

import numpy as np
import pytest
import soundfile as sf

from rb3charts.audio import fingerprint, separate
from rb3charts.model import save_json


NAMES=("drums","bass","guitar","piano","vocals","other")


def cache_fixture(tmp_path):
    source=tmp_path/"source.wav"
    audio=np.column_stack((np.linspace(-.2,.2,4096),np.linspace(.1,-.1,4096)))
    sf.write(source,audio,44100,subtype="FLOAT")
    cache=tmp_path/"cache"
    folder=cache/(fingerprint(source)[:20]+"-balanced-v1")
    folder.mkdir(parents=True)
    for name in NAMES:
        sf.write(folder/f"{name}.wav",audio/6,44100,subtype="FLOAT")
    save_json(folder/"complete.json",{
        "source":fingerprint(source),"models":["htdemucs_6s"],"device":"cpu",
    })
    return source,cache,folder


def test_legacy_cache_reuse_needs_no_models_and_detects_later_changes(tmp_path,monkeypatch):
    source,cache,folder=cache_fixture(tmp_path)
    original_import=builtins.__import__
    def no_models(name,*args,**kwargs):
        if name=="torch" or name.startswith("demucs"):
            pytest.fail("A valid cache must not load model libraries")
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,"__import__",no_models)
    messages=[]
    paths=separate(source,cache,"balanced","auto",messages.append)
    assert set(paths)==set(NAMES)
    assert (folder/"integrity.json").is_file()
    assert any("legacy stem integrity" in message for message in messages)
    original,_=sf.read(folder/"bass.wav",dtype="float32")
    sf.write(folder/"guitar.wav",original*.5,44100,subtype="FLOAT")
    changed=fingerprint(folder/"guitar.wav")
    with pytest.raises(RuntimeError,match="stem changed"):
        separate(source,cache,"balanced","auto",messages.append)
    assert fingerprint(folder/"guitar.wav")==changed


@pytest.mark.parametrize("problem",["missing","grid","nonfinite","source","unfinished"])
def test_invalid_cache_is_rejected_without_overwriting_audio(tmp_path,problem):
    source,cache,folder=cache_fixture(tmp_path)
    guitar=folder/"guitar.wav"
    if problem=="missing":
        (folder/"vocals.wav").unlink()
    elif problem=="grid":
        sf.write(guitar,np.zeros((100,2)),44100,subtype="FLOAT")
    elif problem=="nonfinite":
        sf.write(guitar,np.full((4096,2),np.nan),44100,subtype="FLOAT")
    elif problem=="source":
        payload=json.loads((folder/"complete.json").read_text())
        payload["source"]="0"*64
        save_json(folder/"complete.json",payload)
    else:
        (folder/"complete.json").unlink()
    digest=fingerprint(guitar)
    with pytest.raises(RuntimeError,match={
        "missing":"incomplete","grid":"sample grid","nonfinite":"nonfinite",
        "source":"source or model","unfinished":"unfinished",
    }[problem]):
        separate(source,cache,"balanced","cpu",lambda _:None)
    assert fingerprint(guitar)==digest


@pytest.mark.parametrize("windowless", [False, True])
def test_fresh_separation_records_artifact_hashes_before_cache_reuse(tmp_path,monkeypatch,windowless):
    import torch
    source=tmp_path/"source.wav"
    sf.write(source,np.column_stack((np.linspace(-.2,.2,4096),np.linspace(.1,-.1,4096))),
             44100,subtype="FLOAT")
    calls=[]
    class Model:
        samplerate=44100
        sources=NAMES
        def eval(self):
            return self
    def get_model(name):
        calls.append(name)
        return Model()
    package=types.ModuleType("demucs")
    package.__path__=[]
    pretrained=types.ModuleType("demucs.pretrained")
    pretrained.get_model=get_model
    apply=types.ModuleType("demucs.apply")
    if windowless:
        monkeypatch.setattr(sys, "stderr", None)
    def apply_model(model,audio,**kwargs):
        assert kwargs["progress"] is (not windowless)
        return audio[:,None].repeat(1,6,1,1)/6
    apply.apply_model=apply_model
    for name,module in (("demucs",package),("demucs.pretrained",pretrained),("demucs.apply",apply)):
        monkeypatch.setitem(sys.modules,name,module)
    cache=tmp_path/"cache"
    paths=separate(source,cache,"balanced","cpu",lambda _:None)
    manifest=json.loads((paths["guitar"].parent/"complete.json").read_text())
    assert manifest["seed"]==17
    assert manifest["stem_artifacts"]["guitar"]["sha256"]==fingerprint(paths["guitar"])
    assert separate(source,cache,"balanced","cpu",lambda _:None)==paths
    assert calls==["htdemucs_6s"]
