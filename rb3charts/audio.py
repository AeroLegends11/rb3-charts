from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import numpy as np
import soundfile as sf
from .model import save_json

def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def run_process(args, log, cwd=None):
    log("Running " + Path(str(args[0])).name)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with subprocess.Popen([str(a) for a in args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=flags) as proc:
        for line in proc.stdout:
            if line.strip():
                log(line.rstrip())
        if proc.wait() != 0:
            raise RuntimeError(f"{Path(str(args[0])).name} failed with exit code {proc.returncode}; see generation.log")

def decode(source, destination, log, channels=2, *, overwrite=True):
    import imageio_ffmpeg
    if not overwrite:
        # ffmpeg -n can exit successfully without decoding an existing file.
        with Path(destination).open("xb"):
            pass
    channel_args=["-ac",str(channels)] if channels is not None else []
    run_process([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", source, "-vn", "-ar", "44100", *channel_args, "-c:a", "pcm_f32le", destination], log)
    info = sf.info(destination)
    if info.duration < 2:
        raise ValueError("Audio must be at least two seconds long.")
    return info.duration

def read_mono(path, sr=22050):
    import librosa
    y, native = sf.read(path, dtype="float32", always_2d=True)
    y = np.mean(y, axis=1)
    if native != sr:
        y = librosa.resample(y, orig_sr=native, target_sr=sr)
    return y, sr

def prepare_guitar_audio(source, reference, destination, log, channel=None):
    """Decode an explicit guitar source without estimating or changing its offset."""
    source,reference,destination=map(Path,(source,reference,destination))
    if not source.is_file():
        raise FileNotFoundError(f"Guitar audio not found: {source}")
    if channel not in (None,"left","right"):
        raise ValueError("Guitar channel must be 'left' or 'right'")
    if source.resolve()==destination.resolve() or reference.resolve()==destination.resolve():
        raise ValueError("Assisted guitar output must not overwrite an input")
    selected=destination.with_name(destination.stem+"-channel.wav") if channel else None
    for output in (destination,selected):
        if output is not None and (output.exists() or output.is_symlink()):
            raise FileExistsError(f"Preserving existing assisted guitar output: {output}")
    digest=fingerprint(source)
    decode(source,destination,log,channels=None,overwrite=False)
    expected=sf.info(reference)
    actual=sf.info(destination)
    if actual.channels not in (1,2):
        raise ValueError("Assisted guitar audio must be mono or stereo")
    if actual.samplerate!=expected.samplerate or abs(actual.frames-expected.frames)>1:
        raise ValueError(
            "Guitar audio must cover the full source with the same start and duration "
            f"(source {expected.duration:.6f}s; guitar {actual.duration:.6f}s). "
            "Do not trim or independently pad stems."
        )
    if channel and actual.channels!=2:
        raise ValueError("Explicit left/right selection requires two-channel guitar audio")
    energy=0.0
    peak=0.0
    with sf.SoundFile(destination) as stream:
        output=(sf.SoundFile(selected,mode="x",samplerate=actual.samplerate,
                             channels=1,subtype="FLOAT") if selected else None)
        try:
            for block in stream.blocks(blocksize=262144,dtype="float32",always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError("Guitar audio contains nonfinite samples")
                if channel:
                    block=block[:,0 if channel=="left" else 1]
                energy+=float(np.sum(block.astype(np.float64)**2))
                peak=max(peak,float(np.max(np.abs(block))))
                if output is not None:
                    output.write(block)
        finally:
            if output is not None:
                output.close()
    if energy<=0:
        raise ValueError("Selected guitar audio is silent")
    if selected:
        selected.replace(destination)
    if fingerprint(source)!=digest:
        raise RuntimeError("Guitar audio changed while preparing the assisted source")
    log("Using assisted guitar audio; alignment is user-supplied, not automatically verified")
    return {
        "schema_version":1,
        "mode":"assisted",
        "input_path":str(source.resolve()),
        "input_sha256":digest,
        "channel":channel or "mix",
        "prepared_sha256":fingerprint(destination),
        "sample_rate":actual.samplerate,
        "frames":actual.frames,
        "frame_difference":actual.frames-expected.frames,
        "peak":peak,
        "alignment":"user-supplied source origin; duration checked, offset not inferred",
    }

def _stem_artifacts(wav,folder,expected=None):
    if expected is not None and not isinstance(expected,dict):
        raise RuntimeError(f"Separation cache has an invalid artifact manifest: {folder}")
    reference=sf.info(wav)
    artifacts={}
    for name in ("drums","bass","guitar","piano","vocals","other"):
        path=Path(folder)/f"{name}.wav"
        if not path.is_file():
            raise RuntimeError(f"Separation cache is incomplete: {path}")
        info=sf.info(path)
        if (info.samplerate!=reference.samplerate or info.channels!=reference.channels
                or info.frames!=reference.frames):
            raise RuntimeError(f"Separation cache stem has a different source sample grid: {path}")
        digest=fingerprint(path)
        if expected is not None and (
            not isinstance(expected.get(name),dict) or expected[name].get("sha256")!=digest
        ):
            raise RuntimeError(f"Separation cache stem changed: {path}")
        with sf.SoundFile(path) as stream:
            for block in stream.blocks(blocksize=262144,dtype="float32",always_2d=True):
                if not np.isfinite(block).all():
                    raise RuntimeError(f"Separation cache contains nonfinite samples: {path}")
        artifacts[name]={
            "sha256":digest,"frames":info.frames,
            "sample_rate":info.samplerate,"channels":info.channels,
        }
    return artifacts


def separate(wav, cache, quality, device, log):
    """Use model API and soundfile to avoid Windows torchaudio codec problems."""
    import json
    digest=fingerprint(wav)
    key = digest[:20] + "-" + quality + "-v1"
    folder = Path(cache) / key
    manifest = folder / "complete.json"
    models = ["htdemucs_6s"] + (["htdemucs_ft"] if quality == "precision" else [])
    if manifest.exists():
        payload=json.loads(manifest.read_text(encoding="utf-8"))
        if payload.get("source")!=digest or payload.get("models")!=models:
            raise RuntimeError(f"Separation cache source or model configuration differs: {manifest}")
        expected=payload.get("stem_artifacts")
        integrity=folder/"integrity.json"
        if expected is None and integrity.is_file():
            recorded=json.loads(integrity.read_text(encoding="utf-8"))
            if recorded.get("source")!=digest:
                raise RuntimeError(f"Separation cache integrity record has a different source: {integrity}")
            expected=recorded["stem_artifacts"]
        artifacts=_stem_artifacts(wav,folder,expected)
        if expected is None:
            save_json(integrity,{
                "schema_version":1,"source":digest,"stem_artifacts":artifacts,
                "scope":"legacy cache baseline established after sample-grid/finite checks; historical purity not verified",
            })
            log("Established legacy stem integrity hashes; historical separation quality is not verified")
        log("Reusing cached stems after source, sample-grid, finite-sample and SHA-256 checks")
        return {s: folder/f"{s}.wav" for s in artifacts}
    if folder.exists():
        raise RuntimeError(
            f"Separation cache is unfinished: {folder}. "
            "Preserving its files; use a fresh cache directory or move the unfinished cache before retrying."
        )
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Choose CPU or install the CUDA runtime using Setup.ps1.")
    torch.manual_seed(17)
    import random
    random.seed(17)
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    mix = torch.from_numpy(y.T.copy())
    ref = mix.mean(0)
    mean, std = ref.mean(), ref.std().clamp(min=1e-8)
    normalized = (mix-mean)/std
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise RuntimeError(f"Another separation build already claimed this cache: {folder}") from exc
    paths = {}
    for name in models:
        log(f"Separating {name} on {device}; first run downloads the model weights")
        model = get_model(name)
        if model.samplerate != sr:
            raise ValueError("Unexpected separation sample rate")
        model.eval()
        # pythonw GUI sessions have no stderr; tqdm cannot draw a console bar there.
        with torch.inference_mode():
            result = apply_model(model, normalized[None], device=device, shifts=2 if quality == "precision" else 1, split=True, overlap=0.5 if quality == "precision" else 0.25, progress=sys.stderr is not None)[0].cpu()
        result = result*std + mean
        for i, name_source in enumerate(model.sources):
            # Six-stem guitar/keys plus fine-tuned drums/bass/vocals.
            if name == "htdemucs_ft" and name_source == "other":
                continue
            target = folder / f"{name_source}.wav"
            sf.write(target, result[i].numpy().T, sr, subtype="FLOAT")
            paths[name_source] = target
        del model, result
        if device == "cuda":
            torch.cuda.empty_cache()
    artifacts=_stem_artifacts(wav,folder)
    if fingerprint(wav)!=digest:
        raise RuntimeError(f"Source audio changed during separation: {wav}")
    save_json(manifest, {
        "models":models,"device":device,"source":digest,"quality":quality,
        "seed":17,"shifts":2 if quality=="precision" else 1,
        "overlap":.5 if quality=="precision" else .25,
        "torch":str(torch.__version__),"numpy":np.__version__,
        "stem_artifacts":artifacts,
    })
    return paths

def expose_stems(stems, destination, log):
    """Retain reviewable run-local names without duplicating cached audio."""
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    exposed={}
    for name,source in sorted(stems.items()):
        source=Path(source).resolve()
        if not source.is_file():
            log(f"Stem unavailable for review: {name} ({source})")
            continue
        target=destination/f"{Path(name).name}.wav"
        if target.exists():
            target.unlink()
        try:
            os.link(source,target)
            method="linked"
        except OSError:
            shutil.copy2(source,target)
            method="copied"
        exposed[name]=target
        log(f"Review stem {method}: {target}")
    return exposed

def write_guitar_stereo_views(guitar_stem, destination, log):
    """Expose panned guitar layers without claiming model-level separation."""
    if not guitar_stem:
        return {}
    guitar_stem=Path(guitar_stem)
    if not guitar_stem.is_file():
        log(f"Guitar stem unavailable for stereo review: {guitar_stem}")
        return {}
    info=sf.info(guitar_stem)
    if info.channels<2:
        log("Guitar stem is mono; left/right review views were not created")
        return {}
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    outputs={
        "guitar-left-channel":destination/"guitar-left-channel.wav",
        "guitar-right-channel":destination/"guitar-right-channel.wav",
    }
    with (
        sf.SoundFile(guitar_stem) as source,
        sf.SoundFile(
            outputs["guitar-left-channel"],
            mode="w",
            samplerate=info.samplerate,
            channels=1,
            subtype="FLOAT",
        ) as left,
        sf.SoundFile(
            outputs["guitar-right-channel"],
            mode="w",
            samplerate=info.samplerate,
            channels=1,
            subtype="FLOAT",
        ) as right,
    ):
        for block in source.blocks(
            blocksize=262144,
            dtype="float32",
            always_2d=True,
        ):
            left.write(block[:,0])
            right.write(block[:,1])
    log(
        "Review guitar channels written: "
        f"{outputs['guitar-left-channel']}, "
        f"{outputs['guitar-right-channel']}"
    )
    return outputs

def write_padded_audio(wav, output, lead, tail=3.0):
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    padded = np.pad(y, ((round(lead*sr), round(tail*sr)), (0, 0)))
    peak = float(np.max(np.abs(padded)))
    gain = min(1.0, 0.98 / max(peak, 1e-8))
    sf.write(output, padded*gain, sr, subtype="PCM_24")
    return gain

def detect_chart_profile(stems, genre=""):
    """Choose literal-band or role-based electronic charting from stems."""
    electronic_words=("electronic","electronica","edm","dance","dubstep","house","techno","trance","synth","industrial")
    genre_text=str(genre or "").lower()
    def rms(path):
        if not path or not Path(path).is_file():return 0.0
        total=count=0
        with sf.SoundFile(path) as stream:
            for block in stream.blocks(blocksize=262144,dtype="float32",always_2d=True):
                total+=float(np.sum(block.astype(np.float64)**2))
                count+=block.size
        return float(np.sqrt(total/max(1,count)))
    energies={name:rms(stems.get(name)) for name in ("guitar","piano","other")}
    alternate=max(energies["other"],energies["piano"])
    ratio=energies["guitar"]/max(alternate,1e-8)
    genre_match=next((word for word in electronic_words if word in genre_text),None)
    if energies["guitar"]>=0.003 and ratio>1.8:
        resolved="band"
        reason="isolated guitar energy strongly exceeds synth/other"
    elif alternate>=0.003 and ratio<0.55:
        resolved="electronic"
        reason="synth/other stem energy substantially exceeds guitar"
    elif genre_match:
        resolved="electronic"
        reason=f"ambiguous stem balance resolved by genre '{genre_match}'"
    else:
        resolved="band"
        reason="ambiguous stem balance; conservative literal-instrument fallback"
    return resolved,{"resolved":resolved,"reason":reason,"genre":genre or "","stem_rms":{k:round(v,7) for k,v in energies.items()},"guitar_to_alternate_ratio":round(ratio,4)}
