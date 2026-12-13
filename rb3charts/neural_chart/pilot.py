"""Build a bounded BabySlakh smoke dataset using an existing validated split manifest.

Synthetic audio and rule-derived lanes test plumbing, not human chart quality.
The test split is never included in this development smoke run.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from ..chart_tokens import encode_chart
from ..datasets import validate_dataset_manifest
from ..model import TempoMap
from .build import CHANNELS, SR, add_example, beat_mel, sha256
from .data import crop_tokens, read_manifest
from .midi_lanes import LANE_RULES_VERSION, map_to_lanes, read_midi_notes
from .slakh import CLASS_TO_CHANNEL, CLASS_TO_INSTRUMENT, midi_beats


def complete_beat_grid(grid, duration, beats):
    """Keep complete source beats only; never pad a target beyond its audio."""
    return [t for t in grid if t <= duration][:beats+1]


def build_pilot(root, manifest, output, beats=16, per_split=1):
    import librosa
    root, manifest, output = Path(root), Path(manifest), Path(output)
    if output.exists():
        raise FileExistsError(f"Preserving existing dataset: {output}")
    if beats < 2 or per_split < 1:
        raise ValueError("Need at least two beats and one track per development split")
    validation = validate_dataset_manifest(manifest, verify_hashes=True)
    source = json.loads(manifest.read_text(encoding="utf-8"))
    chosen, counts = [], defaultdict(int)
    for row in sorted(source["items"], key=lambda r: r["song_id"]):
        split = row["split"]
        if split not in ("train", "validation") or counts[split] >= per_split:
            continue
        track_name = row["song_id"].removeprefix("babyslakh-")
        track = root/track_name
        if not track.is_dir():
            raise ValueError(f"Missing source track {track}")
        chosen.append((row, track))
        counts[split] += 1
    if set(counts) != {"train", "validation"}:
        raise ValueError("Existing manifest must supply both train and validation")
    output.mkdir(parents=True)
    evidence = []
    for source_row, track in chosen:
        metadata = yaml.safe_load((track/"metadata.yaml").read_text(encoding="utf-8"))
        if source_row["artist_id"] != "slakh:"+str(metadata["UUID"]):
            raise ValueError("Track UUID does not match the validated source manifest")
        mix = track/"mix.wav"
        audio_duration = sf.info(mix).duration
        grid = complete_beat_grid(midi_beats(track/"all_src.mid", audio_duration), audio_duration, beats)
        if len(grid) < 3:
            raise ValueError("Insufficient source beats")
        duration = grid[-1]
        channels = defaultdict(list)
        notes = defaultdict(list)
        omitted = []
        inputs = {"metadata.yaml": sha256(track/"metadata.yaml"), "mix.wav": sha256(mix),
                  "all_src.mid": sha256(track/"all_src.mid")}
        for stem, info in metadata["stems"].items():
            audio, midi = track/"stems"/(stem+".wav"), track/"MIDI"/(stem+".mid")
            if not audio.is_file():
                if "integrated_loudness" not in info and not info.get("audio_rendered"):
                    omitted.append({"stem": stem, "reason": "metadata has no rendered loudness and audio is absent",
                                    "midi_present": midi.is_file()})
                    continue
                raise ValueError(f"Missing stem audio: {audio}")
            inputs[str(audio.relative_to(track))] = sha256(audio)
            y, _ = librosa.load(audio, sr=SR, mono=True, duration=duration)
            cls = info.get("inst_class")
            channel = "piano" if cls == "Organ" else CLASS_TO_CHANNEL.get(cls, "other")
            channels[channel].append(y)
            instrument = CLASS_TO_INSTRUMENT.get(cls)
            if instrument and not midi.is_file():
                raise ValueError(f"Missing target MIDI: {midi}")
            if instrument:
                inputs[str(midi.relative_to(track))] = sha256(midi)
                notes[instrument].extend(read_midi_notes(midi))
        mix_audio, _ = librosa.load(mix, sr=SR, mono=True, duration=duration)
        length = len(mix_audio)
        audio_channels = {"mix": mix_audio}
        for name, arrays in channels.items():
            audio_channels[name] = sum(np.pad(y[:length], (0, max(0, length-len(y)))) for y in arrays)
        rendered_sum = sum(y for name, y in audio_channels.items() if name != "mix").astype("float64")
        gain = float(np.dot(rendered_sum, mix_audio)/max(1e-20, np.dot(rendered_sum, rendered_sum)))
        residual = float(np.linalg.norm(mix_audio-rendered_sum*gain)/max(1e-20, np.linalg.norm(mix_audio)))
        if residual > .05:
            raise ValueError(f"Rendered stems do not reconstruct {track.name} mix: relative residual {residual}")
        features = beat_mel(audio_channels, grid)
        identity = TempoMap([float(i) for i in range(len(grid)+2)])
        split = "val" if source_row["split"] == "validation" else "train"
        for instrument in ("bass", "guitar", "keys"):
            pitched = notes[instrument]
            # Select source attacks in the declared window before weak mapping.
            pitched = [(s, min(e, len(grid)-1), p) for s, e, p in pitched if 0 <= s < len(grid)-1]
            lanes = map_to_lanes(pitched, instrument)
            tokens = crop_tokens(encode_chart(lanes, identity, instrument, "expert"), 0, len(grid)-1)
            add_example(output, track.name+"-"+instrument, features, tokens,
                instrument=instrument, difficulty="expert", split=split, group=source_row["artist_id"],
                permission="Existing validated BabySlakh manifest; synthetic weak labels "+LANE_RULES_VERSION,
                audio_path=mix, chart_path=track/"all_src.mid")
        evidence.append({"song_id": source_row["song_id"], "split": split, "group": source_row["artist_id"],
                         "source_seconds": [0, duration], "beat_times_seconds": list(grid),
                         "audio_path": str(mix.resolve()), "beats": len(grid)-1, "input_hashes": inputs})
        evidence[-1]["omitted_unrendered_stems"] = omitted
        evidence[-1]["mix_reconstruction"] = {"relative_residual": residual, "stem_sum_gain": gain, "maximum_residual": .05}
    rows = read_manifest(output/"manifest.jsonl")
    report = {"purpose": "bounded_synthetic_smoke_only", "source_manifest_sha256": sha256(manifest),
              "source_validation": validation, "lane_rules": LANE_RULES_VERSION,
              "feature_recipe": {"sample_rate": SR, "channels": CHANNELS},
              "tracks": evidence, "rows": len(rows), "test_split_used": False}
    (output/"provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--beats", type=int, default=16)
    p.add_argument("--per-split", type=int, default=1)
    a = p.parse_args()
    report = build_pilot(a.root, a.manifest, a.output, a.beats, a.per_split)
    print(json.dumps({"rows": report["rows"], "tracks": len(report["tracks"]), "test_split_used": False}))


if __name__ == "__main__":
    main()
