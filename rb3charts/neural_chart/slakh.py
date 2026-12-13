"""Slakh2100 adapter (CC BY 4.0): aligned stems + MIDI to training examples.

Layout: ``<root>/{train,validation,test}/TrackNNNNN/{mix.flac, stems/SNN.flac,
MIDI/SNN.mid, metadata.yaml}``. Slakh's own split is kept (``validation`` maps to
``val``). Audio is synthesized, so use as pretraining before real recordings.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .build import CHANNELS, SR, add_example, beat_mel
from .midi_lanes import LANE_RULES_VERSION, midi_to_tokens

SPLITS = {"train": "train", "validation": "val", "test": "test"}
CLASS_TO_INSTRUMENT = {"Bass": "bass", "Guitar": "guitar", "Piano": "keys", "Organ": "keys"}
CLASS_TO_CHANNEL = {"Drums": "drums", "Bass": "bass", "Guitar": "guitar", "Piano": "piano"}


def _load(path):
    import librosa
    return librosa.load(path, sr=SR, mono=True)[0]


def _mixed(paths):
    audio = [_load(p) for p in paths]
    length = max(len(a) for a in audio)
    return sum(np.pad(a, (0, length-len(a))) for a in audio)


def track_beats(mix_path, seconds_per_beat_hint=None):
    """Uniform beat grid from the track's MIDI tempo is not stored in audio; use constant 120 BPM
    unless the caller supplies a hint. Slakh MIDI uses its own tempo map; see ``midi_beats``."""
    import soundfile as sf
    duration = sf.info(mix_path).duration
    spb = seconds_per_beat_hint or .5
    return [i*spb for i in range(int(duration/spb)+1)]


def midi_beats(midi_path, duration):
    """Beat times in seconds from the MIDI's tempo map (so beats match the rendered audio)."""
    import mido
    midi = mido.MidiFile(midi_path)
    changes, tick, tempo = [], 0, 500000
    for message in mido.merge_tracks(midi.tracks):
        tick += message.time
        if message.type == "set_tempo":
            changes.append((tick, message.tempo))
    changes = changes or [(0, tempo)]
    beats, seconds, last_tick, tempo = [0.0], 0.0, 0, changes[0][1] if changes[0][0] == 0 else 500000
    index = 0
    tick_limit = int(duration*1e6/min(t for _, t in changes)*midi.ticks_per_beat)+midi.ticks_per_beat
    for beat_tick in range(midi.ticks_per_beat, tick_limit, midi.ticks_per_beat):
        while index < len(changes) and changes[index][0] < beat_tick:
            ct, new = changes[index]
            if ct > last_tick:
                seconds += (ct-last_tick)/midi.ticks_per_beat*tempo/1e6
                last_tick = ct
            tempo = new
            index += 1
        seconds += (beat_tick-last_tick)/midi.ticks_per_beat*tempo/1e6
        last_tick = beat_tick
        beats.append(seconds)
        if seconds > duration:
            break
    return beats


def build_slakh(root, folder, instruments=("bass", "guitar", "keys"), limit=None, difficulty="expert"):
    import yaml
    root = Path(root)
    done = 0
    rows = []
    for split_dir, split in SPLITS.items():
        for track in sorted((root/split_dir).glob("Track*")):
            if limit is not None and done >= limit:
                return rows
            meta = yaml.safe_load((track/"metadata.yaml").read_text(encoding="utf-8"))["stems"]
            channel_paths = {name: [] for name in CHANNELS if name != "mix"}
            targets = []
            for stem, info in meta.items():
                audio = track/"stems"/f"{stem}.flac"
                if not audio.is_file():
                    continue
                cls = info.get("inst_class")
                channel_paths[CLASS_TO_CHANNEL.get(cls, "other")].append(audio)
                if CLASS_TO_INSTRUMENT.get(cls) in instruments and (track/"MIDI"/f"{stem}.mid").is_file():
                    targets.append((CLASS_TO_INSTRUMENT[cls], track/"MIDI"/f"{stem}.mid"))
            if not targets:
                continue
            channels = {name: _mixed(paths) for name, paths in channel_paths.items() if paths}
            channels["mix"] = _mixed(sum(channel_paths.values(), []))
            first_midi = targets[0][1]
            beats = midi_beats(first_midi, len(channels["mix"])/SR)
            mel = beat_mel(channels, beats)
            for instrument, midi_path in targets:
                try:
                    tokens = midi_to_tokens(midi_path, instrument, difficulty)
                except ValueError:
                    continue
                rows.append(add_example(
                    folder, f"{track.name}-{midi_path.stem}", mel, tokens, instrument=instrument, difficulty=difficulty,
                    split=split, group=track.name, permission=f"Slakh2100 CC BY 4.0; lane rules {LANE_RULES_VERSION}",
                    audio_path=track/"mix.flac", chart_path=midi_path))
            done += 1
    return rows
