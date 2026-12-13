"""Build training examples: beat-aligned mel features and chart token streams.

Rows are only added with an explicit permission record, a group id and hashes;
see docs/PER_INSTRUMENT_MODEL_DESIGN.md for the authorization checklist.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..chart_tokens import encode_chart
from ..model import Note, TempoMap

CHANNELS = ("mix", "drums", "bass", "guitar", "piano", "other")
SR, HOP, N_MELS, FRAMES_PER_BEAT = 22050, 512, 80, 32


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def beat_mel(channels: dict[str, np.ndarray], beats: list[float]) -> np.ndarray:
    """Log-mel per channel, one shared dB reference, resampled to ``FRAMES_PER_BEAT`` per beat.

    ``channels`` maps channel names (missing ones become silence) to mono audio at ``SR``.
    Returns float32 ``[beats, channels, N_MELS, FRAMES_PER_BEAT]`` scaled to [-1, 1].
    """
    import librosa
    length = max(len(y) for y in channels.values())
    db = []
    for name in CHANNELS:
        y = channels.get(name)
        y = np.zeros(length, "float32") if y is None else np.pad(y, (0, length-len(y)))
        power = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=HOP, n_mels=N_MELS)
        db.append(librosa.power_to_db(power, ref=1.0, top_db=None))
    db = np.stack(db)                      # [C, mels, frames]
    reference = float(db.max())
    db = np.clip(db-reference, -80.0, 0.0)/40.0+1.0   # -80..0 dB -> -1..1
    frame_times = librosa.frames_to_time(np.arange(db.shape[2]), sr=SR, hop_length=HOP)
    beats = np.asarray(beats, float)
    out = np.empty((len(beats)-1, len(CHANNELS), N_MELS, FRAMES_PER_BEAT), "float32")
    for i in range(len(beats)-1):
        grid = np.linspace(beats[i], beats[i+1], FRAMES_PER_BEAT, endpoint=False)
        idx = np.clip(np.searchsorted(frame_times, grid), 0, db.shape[2]-1)
        out[i] = db[:, :, idx]
    return out


def chart_tokens_from_midi(midi_path, instrument, difficulty) -> list[int]:
    """Token stream in beat units from a Rock Band style MIDI (tick/beat positions)."""
    from ..reference import read_five_lane
    attacks = read_five_lane(midi_path).get(instrument, {}).get(difficulty, [])
    if not attacks:
        raise ValueError(f"No {instrument}/{difficulty} notes in {midi_path}")
    last = max(a["beat"]+a["duration_beats"] for a in attacks)
    identity = TempoMap([float(i) for i in range(int(last)+3)])
    notes = [Note(a["beat"], a["beat"]+a["duration_beats"], tuple(sorted(a["lanes"]))) for a in attacks]
    return encode_chart(notes, identity, instrument, difficulty)


def add_example(folder, name, features, tokens, *, instrument, difficulty, split, group,
                permission, audio_path, chart_path):
    """Write ``features``/``tokens`` and append a manifest row. ``permission`` is required text."""
    if not str(permission).strip():
        raise ValueError("A written permission reference is required for every training pair")
    folder = Path(folder).resolve()
    (folder/"data").mkdir(parents=True, exist_ok=True)
    feature_path, token_path = folder/"data"/f"{name}.npz", folder/"data"/f"{name}.npy"
    if feature_path.exists() or token_path.exists():
        raise FileExistsError(f"Preserving existing example {name}")
    np.savez_compressed(feature_path, mel=features)
    np.save(token_path, np.asarray(tokens, "int64"))
    row = {"features": str(feature_path.relative_to(folder)), "tokens": str(token_path.relative_to(folder)), "instrument": instrument,
           "difficulty": difficulty, "split": split, "group": group, "permission": permission,
           "audio_sha256": sha256(audio_path), "chart_sha256": sha256(chart_path), "beats": int(features.shape[0])}
    with (folder/"manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row)+"\n")
    return {**row, "features": str(feature_path), "tokens": str(token_path)}
