"""Training examples from an authorized-data manifest.

Manifest: JSON lines, one row per (song, instrument, difficulty):
``{"features": "x.npz", "tokens": "x.npy", "instrument": "bass", "difficulty": "expert",
"split": "train|val|test", "group": "artist-or-author id"}``.
``features`` holds ``mel`` shaped [beats, channels, mels, frames]; ``tokens`` is a
``chart_tokens`` stream. Splits must already be author/artist disjoint; ``check_manifest``
refuses a group that appears in more than one split.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..chart_tokens import BEAT, BOS, EOS, PAD


def read_manifest(path):
    path = Path(path).resolve()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    check_manifest(rows)
    for row in rows:
        for key in ("features", "tokens"):
            value = Path(row[key])
            row[key] = str(value if value.is_absolute() else path.parent/value)
    return rows


def check_manifest(rows):
    seen = {}
    for row in rows:
        for key in ("features", "tokens", "instrument", "difficulty", "split", "group"):
            if key not in row:
                raise ValueError(f"Manifest row missing {key!r}")
        if row["split"] not in ("train", "val", "test"):
            raise ValueError(f"Unknown split {row['split']!r}")
        seen.setdefault(row["group"], set()).add(row["split"])
        for key in ("artist_id", "chart_author_id", "audio_sha256", "chart_sha256"):
            if row.get(key):
                seen.setdefault(key+":"+row[key], set()).add(row["split"])
    leaked = sorted(group for group, splits in seen.items() if len(splits) > 1)
    if leaked:
        raise ValueError(f"Groups appear in more than one split: {leaked[:5]}")


def crop_tokens(tokens, start_beat, beats):
    """Prefix (BOS, instrument, difficulty) plus the events of ``beats`` beats from ``start_beat``."""
    tokens = list(tokens)
    prefix, body = tokens[:3], tokens[3:-1]
    out, beat = [], -1
    for token in body:
        if token == BEAT:
            beat += 1
            if start_beat <= beat < start_beat+beats:
                out.append(BEAT)
        elif start_beat <= beat < start_beat+beats:
            out.append(token)
    # Include the trailing silent beats: EOS means the window ended, not the
    # last attack. Otherwise training and constrained inference disagree.
    out.extend([BEAT] * max(0, beats-out.count(BEAT)))
    return prefix+out+[EOS]


class ChartDataset:
    """Random fixed-length beat windows; every instrument/difficulty row is an example."""

    def __init__(self, rows, window_beats=64, seed=0, cache=False):
        self.rows, self.window, self.seed = rows, window_beats, seed
        self.cache = {} if cache else None

    def _load(self, row):
        key = (str(row["features"]), str(row["tokens"]))
        if self.cache is not None and key in self.cache:
            return self.cache[key]
        with np.load(row["features"]) as archive:
            mel = archive["mel"]
        tokens = np.load(row["tokens"]).tolist()
        if self.cache is not None:
            self.cache[key] = (mel, tokens)
        return mel, tokens

    def __len__(self):
        return len(self.rows)

    def sample(self, index, rng):
        row = self.rows[index % len(self.rows)]
        mel, tokens = self._load(row)
        beats = mel.shape[0]
        start = int(rng.integers(0, max(1, beats-self.window+1)))
        window = mel[start:start+self.window]
        return window.reshape(window.shape[0], -1).astype("float32"), crop_tokens(tokens, start, len(window))


def collate(samples, max_tokens=1024):
    import torch
    if any(len(t) > max_tokens for _, t in samples):
        raise ValueError("Chart window exceeds token capacity; use a smaller window (no silent truncation)")
    beats = max(len(m) for m, _ in samples)
    dim = samples[0][0].shape[1]
    feats = np.zeros((len(samples), beats, dim), "float32")
    mask = np.ones((len(samples), beats), bool)
    toks = np.full((len(samples), min(max_tokens, max(len(t) for _, t in samples))), PAD, "int64")
    for i, (m, t) in enumerate(samples):
        feats[i, :len(m)] = m
        mask[i, :len(m)] = False
        toks[i, :len(t[:max_tokens])] = t[:max_tokens]
    return torch.from_numpy(feats), torch.from_numpy(mask), torch.from_numpy(toks)
