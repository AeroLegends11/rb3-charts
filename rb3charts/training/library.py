"""Turn a personal library of audio + Rock Band style chart MIDI pairs into training examples.

Pairs are listed in a CSV (see docs/LOCAL_HANDOFF.md). Everything stays local; the manifest
records provenance per source so one source can be removed and the model retrained.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from ..reference import read_five_lane
from .build import SR, add_example, beat_mel, chart_tokens_from_midi
from .slakh import midi_beats

REQUIRED = ("audio", "chart", "artist", "title", "permission")


def split_for(artist: str, val=0.1, test=0.1) -> str:
    """Deterministic artist-level split so no artist appears in two splits."""
    value = int(hashlib.sha256(artist.strip().lower().encode()).hexdigest()[:8], 16)/0xFFFFFFFF
    return "test" if value < test else "val" if value < test+val else "train"


def read_pairs(csv_path):
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows, 2):
        missing = [k for k in REQUIRED if not (row.get(k) or "").strip()]
        if missing:
            raise ValueError(f"{csv_path} row {i}: missing {', '.join(missing)}")
    return rows


def sync_offset(y, chart_times, search=0.3, step=0.01):
    """Best shift (seconds) of the chart against the audio onset envelope; 0 means already in sync."""
    import librosa
    hop = 256
    envelope = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop)
    frame = hop/SR
    chart_times = np.asarray(chart_times, float)
    chart_times = chart_times[chart_times < len(envelope)*frame-search]
    if len(chart_times) < 20:
        return None, 0.0
    scores = {}
    for shift in np.arange(-search, search+step/2, step):
        idx = np.clip(np.round((chart_times+shift)/frame).astype(int), 0, len(envelope)-1)
        scores[round(float(shift), 3)] = float(envelope[idx].mean())
    best = max(scores, key=scores.get)
    return best, scores[best]/(float(np.mean(list(scores.values())))+1e-9)


def build_library(csv_path, folder, *, work=None, instruments=("bass", "guitar", "keys"),
                  difficulty="expert", max_sync_error=0.04, log=print):
    from ..audio import decode, read_mono, separate
    folder = Path(folder)
    work = Path(work or folder/"work")
    work.mkdir(parents=True, exist_ok=True)
    added, skipped = [], []
    for row in read_pairs(csv_path):
        title = f"{row['artist']} - {row['title']}"
        try:
            charts = read_five_lane(row["chart"])
            wanted = [i for i in instruments if charts.get(i, {}).get(difficulty)]
            if not wanted:
                raise ValueError("chart has none of the requested instruments")
            key = hashlib.sha256(Path(row["audio"]).read_bytes()[:1 << 20]).hexdigest()[:12]
            wav = work/f"{key}.wav"
            if not wav.exists():
                decode(row["audio"], str(wav), log)
            stems = separate(wav, work/"stems", "standard", "auto", log)
            mix, _ = read_mono(wav, SR)
            channels = {name: read_mono(path, SR)[0] for name, path in stems.items() if name != "vocals"}
            channels["mix"] = mix
            offset = float(row.get("offset_seconds") or 0)
            beats = [t+offset for t in midi_beats(row["chart"], len(mix)/SR-offset)]
            # Confirm the chart really lines up with the audio before spending training time on it.
            attacks = charts[wanted[0]][difficulty]
            times = [np.interp(a["beat"], np.arange(len(beats)), beats) for a in attacks]
            shift, ratio = sync_offset(mix, times)
            if shift is None or abs(shift) > max_sync_error or ratio < 1.05:
                raise ValueError(f"sync check failed (best shift {shift}, ratio {ratio:.2f}); set offset_seconds")
            mel = beat_mel(channels, beats)
            group, split = row["artist"].strip().lower(), split_for(row["artist"])
            for instrument in wanted:
                tokens = chart_tokens_from_midi(row["chart"], instrument, difficulty)
                added.append(add_example(
                    folder, f"{key}-{instrument}", mel, tokens, instrument=instrument, difficulty=difficulty,
                    split=split, group=group, permission=row["permission"],
                    audio_path=row["audio"], chart_path=row["chart"]))
            log(f"added {title}: {', '.join(wanted)} ({split})")
        except Exception as exc:  # keep going: one bad pair must not stop a long run
            skipped.append((title, str(exc)))
            log(f"skipped {title}: {exc}")
    return added, skipped


def main():
    import argparse
    p = argparse.ArgumentParser(description="Build training examples from a CSV of audio/chart pairs")
    p.add_argument("pairs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--max-sync-error", type=float, default=0.04)
    args = p.parse_args()
    added, skipped = build_library(args.pairs, args.out, max_sync_error=args.max_sync_error)
    print(f"{len(added)} examples added, {len(skipped)} songs skipped")


if __name__ == "__main__":
    main()
