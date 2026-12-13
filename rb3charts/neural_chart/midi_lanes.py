"""Deterministic MIDI-to-five-lane mapping for openly licensed aligned MIDI (e.g. Slakh2100).

Rule version ``LANE_RULES_VERSION`` is recorded with each example. Pitch maps to
a lane by rank inside the 10th-90th percentile of the surrounding window, so a
transposed riff keeps its shape. This is a weak-label generator for pretraining,
not a substitute for human-authored charts.
"""
from __future__ import annotations

import numpy as np

from ..chart_tokens import LANES, encode_chart
from ..model import Note, TempoMap

LANE_RULES_VERSION = "midi-lanes-1"
MIN_GAP_BEATS = .25
WINDOW_BEATS = 16
MAX_CHORD = {"guitar": 2, "keys": 2, "bass": 1}


def read_midi_notes(path, track_index=None):
    """(start_beat, end_beat, pitch) from a MIDI file; one track or all merged."""
    import mido
    midi = mido.MidiFile(path)
    tracks = [midi.tracks[track_index]] if track_index is not None else midi.tracks
    notes = []
    for track in tracks:
        absolute, active = 0, {}
        for message in track:
            absolute += message.time
            if message.type == "note_on" and message.velocity:
                active.setdefault(message.note, []).append(absolute)
            elif message.type in ("note_off", "note_on"):
                starts = active.get(message.note)
                if starts:
                    start = starts.pop(0)
                    notes.append((start/midi.ticks_per_beat, absolute/midi.ticks_per_beat, message.note))
    return sorted(notes)


def map_to_lanes(midi_notes, instrument):
    """Map pitched notes to five-lane ``Note`` objects measured in beats."""
    if instrument not in MAX_CHORD:
        raise ValueError(f"Unsupported instrument {instrument!r}")
    groups = []
    for start, end, pitch in sorted(midi_notes):
        if groups and abs(start-groups[-1][0][0]) < 1e-6:
            groups[-1].append((start, end, pitch))
        else:
            groups.append([(start, end, pitch)])
    starts = np.array([g[0][0] for g in groups])
    result, last_start, last_lane = [], -1e9, None
    for group in groups:
        start = group[0][0]
        if start-last_start < MIN_GAP_BEATS:
            continue
        near = [p for g, s in zip(groups, starts) if abs(s-start) <= WINDOW_BEATS for _, _, p in g]
        low, high = np.percentile(near, 10), np.percentile(near, 90)
        if high-low < LANES:
            middle = (high+low)/2
            low, high = middle-LANES/2, middle+LANES/2
        pitches = sorted({p for _, _, p in group})
        keep = [pitches[0]] if MAX_CHORD[instrument] == 1 else ([pitches[0], pitches[-1]] if len(pitches) > 1 else pitches)
        lanes = sorted({int(np.clip(np.floor((p-low)/(high-low)*LANES), 0, LANES-1)) for p in keep})
        if last_lane is not None and len(lanes) == 1 and abs(lanes[0]-last_lane) > 2 and start-last_start < 1:
            lanes = [last_lane+2*(1 if lanes[0] > last_lane else -1)]
        end = max(e for _, e, _ in group)
        result.append(Note(start, max(end, start+.05), tuple(lanes)))
        last_start, last_lane = start, (lanes[0] if len(lanes) == 1 else None)
    return result


def midi_to_tokens(path, instrument, difficulty="expert", track_index=None):
    notes = map_to_lanes(read_midi_notes(path, track_index), instrument)
    if not notes:
        raise ValueError(f"No notes in {path}")
    identity = TempoMap([float(i) for i in range(int(max(n.end for n in notes))+3)])
    return encode_chart(notes, identity, instrument, difficulty)
