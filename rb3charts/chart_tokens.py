"""Beat-aligned token grammar for five-lane charts (guitar, bass, keys).

Independent design: one stream per instrument and difficulty. Each beat opens
with BEAT, then events as ``POS`` (tick within the beat), ``NOTE`` (lane
bitmask) and an optional ``SUS`` (log-spaced sustain bucket). Timing converts
through the shared TempoMap, so decoding stays in source-audio seconds.
"""
from __future__ import annotations

import numpy as np

from .model import Note, TempoMap

TICKS_PER_BEAT = 48
LANES = 5
INSTRUMENTS = ("guitar", "bass", "keys")
DIFFICULTIES = ("easy", "medium", "hard", "expert")
SUSTAIN_BUCKETS = tuple(int(round(12*2**(i/2))) for i in range(12))  # 12..~540 ticks

PAD, BOS, EOS, BEAT = 0, 1, 2, 3
INSTRUMENT_BASE = 4
DIFFICULTY_BASE = INSTRUMENT_BASE+len(INSTRUMENTS)
POS_BASE = DIFFICULTY_BASE+len(DIFFICULTIES)
NOTE_BASE = POS_BASE+TICKS_PER_BEAT
SUS_BASE = NOTE_BASE+(2**LANES-1)
VOCAB_SIZE = SUS_BASE+len(SUSTAIN_BUCKETS)


def sustain_bucket(ticks: int) -> int | None:
    """Nearest bucket for a hold, or None for a tap shorter than the first bucket."""
    if ticks < SUSTAIN_BUCKETS[0]*.75:
        return None
    return int(np.argmin([abs(np.log(ticks/size)) for size in SUSTAIN_BUCKETS]))


def encode_chart(notes: list[Note], tempo: TempoMap, instrument: str, difficulty: str) -> list[int]:
    if instrument not in INSTRUMENTS or difficulty not in DIFFICULTIES:
        raise ValueError(f"Unsupported instrument/difficulty: {instrument}/{difficulty}")
    tokens = [BOS, INSTRUMENT_BASE+INSTRUMENTS.index(instrument), DIFFICULTY_BASE+DIFFICULTIES.index(difficulty)]
    events = {}
    for note in sorted(notes, key=lambda n: n.start):
        if not note.lanes or any(not 0 <= lane < LANES for lane in note.lanes):
            raise ValueError(f"Lane outside 0-{LANES-1}: {note.lanes}")
        start = int(round(tempo.beat_at(note.start)*TICKS_PER_BEAT))
        end = int(round(tempo.beat_at(note.end)*TICKS_PER_BEAT))
        # Two attacks sharing a tick are one chord shape in this grammar.
        mask = sum(1 << lane for lane in set(note.lanes))
        old = events.get(start)
        events[start] = ((old[0] | mask), max(old[1], end-start)) if old else (mask, end-start)
    current_beat = -1
    for start in sorted(events):
        beat, tick = divmod(start, TICKS_PER_BEAT)
        while current_beat < beat:
            current_beat += 1
            tokens.append(BEAT)
        mask, length = events[start]
        tokens += [POS_BASE+tick, NOTE_BASE+mask-1]
        bucket = sustain_bucket(length)
        if bucket is not None:
            tokens.append(SUS_BASE+bucket)
    tokens.append(EOS)
    return tokens


def decode_chart(tokens: list[int], tempo: TempoMap) -> tuple[list[Note], str, str]:
    """Return (notes, instrument, difficulty); raises ValueError on malformed streams."""
    if len(tokens) < 4 or tokens[0] != BOS or tokens[-1] != EOS:
        raise ValueError("Token stream must start with BOS and end with EOS")
    instrument_id, difficulty_id = tokens[1]-INSTRUMENT_BASE, tokens[2]-DIFFICULTY_BASE
    if not (0 <= instrument_id < len(INSTRUMENTS) and 0 <= difficulty_id < len(DIFFICULTIES)):
        raise ValueError("Malformed instrument/difficulty prefix")
    beat = -1
    position = None
    notes: list[Note] = []
    for token in tokens[3:-1]:
        if token == BEAT:
            beat += 1
            position = None
        elif POS_BASE <= token < NOTE_BASE:
            if beat < 0:
                raise ValueError("POS before first BEAT")
            position = beat*TICKS_PER_BEAT+(token-POS_BASE)
        elif NOTE_BASE <= token < SUS_BASE:
            if position is None:
                raise ValueError("NOTE without POS")
            mask = token-NOTE_BASE+1
            lanes = tuple(lane for lane in range(LANES) if mask >> lane & 1)
            start = tempo.seconds_at(position/TICKS_PER_BEAT)
            notes.append(Note(start, tempo.seconds_at((position+SUSTAIN_BUCKETS[0]//2)/TICKS_PER_BEAT), lanes))
            position = None
        elif SUS_BASE <= token < VOCAB_SIZE:
            if not notes:
                raise ValueError("SUS without NOTE")
            ticks = SUSTAIN_BUCKETS[token-SUS_BASE]
            first = tempo.beat_at(notes[-1].start)
            notes[-1].end = tempo.seconds_at(first+ticks/TICKS_PER_BEAT)
        else:
            raise ValueError(f"Unexpected token {token}")
    return notes, INSTRUMENTS[instrument_id], DIFFICULTIES[difficulty_id]
