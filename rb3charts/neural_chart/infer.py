"""Grammar-constrained sliding-window sampling from a trained chart model."""
from __future__ import annotations

import numpy as np
import torch

from ..chart_tokens import (BEAT, BOS, DIFFICULTIES, DIFFICULTY_BASE, EOS, INSTRUMENTS, INSTRUMENT_BASE, NOTE_BASE,
                            POS_BASE, SUS_BASE, TICKS_PER_BEAT, VOCAB_SIZE, decode_chart)
from ..model import Note, TempoMap
from .model import ChartModel


def load_model(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    model = ChartModel(**state["config"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def allowed_tokens(history, beats_so_far, window_beats):
    """Token ids valid after ``history`` (body only, no prefix)."""
    allowed = np.zeros(VOCAB_SIZE, bool)
    last = history[-1] if history else None
    done = beats_so_far >= window_beats
    if last is None or last == BEAT or SUS_BASE <= last:
        pass_pos = last is not None and last != BEAT
        if not done:
            allowed[BEAT] = True
        if last == BEAT or last is None:
            allowed[POS_BASE:NOTE_BASE] = beats_so_far > 0
        if pass_pos:
            last_pos = next((t for t in reversed(history) if POS_BASE <= t < NOTE_BASE), None)
            if last_pos is not None and last_pos-POS_BASE+1 < TICKS_PER_BEAT and beats_so_far > 0:
                allowed[last_pos+1:NOTE_BASE] = True
        if done:
            allowed[EOS] = True
        allowed[EOS] |= done
    elif POS_BASE <= last < NOTE_BASE:
        allowed[NOTE_BASE:SUS_BASE] = True
    else:  # NOTE
        allowed[SUS_BASE:VOCAB_SIZE] = True
        if not done:
            allowed[BEAT] = True
        last_pos = next((t for t in reversed(history) if POS_BASE <= t < NOTE_BASE), None)
        if last_pos is not None and last_pos-POS_BASE+1 < TICKS_PER_BEAT and beats_so_far > 0:
            allowed[last_pos+1:NOTE_BASE] = True
        allowed[EOS] = done
    if not allowed.any():
        allowed[EOS] = True
    return allowed


def _sample(logits, allowed, temperature, top_p, rng):
    logits = logits.astype("float64").copy()
    logits[~allowed] = -np.inf
    probs = np.exp((logits-logits.max())/max(temperature, 1e-4))
    probs /= probs.sum()
    order = np.argsort(-probs)
    keep = np.cumsum(probs[order]) - probs[order] < top_p
    kept = order[keep]
    p = probs[kept]/probs[kept].sum()
    return int(rng.choice(kept, p=p))


@torch.no_grad()
def _decode_window(model, feats, instrument, difficulty, temperature, top_p, rng, device, diagnostics=None):
    beats = feats.shape[0]
    x = torch.from_numpy(feats.reshape(beats, -1)[None]).to(device)
    mask = torch.zeros((1, beats), dtype=torch.bool, device=device)
    tokens = [BOS, INSTRUMENT_BASE+INSTRUMENTS.index(instrument), DIFFICULTY_BASE+DIFFICULTIES.index(difficulty)]
    max_tokens = model.config["max_tokens"]-1
    count = 0
    completed = False
    while len(tokens) < max_tokens:
        logits = model(x, mask, torch.tensor([tokens], device=device))[0, -1].float().cpu().numpy()
        history = tokens[3:]
        token = _sample(logits, allowed_tokens(history, count, beats), temperature, top_p, rng)
        if token == EOS:
            completed = True
            break
        count += token == BEAT
        tokens.append(token)
    if diagnostics is not None:
        diagnostics.update(completed=completed, token_limit_hit=not completed, tokens=len(tokens)+1,
                           decoded_beats=count, expected_beats=beats)
    # Do not return a dangling position as if it were a valid attack.
    if POS_BASE <= tokens[-1] < NOTE_BASE:
        tokens.pop()
    return tokens+[EOS]


def generate_notes(model, mel, tempo: TempoMap, instrument, difficulty="expert", *, window_beats=64, overlap=8,
                   temperature=.95, top_p=.98, seed=0, device="cpu", diagnostics=None,
                   source_prefix="neural-chart") -> list[Note]:
    """Sample a whole song window by window; overlap beats are discarded at seams."""
    if window_beats <= 0 or overlap < 0 or 2*overlap >= window_beats:
        raise ValueError("Need positive window_beats and 0 <= 2*overlap < window_beats")
    if temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("Need positive temperature and 0 < top_p <= 1")
    if window_beats > model.config["max_beats"]:
        raise ValueError("Inference window exceeds model beat capacity")
    rng = np.random.default_rng(seed)
    total = mel.shape[0]
    step = window_beats-2*overlap
    notes: list[Note] = []
    start = 0
    while start < total:
        end = min(total, start+window_beats)
        diagnostic = {"start_beat": start, "end_beat": end}
        tokens = _decode_window(model, mel[start:end], instrument, difficulty, temperature, top_p, rng, device, diagnostic)
        if diagnostics is not None:
            diagnostics.append(diagnostic)
        identity = TempoMap([float(i) for i in range(end-start+3)])
        window_notes, _, _ = decode_chart(tokens, identity)
        lo = start+overlap if start else 0
        hi = end-overlap if end < total else total
        for note in window_notes:
            beat = start+note.start
            if lo <= beat < hi:
                length = note.end-note.start
                notes.append(Note(tempo.seconds_at(beat), tempo.seconds_at(min(total, beat+length)), note.lanes,
                                  source_id=f"{source_prefix}:{instrument}:window-{start}:note-{len(notes)}"))
        if end >= total:
            break
        start += step
    return notes


def chart_from_stems(model_path, stems, tempo: TempoMap, instrument, difficulty="expert", device="cpu", **sampling):
    """Features from separated stems (``name -> wav path``) on the song's beat map, then sample notes."""
    import librosa
    from .build import SR, beat_mel
    channels = {name: librosa.load(path, sr=SR, mono=True)[0] for name, path in stems.items() if path}
    if "mix" not in channels and channels:
        length = max(len(y) for y in channels.values())
        channels["mix"] = sum(np.pad(y, (0, length-len(y))) for y in channels.values())
    mel = beat_mel(channels, list(tempo.beats))
    return generate_notes(load_model(model_path, device), mel, tempo, instrument, difficulty, device=device, **sampling)
