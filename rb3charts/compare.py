"""Automatic quality comparison of charts against a reference and each other.

Reference charts are evaluation targets only; they are never generation inputs.
Scores are heuristic agreement metrics, not a substitute for playtesting.
"""
from __future__ import annotations

import numpy as np

from .model import Note, TempoMap


def match_onsets(candidate: list[Note], reference: list[Note], tolerance: float = .05):
    """Greedy one-to-one nearest matching within ``tolerance`` seconds."""
    ref = sorted(reference, key=lambda n: n.start)
    starts = np.array([n.start for n in ref])
    used = set()
    pairs = []
    for note in sorted(candidate, key=lambda n: n.start):
        if not len(starts):
            break
        order = np.argsort(np.abs(starts-note.start))[:3]
        for index in order:
            if int(index) not in used and abs(starts[index]-note.start) <= tolerance:
                used.add(int(index))
                pairs.append((note, ref[int(index)]))
                break
    return pairs


def _chart_stats(notes: list[Note], tempo: TempoMap):
    if not notes:
        return {"attacks": 0, "notes_per_second": 0.0, "chord_share": 0.0,
                "max_same_lane_run": 0, "mean_lane": 0.0, "mean_lane_step": 0.0}
    ordered = sorted(notes, key=lambda n: n.start)
    span = max(ordered[-1].start-ordered[0].start, 1.0)
    singles = [n.lanes[0] for n in ordered if len(n.lanes) == 1]
    run = best = 1
    for a, b in zip(singles, singles[1:]):
        run = run+1 if a == b else 1
        best = max(best, run)
    return {"attacks": len(ordered), "notes_per_second": len(ordered)/span,
            "chord_share": sum(len(n.lanes) > 1 for n in ordered)/len(ordered),
            "max_same_lane_run": best if singles else 0,
            "mean_lane": float(np.mean([np.mean(n.lanes) for n in ordered])),
            "mean_lane_step": float(np.mean(np.abs(np.diff(singles)))) if len(singles) > 1 else 0.0}


def compare_to_reference(candidate: list[Note], reference: list[Note], tempo: TempoMap, tolerance: float = .05):
    """Onset precision/recall/F1, lane and chord agreement on matched attacks, and style stats."""
    pairs = match_onsets(candidate, reference, tolerance)
    precision = len(pairs)/len(candidate) if candidate else 0.0
    recall = len(pairs)/len(reference) if reference else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    lane_exact = sum(set(a.lanes) == set(b.lanes) for a, b in pairs)/len(pairs) if pairs else 0.0
    # Relative contour (direction of lane change) survives a transposed mapping.
    agree = total = 0
    for (a1, b1), (a2, b2) in zip(pairs, pairs[1:]):
        if len(a1.lanes) == len(a2.lanes) == len(b1.lanes) == len(b2.lanes) == 1:
            total += 1
            agree += np.sign(a2.lanes[0]-a1.lanes[0]) == np.sign(b2.lanes[0]-b1.lanes[0])
    return {"onset_precision": precision, "onset_recall": recall, "onset_f1": f1,
            "lane_exact_on_matched": lane_exact,
            "contour_agreement": agree/total if total else 0.0,
            "matched_timing_error_ms": float(np.mean([abs(a.start-b.start) for a, b in pairs])*1000) if pairs else 0.0,
            "candidate": _chart_stats(candidate, tempo), "reference": _chart_stats(reference, tempo)}


def compare_systems(systems: dict[str, list[Note]], reference: list[Note], tempo: TempoMap, tolerance: float = .05):
    """Score named systems (e.g. current heuristics vs a trained model) on one reference.

    Returns per-system metrics plus a ranking by onset F1, then contour agreement.
    """
    scores = {name: compare_to_reference(notes, reference, tempo, tolerance) for name, notes in systems.items()}
    ranking = sorted(scores, key=lambda name: (scores[name]["onset_f1"], scores[name]["contour_agreement"]), reverse=True)
    return {"scores": scores, "ranking": ranking}


BEAT_SECONDS = .5  # beats are compared on a fixed grid; both runs share the song's beat map


def _notes_from_midi(path, instrument, difficulty):
    from .reference import read_five_lane
    attacks = read_five_lane(path).get(instrument, {}).get(difficulty, [])
    return [Note(a["beat"]*BEAT_SECONDS, (a["beat"]+a["duration_beats"])*BEAT_SECONDS, tuple(sorted(a["lanes"]))) for a in attacks]


def compare_runs(baseline_folder, candidate_folder, instruments=("guitar", "bass", "keys"), difficulty="expert", tolerance=.05):
    """Compare two generated run folders (midi/notes.mid) per instrument.

    The baseline stands in for the reference, so scores measure how much the
    candidate changed, not which is better. Listen before preferring either.
    """
    from pathlib import Path
    report = {}
    for instrument in instruments:
        a = _notes_from_midi(Path(baseline_folder)/"midi"/"notes.mid", instrument, difficulty)
        b = _notes_from_midi(Path(candidate_folder)/"midi"/"notes.mid", instrument, difficulty)
        if not a and not b:
            continue
        tempo = TempoMap([i*BEAT_SECONDS for i in range(int(max([n.end for n in a+b])/BEAT_SECONDS)+3)])
        report[instrument] = compare_to_reference(b, a, tempo, tolerance)
    return report
