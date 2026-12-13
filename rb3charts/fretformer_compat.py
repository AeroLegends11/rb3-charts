"""Explicit RB3 compatibility policy for lossless Fretformer Expert events.

Decisions are limited to behaviour documented for Rock Band guitar charts
(shortest-note chord sustain, trimmed overlapping sustains). Anything RB3
cannot express (open notes, tap, forced HOPO/strum without a verified natural
HOPO rule, more than three frets, green-orange triads) blocks the backend
instead of being dropped or rewritten. Raw and adapted values are both kept.
"""
from .model import Note

POLICY = "rb3-guitar-strict-v1"
# Attack-only gems need a positive length for validation and MIDI note-off.
ATTACK_ONLY_SECONDS = 0.001

BLOCKING = {
    "open_note": "RB3 has no Expert open note (MIDI 95 is unsupported)",
    "tap_marker": "RB3 has no tap marker (MIDI 104 is unsupported)",
    "force_marker": "forced HOPO/strum needs a verified RB3 natural-HOPO rule",
    "too_many_frets": "RB3 guitar chords allow at most three fret buttons",
    "green_orange_triad": "Expert triads spanning green through orange are illegal",
}


def _blockers(event):
    lanes = event["lanes"]
    found = []
    if event["open"]:
        found.append("open_note")
    if event["tap"]:
        found.append("tap_marker")
    if event["force"]:
        found.append("force_marker")
    if len(lanes) > 3:
        found.append("too_many_frets")
    elif len(lanes) == 3 and 0 in lanes and 4 in lanes:
        found.append("green_orange_triad")
    return found


def adapt_expert(parsed):
    """Return RB3 Notes plus every adaptation/block, never dropping an event."""
    events = parsed["events"]
    notes, decisions, blocked = [], [], []
    for index, event in enumerate(events):
        reasons = _blockers(event)
        if reasons:
            blocked.append({"source_id": event["source_id"], "start": event["start"],
                            "reasons": reasons, "detail": [BLOCKING[r] for r in reasons]})
            continue
        ends = {int(lane): end for lane, end in event["ends_by_lane"].items()}
        end = min(ends.values())
        if len(set(ends.values())) > 1:
            decisions.append({"source_id": event["source_id"], "kind": "unequal_chord_sustains",
                              "rule": "RB uses the shortest chord note as the chord sustain",
                              "before": {str(l): e for l, e in sorted(ends.items())}, "after": end})
        following = events[index+1]["start"] if index+1 < len(events) else None
        if following is not None and end > following:
            decisions.append({"source_id": event["source_id"], "kind": "overlapping_sustain",
                              "rule": "RB guitar trims sustains that extend into the next attack",
                              "before": end, "after": following})
            end = following
        if end <= event["start"]:
            decisions.append({"source_id": event["source_id"], "kind": "attack_only_gem",
                              "rule": "zero-length attack receives a minimal positive MIDI length",
                              "before": end, "after": min(event["start"]+ATTACK_ONLY_SECONDS,
                                                          following or float("inf"))})
            end = decisions[-1]["after"]
        notes.append(Note(start=event["start"], end=end, lanes=tuple(event["lanes"]),
                          confidence=0.0, source_id=event["source_id"], pitch=0))
    status = "blocked" if blocked else ("adapted" if decisions else "exact")
    return {"schema_version": 1, "policy": POLICY, "status": status,
            "events_in": len(events), "notes": notes, "decisions": decisions,
            "blocked": blocked,
            "not_exported": {"raw_markers": parsed.get("raw_markers", {}),
                             "note": "Section/solo/star-power text is retained in expert-events.json; "
                                     "the RB3 writer emits its own neutral sections and overdrive."},
            "pitch_confidence": "unknown; confidence=0.0 is a placeholder, not a score"}
