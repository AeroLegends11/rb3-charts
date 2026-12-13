from dataclasses import replace

from rb3charts.model import Note, TempoMap
from rb3charts.phrases import (
    _finalize_supported_motif_lanes, _guitar_single_note_phrases, _lane_run_quality,
)
from rb3charts.repeat_fingering import exact_repeat_pairs, reconcile_repeat_components


def grid():
    return TempoMap([index * .5 for index in range(40)])


def figure(start, gaps, lanes, prefix):
    time = start
    notes = []
    for index, (pitch, lane) in enumerate(zip((48, 52, 50, 48), lanes)):
        notes.append(Note(time, time + .065, (lane,), .8, f"{prefix}-{index}", pitch))
        if index < len(gaps):
            time += gaps[index]
    return notes


def test_exact_repeats_cross_coarse_rhythm_boundary():
    left = figure(1, (.186, .25, .25), (0, 2, 1, 0), "left")
    right = figure(4, (.189, .25, .25), (1, 3, 2, 1), "right")
    notes = left + right
    original = [replace(note) for note in notes]

    report = _finalize_supported_motif_lanes(notes, grid(), [])

    assert report["exact_repeat_pairs_checked"] == 1
    assert report["inconsistent_exact_repeat_pairs"] == 0
    assert [n.lanes for n in left] == [n.lanes for n in right]
    assert [(n.start, n.end, n.pitch, n.source_id) for n in notes] == [
        (n.start, n.end, n.pitch, n.source_id) for n in original
    ]


def test_exact_repeats_keep_later_overlapping_window():
    notes = [
        Note(start + index * .15, start + index * .15 + .065,
             (index % 3,), .8, f"{cycle}-{index}", pitch)
        for cycle, start in enumerate((1, 4))
        for index, pitch in enumerate((48, 52, 50, 48, 55, 52))
    ]

    pairs = exact_repeat_pairs(notes, grid())

    assert any(left[0].source_id == "0-1" and right[0].source_id == "1-1"
               for left, right, _ in pairs)
    assert any(left[0].source_id == "0-2" and right[0].source_id == "1-2"
               for left, right, _ in pairs)
    assert all(set(n.source_id for n in left).isdisjoint(n.source_id for n in right)
               for left, right, _ in pairs)


def test_exact_repeats_still_require_fine_timing_and_matching_voicings():
    left = figure(1, (.15, .15, .4), (0, 2, 1, 0), "left")
    right = figure(4, (.4, .15, .15), (1, 3, 2, 1), "right")
    assert exact_repeat_pairs(left + right, grid()) == []
    right = figure(4, (.15, .15, .4), (1, 3, 2, 1), "right")
    left[1].lanes = (0, 2)
    right[1].lanes = (0, 1)
    assert exact_repeat_pairs(left + right, grid()) == []


def test_already_equal_repeat_pairs_reuse_unchanged_quality(monkeypatch):
    import rb3charts.phrases as phrases

    notes = [
        note for cycle, start in enumerate(range(1, 19, 2))
        for note in figure(start, (.15, .15, .15), (0, 2, 1, 0), str(cycle))
    ]
    calls = 0
    fingering_calls = 0
    original = phrases._lane_run_quality
    original_fingering = phrases._fingering

    def counted(rows):
        nonlocal calls
        calls += 1
        return original(rows)

    monkeypatch.setattr(phrases, "_lane_run_quality", counted)

    def counted_fingering(*args, **kwargs):
        nonlocal fingering_calls
        fingering_calls += 1
        return original_fingering(*args, **kwargs)

    monkeypatch.setattr(phrases, "_fingering", counted_fingering)

    report = _finalize_supported_motif_lanes(notes, grid(), [])

    assert report["exact_repeat_pairs_checked"] == 36
    assert report["inconsistent_exact_repeat_pairs"] == 0
    assert calls < 10
    assert fingering_calls < 36


def quality(notes):
    result = _lane_run_quality(_guitar_single_note_phrases(notes, grid()))
    contour = [(a, b) for a, b in zip(notes, notes[1:]) if a.pitch != b.pitch
               and grid().beat_at(b.start) - grid().beat_at(a.start) <= 2]
    adjacent = [(a, b) for a, b in zip(notes, notes[1:])
                if len(a.lanes) == len(b.lanes) == 1 and b.start - a.start < .8]
    result.update({
        "contour_reversals": sum((b.pitch - a.pitch) * (sum(b.lanes) / len(b.lanes) - sum(a.lanes) / len(a.lanes)) < 0 for a, b in contour),
        "contour_flattened": sum(sum(a.lanes) / len(a.lanes) == sum(b.lanes) / len(b.lanes) for a, b in contour),
        "reversals": sum((b.pitch - a.pitch) * (b.lanes[0] - a.lanes[0]) < 0 for a, b in adjacent),
        "flattened_pitch_changes": sum(a.pitch != b.pitch and a.lanes == b.lanes for a, b in adjacent),
        "repeated_pitch_lane_changes": sum(a.pitch == b.pitch and a.lanes != b.lanes for a, b in adjacent),
        "inconsistent_repeats": 0,
    })
    return result


def test_joint_reconciliation_is_deterministic_and_preserves_quality():
    initial = (
        figure(1, (.15, .15, .15), (0, 2, 1, 0), "left")
        + figure(4, (.15, .15, .15), (1, 3, 2, 1), "right")
    )
    results = []
    for _ in range(2):
        notes = [replace(note) for note in initial]
        before = quality(notes)
        report = reconcile_repeat_components(
            notes, grid(), exact_repeat_pairs(notes, grid()), {}, [],
            _guitar_single_note_phrases(notes, grid()), lambda: quality(notes),
        )
        assert report["status"] == "applied"
        assert report["notes_changed"] > 0
        assert [n.lanes for n in notes[:4]] == [n.lanes for n in notes[4:]]
        after = quality(notes)
        for key in ("contour_reversals", "contour_flattened", "max_same_lane_run"):
            assert after[key] <= before[key]
        results.append([n.lanes for n in notes])
    assert results[0] == results[1]


def test_joint_reconciliation_reports_solver_failure_without_mutating(monkeypatch):
    from types import SimpleNamespace
    import scipy.optimize

    notes = (
        figure(1, (.15, .15, .15), (0, 2, 1, 0), "left")
        + figure(4, (.15, .15, .15), (1, 3, 2, 1), "right")
    )
    before = [replace(note) for note in notes]

    def limited(*args, **kwargs):
        assert kwargs["options"] == {"node_limit": 10000, "mip_rel_gap": 0}
        return SimpleNamespace(success=False, status=1, message="Node limit reached")

    monkeypatch.setattr(scipy.optimize, "milp", limited)

    report = reconcile_repeat_components(
        notes, grid(), exact_repeat_pairs(notes, grid()), {}, [],
        _guitar_single_note_phrases(notes, grid()), lambda: quality(notes),
    )

    assert report["status"] == "solver_rejected"
    assert report["solver_message"] == "Node limit reached"
    assert notes == before


def test_joint_reconciliation_rejects_infeasible_equalities():
    notes = (
        figure(1, (.15, .15, .15), (0, 2, 1, 0), "left")
        + figure(4, (.15, .15, .15), (1, 3, 2, 1), "right")
    )
    before = [replace(note) for note in notes]

    report = reconcile_repeat_components(
        notes, grid(), exact_repeat_pairs(notes, grid()),
        {"left-0": {"left-1"}}, [],
        _guitar_single_note_phrases(notes, grid()), lambda: quality(notes),
    )

    assert report["status"] == "solver_rejected"
    assert report["solver_status"] == 2
    assert notes == before


def test_joint_reconciliation_preserves_irregular_triad_shapes():
    notes = (
        figure(1, (.15, .15, .15), (0, 1, 1, 0), "left")
        + figure(4, (.15, .15, .15), (1, 0, 0, 1), "right")
    )
    for note in notes:
        root = note.lanes[0]
        note.lanes = (root, root + 1, root + 3)
    before = [replace(note) for note in notes]

    report = reconcile_repeat_components(
        notes, grid(), exact_repeat_pairs(notes, grid()), {}, [], [],
        lambda: quality(notes),
    )

    assert report["status"] == "applied"
    assert [n.lanes for n in notes[:4]] == [n.lanes for n in notes[4:]]
    assert all(tuple(lane - n.lanes[0] for lane in n.lanes) == (0, 1, 3) for n in notes)
    assert all(0 <= lane <= 4 for n in notes for lane in n.lanes)
    assert [(n.start, n.end, n.pitch, n.source_id) for n in notes] == [
        (n.start, n.end, n.pitch, n.source_id) for n in before
    ]


def test_joint_reconciliation_rolls_back_failed_final_quality():
    notes = (
        figure(1, (.15, .15, .15), (0, 2, 1, 0), "left")
        + figure(4, (.15, .15, .15), (1, 3, 2, 1), "right")
    )
    before = [replace(note) for note in notes]
    calls = 0

    def final_quality():
        nonlocal calls
        calls += 1
        result = quality(notes)
        if calls > 1:
            result["inconsistent_repeats"] = 1
        return result

    report = reconcile_repeat_components(
        notes, grid(), exact_repeat_pairs(notes, grid()), {}, [],
        _guitar_single_note_phrases(notes, grid()), final_quality,
    )

    assert report["status"] == "quality_rejected"
    assert report["regressions"] == ["inconsistent_repeats"]
    assert notes == before
