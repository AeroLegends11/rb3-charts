"""Exact source-repeat discovery and jointly constrained fretboard repair."""
from collections import Counter

import numpy as np


def repeat_timing_matches(left, right):
    left_span = left[-1].start - left[0].start
    right_span = right[-1].start - right[0].start
    if min(left_span, right_span) <= 0:
        return False
    rate = right_span / left_span
    return .5 <= rate <= 2 and max(
        abs((a.start - left[0].start) * rate - (b.start - right[0].start))
        for a, b in zip(left, right)
    ) <= .06


def exact_repeat_pairs(notes, tempo):
    """Keep every disjoint, fine-timed pair without coarse rhythm-bin pruning."""
    ordered = sorted(notes, key=lambda note: note.start)
    pairs = []
    for width in (4, 5):
        families = {}
        for index in range(len(ordered) - width + 1):
            rows = ordered[index:index + width]
            if any(
                not 0 < tempo.beat_at(b.start) - tempo.beat_at(a.start) <= 2
                for a, b in zip(rows, rows[1:])
            ):
                continue
            signature = tuple(
                (note.pitch, tuple(lane - note.lanes[0] for lane in note.lanes))
                for note in rows
            )
            families.setdefault(signature, []).append((index, rows))
        for occurrences in families.values():
            matching = [
                (left, right)
                for position, (left_index, left) in enumerate(occurrences)
                for right_index, right in occurrences[position + 1:]
                if right_index - left_index >= width
                and repeat_timing_matches(left, right)
            ]
            support = len({
                tuple(note.source_id for note in rows)
                for pair in matching for rows in pair
            })
            pairs.extend((left, right, support) for left, right in matching)
    return pairs


def reconcile_repeat_components(notes, tempo, pairs, linked, repeated, phrases, quality):
    """Move tied repeats jointly, retaining all existing quality limits."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_array

    report = {"status": "not_needed", "notes_changed": 0}
    if all([n.lanes for n in a] == [n.lanes for n in b] for a, b, _ in pairs):
        return report
    limits = quality()
    before = [note.lanes for note in notes]
    by_source = {note.source_id: index for index, note in enumerate(notes)}
    parent = list(range(len(notes)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        parent[find(right)] = find(left)

    for left, right, _ in pairs:
        for a, b in zip(left, right):
            union(by_source[a.source_id], by_source[b.source_id])
    for source, neighbors in linked.items():
        for neighbor in sorted(neighbors):
            union(by_source[source], by_source[neighbor])
    for occurrences in repeated:
        same = {}
        for rows in occurrences:
            shape = tuple(note.lanes for note in rows)
            if shape in same:
                for a, b in zip(same[shape], rows):
                    union(by_source[a.source_id], by_source[b.source_id])
            else:
                same[shape] = rows
    components = {}
    for index in range(len(notes)):
        components.setdefault(find(index), []).append(index)
    costs, integrality = [], []
    constraints, lower, upper = [], [], []

    def variable(cost, integer=0):
        index = len(costs)
        costs.append(cost)
        integrality.append(integer)
        return index

    def constrain(row, low, high):
        constraints.append(row)
        lower.append(low)
        upper.append(high)

    choices = {}
    for root, members in components.items():
        span = max(notes[index].lanes[-1] - notes[index].lanes[0] for index in members)
        choices[root] = [
            variable(sum(abs(lane - before[index][0]) for index in members), 1)
            for lane in range(5 - span)
        ]
        constrain({value: 1 for value in choices[root]}, 1, 1)
    dimensions = (
        "contour_reversals", "contour_flattened", "reversals",
        "flattened_pitch_changes", "repeated_pitch_lane_changes",
    )
    totals = {key: Counter() for key in dimensions}
    transport = {}
    for index, (a, b) in enumerate(zip(notes, notes[1:])):
        left, right = find(index), find(index + 1)
        if left != right and (left, right) not in transport:
            # Coupled marginals select exactly one lane pair once roots are integral.
            table = [[variable(0) for _ in choices[right]] for _ in choices[left]]
            transport[left, right] = table
            for lane, value in enumerate(choices[left]):
                constrain({**{v: 1 for v in table[lane]}, value: -1}, 0, 0)
            for lane, value in enumerate(choices[right]):
                constrain({
                    **{table[k][lane]: 1 for k in range(len(table))}, value: -1,
                }, 0, 0)
        for old in range(len(choices[left])):
            for new in range(len(choices[right])):
                if left == right and old != new:
                    continue
                value = (
                    choices[left][old] if left == right
                    else transport[left, right][old][new]
                )
                scale = len(a.lanes) * len(b.lanes)
                center_step = (
                    (new - old) * scale
                    + (sum(b.lanes) - len(b.lanes) * b.lanes[0]) * len(a.lanes)
                    - (sum(a.lanes) - len(a.lanes) * a.lanes[0]) * len(b.lanes)
                )
                delta = center_step / scale
                contour = (
                    a.pitch != b.pitch
                    and tempo.beat_at(b.start) - tempo.beat_at(a.start) <= 2
                )
                adjacent = len(a.lanes) == len(b.lanes) == 1 and b.start - a.start < .8
                penalties = {
                    "contour_reversals": contour and (b.pitch - a.pitch) * center_step < 0,
                    "contour_flattened": contour and center_step == 0,
                    "reversals": adjacent and (b.pitch - a.pitch) * delta < 0,
                    "flattened_pitch_changes": adjacent and a.pitch != b.pitch and old == new,
                    "repeated_pitch_lane_changes": adjacent and a.pitch == b.pitch and old != new,
                }
                for key, penalty in penalties.items():
                    if penalty:
                        totals[key][value] += 1
                        costs[value] += .05 if "reversal" in key else .02
                costs[value] += .01 * max(0, abs(delta) - 1) ** 2
    for key, row in totals.items():
        constrain(row, -np.inf, limits[key])

    def forbid_run(window):
        for lane in range(5):
            row = Counter(choices[find(by_source[n.source_id])][lane] for n in window)
            constrain(row, -np.inf, len(window) - 1)

    for phrase in phrases:
        for width, varied_only in (
            (max(5, limits["max_same_lane_run"] + 1), False),
            (max(5, limits["max_varied_pitch_run"] + 1), True),
        ):
            for offset in range(len(phrase) - width + 1):
                window = phrase[offset:offset + width]
                if not varied_only or len({n.pitch for n in window}) > 1:
                    forbid_run(window)
        for offset in range(len(phrase) - 7):
            window = phrase[offset:offset + 8]
            if len({n.lanes for n in window}) > 1:
                forbid_run(window)
    row_indices, column_indices, values = [], [], []
    for row_index, row in enumerate(constraints):
        for column, value in row.items():
            row_indices.append(row_index)
            column_indices.append(column)
            values.append(value)
    matrix = coo_array((
        np.asarray(values, dtype=float),
        (np.asarray(row_indices, dtype=np.int32), np.asarray(column_indices, dtype=np.int32)),
    ), shape=(len(constraints), len(costs))).tocsc()
    result = milp(
        np.asarray(costs), integrality=np.asarray(integrality), bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"node_limit": 10000, "mip_rel_gap": 0},
    )
    report.update({
        "status": "solver_rejected", "solver_status": int(result.status),
        "solver_message": result.message, "components": len(components),
    })
    if not result.success:
        return report
    for root, members in components.items():
        lane = int(np.argmax(result.x[choices[root]]))
        for index in members:
            shape = tuple(value - before[index][0] for value in before[index])
            notes[index].lanes = tuple(lane + offset for offset in shape)
    after = quality()
    regressions = [
        key for key in dimensions + (
            "collapsed_contour_runs", "long_same_lane_runs", "max_same_lane_run",
            "max_varied_pitch_run", "long_varied_pitch_runs", "inconsistent_repeats",
        ) if after[key] > limits[key]
    ]
    if regressions or any(
        [n.lanes for n in a] != [n.lanes for n in b] for a, b, _ in pairs
    ):
        for note, lanes in zip(notes, before):
            note.lanes = lanes
        report.update({"status": "quality_rejected", "regressions": regressions})
        return report
    report.update({
        "status": "applied",
        "notes_changed": sum(note.lanes != lanes for note, lanes in zip(notes, before)),
    })
    return report
