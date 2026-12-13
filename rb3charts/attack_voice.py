"""Source-only octave evidence for complete, already detected repeat families."""
from collections import defaultdict

import numpy as np

from .repeat_fingering import exact_repeat_pairs


def _spectral_octave_support(magnitude, frequencies, times, candidates, requests):
    from scipy.optimize import nnls

    groups = []
    for row in sorted(candidates, key=lambda row: (row["start"], row["pitch"])):
        if groups and row["start"] - groups[-1][0]["start"] <= .045:
            groups[-1].append(row)
        else:
            groups.append([row])
    spectra = []
    profiles = []
    for group in groups:
        start = group[0]["start"]
        before = (times >= start - .09) & (times <= start - .025)
        after = (times >= start + .025) & (times <= start + .09)
        if not np.any(before) or not np.any(after):
            spectra.append(np.zeros(len(frequencies)))
            continue
        spectrum = np.maximum(
            0, np.mean(magnitude[:, after], axis=1)
            - np.mean(magnitude[:, before], axis=1),
        )
        spectra.append(spectrum)
        if len(group) != 1 or group[0]["confidence"] < .7:
            continue
        fundamental = 440 * 2 ** ((group[0]["pitch"] - 69) / 12)
        profile = np.array([
            np.max(
                spectrum[abs(frequencies - fundamental * harmonic)
                         <= max(6, fundamental * harmonic * .02)], initial=0,
            )
            for harmonic in range(1, 13)
        ])
        if np.linalg.norm(profile) > 1e-6:
            profiles.append(profile / np.linalg.norm(profile))
    if len(profiles) < 8:
        return {start: False for start in requests}
    envelope = np.median(profiles, axis=0)
    envelope /= max(np.linalg.norm(envelope), 1e-9)
    spectra = np.array(spectra)
    weight = 1 / np.sqrt(np.maximum(
        np.mean(spectra, axis=0), max(float(np.max(spectra)) * .001, 1e-12)
    ))
    dictionary = {}
    pitches = {pitch for old, target in requests.values() for pitch in (old, target)}
    pitches.update(row["pitch"] for row in candidates)
    pitches.update(
        alternative["pitch"] for row in candidates
        for alternative in row.get("octave_alternatives", ())
    )
    for pitch in pitches:
        fundamental = 440 * 2 ** ((pitch - 69) / 12)
        column = sum(
            strength * np.exp(-.5 * (
                (frequencies - fundamental * harmonic)
                / max(6, fundamental * harmonic * .015)
            ) ** 2)
            for harmonic, strength in enumerate(envelope, 1)
        ) * weight
        dictionary[pitch] = column / max(np.linalg.norm(column), 1e-9)
    support = {}
    for start, (old, target) in requests.items():
        index = min(range(len(groups)), key=lambda i: abs(groups[i][0]["start"] - start))
        nearby = list(groups[index])
        nearby += [
            alternative for row in groups[index]
            for alternative in row.get("octave_alternatives", ())
        ]
        options = sorted(
            {old, target} | {
                row["pitch"] for row in nearby if row["pitch"] % 12 == old % 12
            }
        )
        y = spectra[index] * weight
        columns = np.column_stack([dictionary[pitch] for pitch in options])
        coefficients, _ = nnls(columns, y)
        winner = options.index(target)
        runner = max(value for i, value in enumerate(coefficients) if i != winner)
        original = dictionary[old]
        selected = dictionary[target]
        original_fit = max(0, float(np.dot(original, y))) * original
        target_fit = max(0, float(np.dot(selected, y))) * selected
        gain = (
            np.dot(y - original_fit, y - original_fit)
            - np.dot(y - target_fit, y - target_fit)
        ) / max(np.dot(y, y), 1e-9)
        support[start] = bool(
            coefficients[winner] >= 2 * max(coefficients[options.index(old)], 1e-9)
            and coefficients[winner] >= 1.25 * max(runner, 1e-9)
            and gain >= .03
        )
    return support


def _measure_attack_pitches(path, requests, candidates):
    import librosa

    audio, sr = librosa.load(path, sr=22050, mono=True)
    magnitude = abs(librosa.stft(audio, n_fft=4096, hop_length=128))
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=4096)
    times = librosa.frames_to_time(
        np.arange(magnitude.shape[1]), sr=sr, hop_length=128
    )
    spectral_support = _spectral_octave_support(
        magnitude, frequencies, times, candidates, requests
    )
    measurements = {}
    for start in sorted(requests):
        before_mask = (times >= start - .09) & (times <= start - .025)
        after_mask = (times >= start + .025) & (times <= start + .09)
        if not np.any(before_mask) or not np.any(after_mask):
            measurements[start] = {
                "pitch": None, "probability": 0.0, "voiced_frames": 0,
                "status": "insufficient_audio_context",
                "spectral_support": False,
            }
            continue
        before = np.mean(magnitude[:, before_mask], axis=1)
        after = np.mean(magnitude[:, after_mask], axis=1)
        gain = np.maximum(0, after - before) / np.maximum(after, 1e-8)
        left, right = round((start - .035) * sr), round((start + .18) * sr)
        chunk = audio[max(0, left):right]
        spectrum = np.fft.rfft(chunk, n=8192)
        residual = np.fft.irfft(
            spectrum * np.interp(
                np.fft.rfftfreq(8192, 1 / sr), frequencies, gain
            ),
            n=8192,
        )[:len(chunk)]
        f0, voiced, probability = librosa.pyin(
            residual, fmin=librosa.midi_to_hz(40),
            fmax=librosa.midi_to_hz(88), sr=sr,
            frame_length=2048, hop_length=128, fill_na=np.nan,
        )
        frame_times = librosa.times_like(f0, sr=sr, hop_length=128) - .035
        active = (
            (frame_times >= .025) & (frame_times <= .105)
            & voiced & np.isfinite(f0)
        )
        pitches = librosa.hz_to_midi(f0[active])
        measurements[start] = {
            "pitch": float(np.median(pitches)) if len(pitches) else None,
            "probability": float(np.median(probability[active]))
            if np.any(active) else 0.0,
            "voiced_frames": int(np.sum(active)),
            "status": "measured",
            "spectral_support": spectral_support[start],
        }
    return measurements


def correct_repeated_attack_octaves(path, raw, notes, evidence, tempo):
    """Propose whole-family octave changes; never add or move an attack."""
    report = {
        "version": 1,
        "method": "complete exact-repeat families with independent attack-residual pitch",
        "score_kind": "heuristic_not_probability",
        "status": "no_supported_families",
        "families_considered": 0,
        "candidate_families": 0,
        "families": [],
        "proposed_corrections": 0,
        "applied_corrections": 0,
    }
    result = [dict(row) for row in raw]
    if not notes or not evidence:
        report["status"] = "unavailable_candidate_evidence"
        return result, report
    candidates = [
        row for row in evidence.get("candidates", ())
        if row.get("accepted", True)
    ]
    candidates += [
        alternative for row in list(candidates)
        for alternative in row.get("octave_alternatives", ())
    ]
    parents = list(range(len(notes)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    indices = {id(note): index for index, note in enumerate(notes)}
    for left, right, _ in exact_repeat_pairs(notes, tempo):
        for a, b in zip(left, right):
            parents[find(indices[id(b)])] = find(indices[id(a)])
    families = defaultdict(list)
    for index, note in enumerate(notes):
        families[find(index)].append(note)
    by_id = {row["source_id"]: row for row in result}
    proposals = []
    for rows in families.values():
        if len(rows) < 2:
            continue
        report["families_considered"] += 1
        if any(
            len(note.lanes) != 1 or note.source_id not in by_id
            or by_id[note.source_id]["pitch"] != note.pitch
            or any(
                len(other.lanes) > 1 and abs(other.start - note.start) < .6
                for other in notes
            )
            for note in rows
        ):
            continue
        choices = []
        for note in rows:
            nearby = [
                row for row in candidates
                if abs(row["start"] - note.start) <= .06
            ]
            if any(
                row["confidence"] >= .58
                and row["pitch"] % 12 != note.pitch % 12
                for row in nearby
            ):
                choices.append({})
                continue
            supported = {}
            for row in nearby:
                if (
                    abs(row["pitch"] - note.pitch) == 12
                    and row["confidence"] >= .35
                    and float(row.get("model_onset_strength") or 0) >= .65
                ):
                    supported.setdefault(row["pitch"], []).append(row["source_id"])
            choices.append(supported)
        shared = set.intersection(*(set(choice) for choice in choices))
        if len(shared) == 1:
            target = next(iter(shared))
            proposals.append((rows, target, choices))
    report["candidate_families"] = len(proposals)
    if not proposals:
        return result, report
    # Measure the original onset group, not a replacement candidate's timestamp.
    groups = []
    for row in sorted(
        (row for row in evidence["candidates"] if row.get("accepted", True)),
        key=lambda row: (row["start"], row["pitch"]),
    ):
        if groups and row["start"] - groups[-1][0]["start"] <= .045:
            groups[-1].append(row)
        else:
            groups.append([row])
    group_starts = [group[0]["start"] for group in groups]
    starts = {
        note.source_id: min(group_starts, key=lambda start: abs(start - note.start))
        for rows, _, _ in proposals for note in rows
    }
    requests = {
        starts[note.source_id]: (note.pitch, target)
        for rows, target, _ in proposals for note in rows
    }
    measurements = _measure_attack_pitches(
        path, requests, [
            row for row in evidence["candidates"] if row.get("accepted", True)
        ]
    )
    for rows, target, choices in proposals:
        observed = [
            {
                "source_id": note.source_id, "start": note.start,
                "original_pitch": note.pitch, "target_pitch": target,
                "alternative_source_ids": sorted(set(choice[target])),
                **measurements[starts[note.source_id]],
            }
            for note, choice in zip(rows, choices)
        ]
        probabilities = [row["probability"] for row in observed]
        admitted = (
            all(
                row["voiced_frames"] >= 4 and row["pitch"] is not None
                and abs(row["pitch"] - target) <= .75
                for row in observed
            )
            and min(probabilities) >= .05
            and float(np.mean(probabilities)) >= .3
            and sum(value >= .5 for value in probabilities) >= 2
            and sum(row["spectral_support"] for row in observed) >= 2
        )
        report["families"].append({
            "target_pitch": target, "admitted": admitted,
            "reason": "complete independent attack support" if admitted
            else "incomplete or low-confidence attack support",
            "measurements": observed,
        })
        if admitted:
            for row in observed:
                event = by_id[row["source_id"]]
                event["attack_voice_original_pitch"] = event["pitch"]
                event["attack_voice_evidence"] = row
                event["pitch"] = target
                report["proposed_corrections"] += 1
    report["status"] = "proposed" if report["proposed_corrections"] else "evidence_rejected"
    return result, report
