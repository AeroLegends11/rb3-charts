"""Bounded, resumable synthetic pilot with immutable checkpoint evaluations.

Run from the repository root. Uses validation only; test rows are refused.
Reports measure weak-label agreement, never production or listening acceptance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import html
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from ..chart_tokens import decode_chart
from ..compare import compare_to_reference, match_onsets
from ..model import TempoMap
from .build import sha256
from .data import read_manifest
from .infer import generate_notes, load_model
from .model import ChartModel
from .run import main as train


ACCEPTANCE = {
    "primary": "macro validation onset F1 increase >= 0.05 versus seeded untrained model",
    "protected": "no invalid notes or exhausted windows; silent-beat false-positive rate increase <= 0.05",
    "secondary": "mean absolute chord-share error increase <= 0.05; report density, contour, sustain and timing",
    "promotion": "never automatic; synthetic weak labels and one seed do not establish musical quality",
}


def score_notes(candidate, reference, beats):
    identity = TempoMap(list(map(float, range(beats+3))))
    score = compare_to_reference(candidate, reference, identity, 1/12)
    pairs = match_onsets(candidate, reference, 1/12)
    occupied = {int(n.start) for n in reference}
    silent = set(range(beats))-occupied
    predicted = {int(n.start) for n in candidate}
    def patterns(notes):
        return [frozenset((round((n.start-start)*48), tuple(n.lanes))
                         for n in notes if start <= n.start < start+4)
                for start in range(0, beats-3, 4)]
    ref_patterns, cand_patterns = patterns(reference), patterns(candidate)
    repeats = [(i, j) for i in range(len(ref_patterns)) for j in range(i+1, len(ref_patterns))
               if ref_patterns[i] and ref_patterns[i] == ref_patterns[j]]
    score.pop("matched_timing_error_ms")  # identity coordinates are beats, not seconds
    score.update(
        matched_timing_error_beats=float(np.mean([abs(a.start-b.start) for a, b in pairs])) if pairs else None,
        matched_sustain_error_beats=float(np.mean([abs((a.end-a.start)-(b.end-b.start)) for a, b in pairs])) if pairs else None,
        silent_beats=len(silent), false_attack_beats=len(silent & predicted),
        silence_false_positive_rate=len(silent & predicted)/len(silent) if silent else None,
        attack_count_ratio=len(candidate)/len(reference) if reference else None,
        absolute_chord_share_error=abs(score["candidate"]["chord_share"]-score["reference"]["chord_share"]),
        repeated_reference_bar_pairs=len(repeats),
        repeated_pattern_consistency=(float(np.mean([
            len(cand_patterns[i] & cand_patterns[j])/max(1, len(cand_patterns[i] | cand_patterns[j]))
            for i, j in repeats])) if repeats else None),
        invalid_notes=sum(not (0 <= n.start < n.end <= beats and n.lanes and
                              all(0 <= lane < 5 for lane in n.lanes) and n.source_id) for n in candidate),
    )
    # These existing diagnostic stats use identity coordinates, so label correctly.
    for key in ("candidate", "reference"):
        score[key]["attacks_per_beat_of_active_span"] = score[key].pop("notes_per_second")
    return score


def summarize(records):
    silent = sum(r["metrics"]["silent_beats"] for r in records)
    return {
        "macro_onset_f1": float(np.mean([r["metrics"]["onset_f1"] for r in records])),
        "silence_false_positive_rate": sum(r["metrics"]["false_attack_beats"] for r in records)/silent if silent else None,
        "absolute_chord_share_error": float(np.mean([r["metrics"]["absolute_chord_share_error"] for r in records])),
        "token_limit_windows": sum(w["token_limit_hit"] for r in records for w in r["windows"]),
        "invalid_notes": sum(r["metrics"]["invalid_notes"] for r in records),
        "rows": len(records),
    }


def compare_milestones(before, after):
    delta = after["macro_onset_f1"]-before["macro_onset_f1"]
    rest_ok = (before["silence_false_positive_rate"] is not None and
               after["silence_false_positive_rate"] is not None and
               after["silence_false_positive_rate"] <= before["silence_false_positive_rate"]+.05)
    return {"onset_f1_delta": delta,
            "pilot_gate_passed": bool(delta >= .05 and rest_ok and not after["invalid_notes"] and
                not after["token_limit_windows"] and
                after["absolute_chord_share_error"] <= before["absolute_chord_share_error"]+.05),
            "production_promoted": False}


def evaluate_checkpoint(manifest, checkpoint, output, seed, device):
    rows = [r for r in read_manifest(manifest) if r["split"] == "val"]
    if not rows:
        raise ValueError("No validation rows")
    model = load_model(checkpoint, device)
    provenance = json.loads((manifest.parent/"provenance.json").read_text(encoding="utf-8"))
    tracks = {r["group"]: r for r in provenance["tracks"]}
    records = []
    for row in rows:
        mel = np.load(row["features"])["mel"]
        identity = TempoMap(list(map(float, range(len(mel)+3))))
        truth, _, _ = decode_chart(np.load(row["tokens"]).tolist(), identity)
        # Sustain quantization can round past the excerpt boundary.
        for note in truth:
            note.end = min(len(mel), note.end)
        windows = []
        notes = generate_notes(model, mel, identity, row["instrument"], seed=seed, device=device,
            window_beats=16, overlap=2, temperature=.95, top_p=.98, diagnostics=windows,
            source_prefix=row["group"])
        source = tracks[row["group"]]
        records.append({"group": row["group"], "song_id": source["song_id"],
            "instrument": row["instrument"], "beats": len(mel), "audio_path": source["audio_path"],
            "beat_times_seconds": source["beat_times_seconds"],
            "features_sha256": sha256(row["features"]), "tokens_sha256": sha256(row["tokens"]),
            "metrics": score_notes(notes, truth, len(mel)), "windows": windows,
            "candidate_beats": [asdict(n) for n in notes], "reference_beats": [asdict(n) for n in truth]})
    report = {"checkpoint_sha256": sha256(checkpoint), "manifest_sha256": sha256(manifest),
              "seed": seed, "split": "val", "test_used": False, "label_kind": "synthetic_rule_derived",
              "sampling": {"window_beats": 16, "overlap": 2, "temperature": .95, "top_p": .98},
              "summary": summarize(records), "instruments": {i: summarize([r for r in records if r["instrument"] == i])
                  for i in sorted({r["instrument"] for r in records})}, "records": records}
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(output)
    return report


def write_listening_review(report, folder):
    """Local audio with onset clicks; not a playable game chart or lane-quality verdict."""
    import librosa
    import soundfile as sf
    folder.mkdir(exist_ok=True)
    cards = []
    for row in report["records"]:
        tempo = TempoMap(row["beat_times_seconds"])
        audio, sr = librosa.load(row["audio_path"], sr=22050, mono=True, duration=tempo.beats[-1])
        # Identical gain for both versions; candidate/reference clicks identify attacks only.
        base = audio*.65/max(1.0, float(np.max(np.abs(audio))))
        title = row["song_id"]+"-"+row["instrument"]
        links = []
        for name in ("candidate", "reference"):
            wave = base.copy()
            t = np.arange(int(sr*.025))/sr
            click = (.18*np.sin(2*np.pi*1200*t)*np.exp(-t*180)).astype("float32")
            for note in row[name+"_beats"]:
                start = round(tempo.seconds_at(note["start"])*sr)
                end = min(len(wave), start+len(click))
                if 0 <= start < end:
                    wave[start:end] += click[:end-start]
            path = title+"-"+name+".wav"
            sf.write(folder/path, np.clip(wave, -1, 1), sr)
            links.append(f'<p>{name} attacks</p><audio controls preload="none" src="{html.escape(path)}"></audio>')
        cards.append(f'<section><h2>{html.escape(title)}</h2>'+"".join(links)+"</section>")
    (folder/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>Training listening review</title>'
        '<style>body{font:18px system-ui;max-width:900px;margin:40px auto;background:#151923;color:#eee}'
        'section{padding:16px;border-top:1px solid #64748b}audio{width:100%}</style>'
        '<h1>Synthetic validation listening review</h1><p>Clicks mark attacks over the original mix. '
        'Reference means rule-derived MIDI labels, not a human chart. This checks attack placement; '
        'it does not demonstrate lane, sustain or Xbox quality. No listening acceptance is recorded.</p>'+"".join(cards), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--chunk", type=int, default=250)
    p.add_argument("--hours", type=float, default=.5)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", default="cuda")
    p.add_argument("--beat-conditioning", action="store_true")
    p.add_argument("--cache-data", action="store_true")
    a = p.parse_args(argv)
    if min(a.steps, a.chunk, a.hours) <= 0:
        p.error("steps, chunk and hours must be positive")
    rows = read_manifest(a.manifest)
    if any(r["split"] == "test" for r in rows):
        raise ValueError("Development pilot refuses test rows")
    a.out.mkdir(parents=True, exist_ok=True)
    lock = a.out/"RUNNING.lock"
    with lock.open("x") as f:
        import os
        f.write(str(os.getpid()))
    try:
        execute(a, rows)
    finally:
        lock.unlink()


def execute(a, rows):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    deadline = time.monotonic()+a.hours*3600
    contract = {"manifest_sha256": sha256(a.manifest), "seed": a.seed, "steps": a.steps,
        "chunk": a.chunk, "device": a.device, "beat_conditioning": a.beat_conditioning, "cache_data": a.cache_data, "acceptance": ACCEPTANCE,
        "data_hashes": [(sha256(r["features"]), sha256(r["tokens"])) for r in rows],
        "code_hashes": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    # Normalize tuples to JSON lists for comparison after restart.
    contract = json.loads(json.dumps(contract))
    contract_path = a.out/"experiment-contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Experiment data, settings or code changed; use a new output folder")
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    checkpoints = a.out/"checkpoints"
    checkpoints.mkdir(exist_ok=True)
    initial = checkpoints/"step-000000.pt"
    if not initial.exists():
        dim = int(np.prod(np.load(rows[0]["features"])["mel"].shape[1:]))
        model = ChartModel(dim, d_model=96, max_beats=24, enc_layers=2, dec_layers=2, ffn=384, beat_conditioning=a.beat_conditioning)
        torch.save({"model": model.state_dict(), "config": model.config, "step": 0}, initial)
    reports = []

    def measure(checkpoint):
        output = a.out/(checkpoint.stem+"-validation.json")
        if output.exists():
            report = json.loads(output.read_text(encoding="utf-8"))
            if report["checkpoint_sha256"] != sha256(checkpoint):
                raise ValueError("Existing evaluation checkpoint changed")
        else:
            print(f"Evaluating {checkpoint.name}", flush=True)
            report = evaluate_checkpoint(a.manifest, checkpoint, output, a.seed, a.device)
        reports.append({"checkpoint": checkpoint.name, "summary": report["summary"],
                        "instruments": report["instruments"]})
        print(json.dumps(reports[-1]), flush=True)
        return report

    measure(initial)
    for checkpoint in sorted(checkpoints.glob("step-*.pt")):
        if checkpoint != initial:
            latest = measure(checkpoint)
    run = a.out/"training"
    last = run/"last.pt"
    step = int(torch.load(last, map_location="cpu", weights_only=False)["step"]) if last.exists() else 0
    while step < a.steps and time.monotonic() < deadline and not (run/"STOP").exists():
        train([str(a.manifest), str(run), "--device", a.device, "--d-model", "96", "--enc-layers", "2",
            "--dec-layers", "2", "--ffn", "384", "--batch-size", "6", "--window-beats", "16",
            "--total-steps", str(a.steps), "--steps-per-run", str(a.chunk), "--warmup", "50",
            "--eval-every", "50", "--eval-batches", "6", "--log-every", "25", "--seed", str(a.seed),
            "--checkpoint-minutes", "1", "--hours", str(max(.0001, (deadline-time.monotonic())/3600))]
              +(["--beat-conditioning"] if a.beat_conditioning else [])+(["--cache-data"] if a.cache_data else []))
        step = int(torch.load(last, map_location="cpu", weights_only=False)["step"])
        snapshot = checkpoints/f"step-{step:06d}.pt"
        if not snapshot.exists():
            shutil.copy2(last, snapshot)
        latest = measure(snapshot)
        if (run/"STOP").exists():
            break
    if len(reports) > 1:
        write_listening_review(latest, a.out/"listening-review")
    result = {"steps_completed": step, "acceptance": ACCEPTANCE, "milestones": reports,
              "comparison": compare_milestones(reports[0]["summary"], reports[-1]["summary"]),
              "test_used": False, "listening_accepted": False, "compiler_tested": False}
    (a.out/"results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["comparison"]), flush=True)


if __name__ == "__main__":
    main()
