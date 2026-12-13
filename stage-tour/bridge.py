"""Lossless RB3 chart staging and read-only Stage Tour inspection.

This is NOT a native Stage Tour song format or an installable game mod.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import struct


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_events(events):
    if not isinstance(events, list) or not events:
        raise ValueError("Expected a nonempty list of chart events")
    previous = -math.inf
    for i, event in enumerate(events):
        start, end = event["start"], event["end"]
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end)):
            raise ValueError(f"Event {i}: non-finite timing")
        if start < 0 or start < previous or end < start:
            raise ValueError(f"Event {i}: invalid or unsorted source timing")
        previous = start
        lanes = event["lanes"]
        if not isinstance(lanes, list) or len(lanes) != len(set(lanes)):
            raise ValueError(f"Event {i}: invalid lane list")
        if any(type(lane) is not int or lane not in range(5) for lane in lanes):
            raise ValueError(f"Event {i}: invalid five-lane note")
        if not lanes and not event.get("open", False):
            raise ValueError(f"Event {i}: empty note without open marker")
        allowed_ends = {str(x) for x in lanes}
        # Original .chart open notes use marker 7, with no colored fret lanes.
        if event.get("open") and not lanes:
            allowed_ends.add("7")
        for lane, release in event.get("ends_by_lane", {}).items():
            if str(lane) not in allowed_ends:
                raise ValueError(f"Event {i}: sustain on absent lane")
            if type(release) not in (int, float) or not math.isfinite(release) or release < start:
                raise ValueError(f"Event {i}: invalid sustain end")


def stage_chart(run, difficulty="expert"):
    run = Path(run).resolve()
    inputs = {}
    autochart = run / "expert-events.json"
    if autochart.is_file():
        if difficulty != "expert":
            raise ValueError("Original Autochart output contains Expert only; no automatic reduction")
        chart = read_json(autochart)
        events = chart["events"]
        timing = chart["timing"]
        extra = {k: v for k, v in chart.items() if k not in ("events", "timing")}
        inputs["chart"] = autochart
        source_format = "rb3charts-original-autochart"
    else:
        chart_path = run / "analysis/charts.json"
        tempo_path = run / "analysis/tempo.json"
        events = read_json(chart_path)["guitar"][difficulty]
        timing = read_json(tempo_path)
        beats = timing["beats"]
        if len(beats) < 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in beats):
            raise ValueError("Invalid tempo map")
        if any(a >= b for a, b in zip(beats, beats[1:])):
            raise ValueError("Tempo beats must be strictly increasing")
        extra = {}
        inputs.update(chart=chart_path, timing=tempo_path)
        source_format = "rb3charts-draft"
    validate_events(events)
    provenance = {}
    for name in ("provenance.json", "source/source.json", "metadata/song.json", "result.json"):
        path = run / name
        if path.is_file():
            provenance[name] = read_json(path)
            inputs[name] = path
    issues = []
    for key, label in (("open", "open notes"), ("force", "forced HOPO/strum markers"), ("tap", "tap markers")):
        count = sum(bool(e.get(key)) for e in events)
        if count:
            issues.append({"feature": label, "events": count, "status": "preserved; target mapping unverified"})
    return {
        "schema": "rb3-stage-tour-research/1",
        "stage_tour_playable": False,
        "status": "source_staged_native_loader_not_implemented",
        "source_format": source_format,
        "intended_mode": "guitar-only chart on five-lane gamepad",
        "instrument": "guitar", "difficulty": difficulty,
        "time_basis": "original source audio seconds; no lead-in or offset added",
        "events": events, "timing": timing,
        "source_chart_metadata": extra, "provenance": provenance,
        "inputs": {key: {"path": str(path), "sha256": sha256(path)} for key, path in inputs.items()},
        "counts": {"events": len(events), "gems": sum(len(e["lanes"]) for e in events),
                   "chords": sum(len(e["lanes"]) > 1 for e in events)},
        "unresolved_features": issues,
        "remaining_work": ["native compiled chart encoding or runtime object adapter",
                           "custom song registration in local setlist",
                           "source audio playback and synchronization",
                           "five-lane gamepad technique mapping and in-game playtest"],
    }


def inspect_game(game):
    data = Path(game) / "StageTour_Data"
    pac = data / "StreamingAssets/songs.pac"
    with pac.open("rb") as stream:
        magic = stream.read(4)
    metadata = data / "il2cpp_data/Metadata/global-metadata.dat"
    raw = metadata.read_bytes()
    if len(raw) < 44:
        raise ValueError("Truncated IL2CPP metadata")
    header = struct.unpack_from("<11I", raw)
    if header[0] != 0xFAB11BAF or header[1] != 39:
        raise ValueError("Only the inspected IL2CPP metadata version 39 is supported")
    offset, size = header[8:10]
    if offset < 44 or offset + size > len(raw):
        raise ValueError("Invalid metadata string table bounds")
    # This heap also contains binary assembly public-key blobs. Compare symbol
    # bytes directly rather than treating the entire heap as UTF-8 text.
    names = set(raw[offset:offset + size].split(b"\0"))
    candidates = ["PackageFile", "SongManager", "SongNode", "LoadManifest", "LoadCompiled",
                  "LoadChart", "LoadAudioFile", "LoadSongDatFile", "DecryptFresh", "OpenPackageFile",
                  "FiveLanePad", "FiveFretGuitar", "ChartHash", "AudioHash", "COMPILED_FILE_VERSION"]
    return {
        "inspection": "read_only; symbol presence is not proof of hookability",
        "package": {"path": str(pac), "size": pac.stat().st_size, "magic_hex": magic.hex()},
        "metadata": {"version": header[1], "sha256": sha256(metadata)},
        "symbols_found": [name for name in candidates if name.encode("ascii") in names],
        "native_asset_loader_present": (data / "Plugins/x86_64/AssetLoading.dll").is_file(),
        "native_import_proven": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    probe = subs.add_parser("inspect")
    probe.add_argument("game", type=Path)
    stage = subs.add_parser("stage")
    stage.add_argument("run", type=Path)
    stage.add_argument("--difficulty", choices=["easy", "medium", "hard", "expert"], default="expert")
    for child in (probe, stage):
        child.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect_game(args.game) if args.command == "inspect" else stage_chart(args.run, args.difficulty)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite user review data or previous research results.
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({"output": str(args.output), "stage_tour_playable": False, "counts": result.get("counts")}))


if __name__ == "__main__":
    main()
