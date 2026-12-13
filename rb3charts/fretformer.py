"""Opt-in, review-only Fretformer 2 backend. Never imports the authoring pipeline.

Calls a separately installed official Autochart; no upstream code or weights
are vendored. Keeps its decisions losslessly instead of inventing pitches or
silently adapting unsupported gameplay semantics.
"""
from dataclasses import dataclass
from pathlib import Path
from bisect import bisect_right
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid

from .model import TempoMap


GENERATOR = "autochart.fretformer.v2-onnx"
CATALOG_HASH = "cea7ceabbb51e1a58890b3d89423120e14f0eff5ade51f0dd7fd673de90f908b"
MANIFEST_HASH = "bebeccb8cbb51966ab0b0a62fc206b7c510d6d4c707b1c8efe0c175079da42c5"
SOURCE_COMMIT = "9e919e149f23c3f2cb4d9353e366cc9448e4d1eb"


@dataclass
class FretformerOptions:
    source: Path
    output: Path = Path("output")
    autochart: Path | None = None
    models: Path | None = None
    baseline: Path | None = None
    title: str = ""
    artist: str = ""
    seed: int = 17
    preset: str = "standard"
    device: str = "auto"
    timeout: float = 3600


class FretformerCancelled(RuntimeError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def _json(path):
    path = Path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError(f"JSON exceeds size limit: {path.name}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _contained(root, value):
    root = Path(root).resolve()
    path = Path(value)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Path escapes expected directory: {value}")
    return path


def default_installation():
    return Path.home()/"Downloads/Autochart-0.2.1-official/portable"


def default_models():
    return Path(os.environ.get("LOCALAPPDATA", Path.home()/"AppData/Local"))/"Autochart/Models"


def verify_installation(installation, models):
    """Pin supported configuration and verify every V2 component file."""
    root = Path(installation).resolve()/"resources"
    app = root/"app"
    for name, expected in (("catalog.json", CATALOG_HASH), ("manifest.json", MANIFEST_HASH)):
        data = (app/"engine"/name).read_text(encoding="utf-8").replace("\r\n", "\n")
        if hashlib.sha256(data.encode()).hexdigest() != expected:
            raise ValueError("Unsupported Autochart catalog/manifest; this adapter is pinned to official 0.2.1")
    package = _json(app/"package.json")
    if package.get("version") != "0.2.1":
        raise ValueError("Expected Autochart 0.2.1")
    manifest = _json(app/"engine/manifest.json")
    generator = next(g for g in manifest["generators"] if g["id"] == GENERATOR)
    catalog = _json(app/"engine/catalog.json")
    component = next(c for c in catalog["components"] if c["id"] == "fretformer-2-onnx")
    checked = []
    for entry in component["files"]:
        file = _contained(models, entry["path"])
        if not file.is_file() or file.stat().st_size != entry["size"] or sha256(file) != entry["sha256"]:
            raise ValueError(f"Missing/damaged Fretformer file: {entry['path']}. Repair it in Autochart Settings.")
        checked.append({"path": entry["path"], "sha256": entry["sha256"], "bytes": entry["size"]})
    node = root/"node-runtime/node.exe"
    ffmpeg = root/"ffmpeg/ffmpeg.exe"
    entry = app/"engine/bin/autochart-engine.cjs"
    for path in (node, ffmpeg, entry):
        if not path.is_file():
            raise FileNotFoundError(f"Missing official runtime: {path}")
    # Record executable/runtime source identity; supported catalog is not a
    # signature on an arbitrary user-supplied installation's executable code.
    code = {}
    for directory in ("engine", "electron", "shared", "config"):
        for file in sorted((app/directory).rglob("*")):
            if file.is_file() and file.suffix in (".cjs", ".mjs", ".js", ".json"):
                code[file.relative_to(app).as_posix()] = sha256(file)
    return {
        "node": str(node), "ffmpeg": str(ffmpeg), "entry": str(entry),
        "app": str(app), "generator": generator, "engine_version": manifest["engineVersion"],
        "source_commit": SOURCE_COMMIT, "model_files": checked,
        "runtime_hashes": {str(p.relative_to(root)): sha256(p) for p in (node, ffmpeg)},
        "installed_code_hashes": code,
        "onnxruntime_version": _json(app/"node_modules/onnxruntime-node/package.json")["version"],
    }


def parse_expert_chart(text, identity, duration, *, allow_audio_overrun=False):
    """Read generated five-fret events in original audio seconds, with flags.

    Strictly checks timing syntax; unsupported RB3 semantics remain represented
    and reported, never dropped. Independent implementation of .chart reading.
    """
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid source duration")
    sections, current = {}, None
    for raw in text.lstrip("\ufeff").splitlines():
        line = raw.strip()
        if not line or line in ("{", "}"):
            continue
        match = re.fullmatch(r"\[([^\]]+)\]", line)
        if match:
            current = match[1]
            if current in sections:
                raise ValueError(f"Duplicate chart section: {current}")
            sections[current] = []
        elif current is None:
            raise ValueError("Chart content outside a section")
        else:
            sections[current].append(line)
    song = {}
    for line in sections.get("Song", []):
        if "=" not in line:
            raise ValueError("Malformed Song metadata")
        key, value = (v.strip() for v in line.split("=", 1))
        if key in song:
            raise ValueError("Duplicate Song metadata")
        song[key] = value
    resolution = int(song.get("Resolution", "0"))
    offset = float(song.get("Offset", "0"))
    if not 1 <= resolution <= 1000000 or not math.isfinite(offset):
        raise ValueError("Invalid chart resolution or offset")
    tempos, signatures = [], []
    for line in sections.get("SyncTrack", []):
        match = re.fullmatch(r"(\d+)\s*=\s*B\s+(\d+)", line)
        if match:
            tick, bpm1000 = map(int, match.groups())
            if bpm1000 <= 0:
                raise ValueError("Nonpositive tempo")
            tempos.append((tick, bpm1000))
        else:
            match = re.fullmatch(r"(\d+)\s*=\s*TS\s+(\d+)(?:\s+(\d+))?", line)
            if not match:
                raise ValueError(f"Unsupported timing entry: {line}")
            tick, numerator, logdenom = match.groups()
            if not 1 <= int(numerator) <= 32 or not 0 <= int(logdenom or 2) <= 6:
                raise ValueError("Invalid meter")
            signatures.append({"tick": int(tick), "numerator": int(numerator), "denominator": 2**int(logdenom or 2)})
    tempos.sort()
    if not tempos or tempos[0][0] != 0 or len({t for t, b in tempos}) != len(tempos):
        raise ValueError("Missing tick-zero tempo or duplicate tempo anchors")
    ticks = [t for t, b in tempos]
    # Use the shared conversion primitive per constant-tempo segment. This
    # retains even fractional-quarter anchors without rounding them onto a
    # global integer beat grid (the review does not replace the RB3 tempo map).
    maps = [TempoMap([offset, offset + 60000 / tempos[0][1]])]
    for i in range(1, len(tempos)):
        anchor = maps[-1].seconds_at((ticks[i]-ticks[i-1]) / resolution)
        maps.append(TempoMap([anchor, anchor + 60000 / tempos[i][1]]))
    def at(tick):
        i = bisect_right(ticks, tick)-1
        return maps[i].seconds_at((tick-ticks[i]) / resolution)
    groups, markers = {}, []
    for line in sections.get("ExpertSingle", []):
        match = re.fullmatch(r"(\d+)\s*=\s*N\s+(\d+)\s+(\d+)", line)
        if match:
            tick, lane, sustain = map(int, match.groups())
            if lane not in range(8) or (lane in (5, 6) and sustain):
                raise ValueError("Invalid fret/modifier entry")
            group = groups.setdefault(tick, {})
            if lane in group:
                raise ValueError("Duplicate note/modifier at a tick")
            group[lane] = sustain
        elif re.fullmatch(r'\d+\s*=\s*E\s+.*', line):
            markers.append(line)
        elif re.fullmatch(r'\d+\s*=\s*S\s+\d+\s+\d+', line):
            markers.append(line)
        else:
            raise ValueError(f"Unsupported Expert entry: {line}")
    events, issues, source_bounds_issues = [], [], []
    for tick, group in sorted(groups.items()):
        lanes = sorted(l for l in group if l < 5)
        opened = 7 in group
        if not lanes and not opened:
            raise ValueError("Orphan technique modifier")
        if lanes and opened:
            raise ValueError("Open note and frets at the same attack")
        start = at(tick)
        ends = {str(l): at(tick+group[l]) for l in lanes or [7]}
        if not math.isfinite(start) or start < 0 or any(not math.isfinite(e) or e < start for e in ends.values()):
            raise ValueError("Generated note outside original audio duration")
        if start >= duration or any(e > duration+.1 for e in ends.values()):
            if not allow_audio_overrun:
                raise ValueError("Generated note outside original audio duration")
            source_bounds_issues.append({"tick":tick,"start":start,"end":max(ends.values()),
                                        "audio_duration":duration,
                                        "seconds_past_audio":max(ends.values())-duration})
        events.append({"source_id": f"ff2:{identity}:{len(events):06d}", "tick": tick,
                       "start": start, "end": max(ends.values()), "lanes": lanes,
                       "sustain_ticks": {str(l): group[l] for l in lanes or [7]},
                       "ends_by_lane": ends, "open": opened, "force": 5 in group,
                       "tap": 6 in group, "pitch": None, "confidence": None,
                       "evidence_kind": "model_authored_chart_event"})
    if not events:
        raise ValueError("No Expert guitar events")
    counts = {"events": len(events), "gems": sum(len(e["lanes"]) or 1 for e in events),
              "chords": sum(len(e["lanes"]) > 1 for e in events),
              "opens": sum(e["open"] for e in events), "force_markers": sum(e["force"] for e in events),
              "taps": sum(e["tap"] for e in events), "sustains": sum(e["end"] > e["start"] for e in events)}
    for i, event in enumerate(events):
        reasons = []
        if event["open"]: reasons.append("open_note")
        if event["force"]: reasons.append("force_marker")
        if event["tap"]: reasons.append("tap_marker")
        if len(event["lanes"]) > 3 or (len(event["lanes"]) == 3 and 0 in event["lanes"] and 4 in event["lanes"]):
            reasons.append("fret_hand_constraint")
        if i+1 < len(events) and event["end"] > events[i+1]["start"]:
            reasons.append("overlapping_sustain")
        if len(set(event["ends_by_lane"].values())) > 1: reasons.append("unequal_chord_sustains")
        if reasons: issues.append({"source_id": event["source_id"], "start": event["start"], "reasons": reasons})
    return {"schema_version": 1, "events": events, "counts": counts,
            "timing": {"resolution": resolution, "offset_seconds": offset,
                       "tempos": [{"tick": t, "bpm1000": b} for t, b in tempos],
                       "time_signatures": signatures},
            "raw_markers": {"expert": markers, "global": sections.get("Events", [])},
            "compatibility_issues": issues, "source_bounds_issues": source_bounds_issues,
            "production_admitted": False}


def _audio_bounds_warning(parsed):
    issues=parsed.get("source_bounds_issues",[])
    if not issues:
        return None
    overrun=max(e["seconds_past_audio"] for e in issues)
    return (f"{len(issues)} Autochart event(s) extend past the audio end (maximum {overrun:.3f} seconds). "
            "Original notes and holds are preserved for diagnosis; this review is not valid for RB3 export.")


def make_job(options, runtime, source, digest, folder):
    temperature, top_p = (.9, .95) if options.preset == "tight" else (.95, .98)
    return {"schemaVersion": 1, "jobId": folder.name, "generatorId": GENERATOR,
            "generator": runtime["generator"], "engineVersion": runtime["engine_version"],
            "audioPath": str(source), "audioSha256": digest, "originalAudioSha256": digest,
            "sourceTransform": {"kind": "original", "leadInSilenceMs": 0},
            "outputDir": str(folder/"engine-output"), "cacheDir": str(folder/"engine-cache"),
            "demucsWorkspace": str(folder/"engine-cache/separation"),
            "timingWorkspace": str(folder/"engine-cache/timing"),
            "title": options.title or options.source.stem,
            "metadata": {"title": options.title or options.source.stem, "artist": options.artist or "Unknown Artist"},
            "difficulty": "expert", "hardwareMode": options.device, "keepStems": False,
            "engine": {"modelsFolder": str((options.models or default_models()).resolve())},
            "generation": {"presetId": options.preset, "controls": {"seedMode": "fixed"},
                           "resolved": {"difficulty": "expert", "seed": options.seed,
                                        "temperature": temperature, "topP": top_p,
                                        "timingDetector": "beat_this_custom_timing",
                                        "timingSmoothing": {"enabled": True, "bpmRound": .5},
                                        "knobs": {k: None for k in ("speed", "chords", "hopos", "taps", "movement")},
                                        "solos": True, "forceSolo": False, "stripSustains": False}}}


def _stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def run_engine(command, folder, env, timeout, progress, cancel):
    """Bounded file-backed capture; cancellation kills only our process tree."""
    stdout, stderr = folder/"engine-stdout.jsonl", folder/"engine-stderr.log"
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    started = time.monotonic()
    with stdout.open("xb") as out, stderr.open("xb") as err:
        process = subprocess.Popen(command, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                   env=env, creationflags=flags)
        try:
            with stdout.open("r", encoding="utf-8", errors="replace") as reader:
                pending = ""
                while True:
                    if cancel.is_set(): raise FretformerCancelled("Fretformer generation cancelled")
                    if time.monotonic()-started > timeout: raise TimeoutError("Fretformer time limit exceeded")
                    if stdout.stat().st_size+stderr.stat().st_size > 128*1024*1024:
                        raise RuntimeError("Fretformer log size limit exceeded")
                    pending += reader.read(256*1024)
                    lines = pending.split("\n")
                    pending = lines.pop()
                    if len(pending) > 16*1024*1024: raise RuntimeError("Oversized engine progress event")
                    for line in lines:
                        try: event = json.loads(line)
                        except ValueError: continue
                        if event.get("type") == "stage":
                            progress(f"Fretformer: {event.get('stage')} — {event.get('status')}")
                        elif event.get("type") in ("runtime_fallback", "error"):
                            progress(json.dumps(event))
                    if process.poll() is not None:
                        break
                    time.sleep(.1)
            if process.returncode:
                tail = stderr.read_bytes()[-4000:].decode("utf-8", errors="replace")
                raise RuntimeError(f"Fretformer engine exited {process.returncode}. {tail} See {stdout}")
        finally:
            _stop_process(process)
    return time.monotonic()-started


def _baseline(path, digest):
    if path is None: return None
    path = Path(path).resolve()
    source = _json(path/"source/source.json")
    if source.get("sha256") != digest:
        raise ValueError("A/B baseline is not the exact same source audio (SHA-256 mismatch)")
    charts_path = path/"analysis/charts.json"
    events = _json(charts_path)["guitar"]["expert"]
    if not events: raise ValueError("A/B baseline contains no Expert guitar")
    normalized = []
    for e in events:
        start, end = float(e["start"]), float(e["end"])
        lanes = e["lanes"]
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start or not lanes or any(type(l) is not int or l not in range(5) for l in lanes):
            raise ValueError("Invalid A/B baseline event")
        normalized.append({"start": start, "end": end, "lanes": lanes,
                           "ends_by_lane": {str(l): end for l in lanes},
                           "source_id": e.get("source_id", ""), "force": False, "tap": False, "open": False})
    return {"folder": str(path), "chart_sha256": sha256(charts_path),
            "events": sorted(normalized, key=lambda e: e["start"]),
            "technique_status": "baseline has no explicit technique markers"}


def generate_fretformer(options, progress=print, cancel=None):
    """Generate a fresh lossless Expert review, never a packageable RB3 draft."""
    cancel = cancel or threading.Event()
    source = options.source.expanduser().resolve()
    if not source.is_file(): raise FileNotFoundError(source)
    if type(options.seed) is not int or not 0 <= options.seed <= 2**31-2: raise ValueError("Invalid seed")
    if options.preset not in ("standard", "tight"): raise ValueError("Invalid preset")
    if options.device not in ("auto", "webgpu", "cuda", "cpu"): raise ValueError("Invalid device")
    if not math.isfinite(options.timeout) or options.timeout <= 0: raise ValueError("Invalid timeout")
    progress("Verifying official Autochart 0.2.1 and Fretformer 2 assets")
    runtime = verify_installation(options.autochart or default_installation(), options.models or default_models())
    digest = sha256(source)
    baseline = _baseline(options.baseline, digest)
    if cancel.is_set(): raise FretformerCancelled("Cancelled before generation")
    folder = options.output.resolve()/f"fretformer2-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:10]}"
    folder.mkdir(parents=True, exist_ok=False)
    provenance = {"schema_version": 1, "backend": GENERATOR, "production_admitted": False,
                  "authoring_policy": {"canonical_expert": "original_autochart_output",
                                       "project_guitar_rules_applied": False,
                                       "rb3_compatibility_adaptations": False},
                  "source": {"path": str(source), "sha256": digest}, "runtime": runtime,
                  "seed": options.seed, "preset": options.preset, "audio_transform": "none",
                  "baseline": {k: v for k, v in baseline.items() if k != "events"} if baseline else None,
                  "license": {"application": "AGPL-3.0-or-later", "model": "CC-BY-NC-SA-4.0",
                              "training_permissions_and_overlap": "not established"}}
    try:
        local_audio = folder/("source"+source.suffix.lower())
        with source.open("rb") as src, local_audio.open("xb") as dest:
            shutil.copyfileobj(src, dest)
        if sha256(local_audio) != digest or sha256(source) != digest:
            raise ValueError("Source changed while copying")
        job = make_job(options, runtime, local_audio, digest, folder)
        (folder/"engine-output").mkdir()
        (folder/"engine-cache").mkdir()
        _save(folder/"job.json", job)
        _save(folder/"provenance.json", provenance)
        env = os.environ.copy()
        for key in ("ELECTRON_RUN_AS_NODE", "AUTOCHART_ONNX_TRANSCRIBER_DEVICE"):
            env.pop(key, None)
        env["AUTOCHART_FFMPEG_PATH"] = runtime["ffmpeg"]
        elapsed = run_engine([runtime["node"], runtime["entry"], "generate", "--job", str(folder/"job.json")],
                             folder, env, options.timeout, progress, cancel)
        result_path = folder/"engine-output/result.json"
        result = _json(result_path)
        if result.get("status") != "completed" or result.get("generatorId") != GENERATOR or result.get("jobId") != job["jobId"]:
            raise ValueError(f"Invalid/failed engine result: {result.get('error', result.get('status'))}")
        chart = _contained(folder/"engine-output", result["chartPath"])
        report_path = _contained(folder/"engine-output", result["reportPath"])
        report = _json(report_path)
        if report.get("generatorId") != GENERATOR or report.get("difficulty") != "expert" or report.get("seed") != options.seed:
            raise ValueError("Engine report does not match requested generation")
        if any(report.get("decode_issues", {}).get(k, 0) for k in ("orphan_modifiers", "orphan_positions", "notes_without_position", "duplicate_positions")):
            raise ValueError("Engine reported malformed chart tokens; raw output retained for diagnosis")
        duration = float(report["timing"]["audioDuration"])
        chart_hash = sha256(chart)
        identity = hashlib.sha256((digest+chart_hash+json.dumps(job["generation"], sort_keys=True)).encode()).hexdigest()[:24]
        parsed = parse_expert_chart(chart.read_text(encoding="utf-8-sig"), identity, duration, allow_audio_overrun=True)
        if report.get("event_count") != parsed["counts"]["events"]:
            raise ValueError("Engine event count disagrees with parsed chart")
        if sha256(local_audio) != digest or sha256(source) != digest:
            raise ValueError("Source audio changed during generation")
        warnings = list(report.get("chart_validation", {}).get("warnings", []))
        upstream_incomplete = bool(warnings or report.get("chart_validation", {}).get("charted_until_seconds") is not None)
        incomplete = bool(upstream_incomplete or parsed["source_bounds_issues"])
        if _audio_bounds_warning(parsed):
            warnings.append(_audio_bounds_warning(parsed))
        warnings.append("Experimental model-authored Expert review; independent audio support and training-data admission are unverified.")
        warnings.append("RB3 technique adaptation, lower difficulties and packaging are not enabled for this backend.")
        if parsed["compatibility_issues"]:
            warnings.append(f"{len(parsed['compatibility_issues'])} events require explicit RB3 compatibility handling; the preview preserves them.")
        provenance.update(elapsed_seconds=elapsed, engine_result_sha256=sha256(result_path),
                          raw_chart_sha256=chart_hash, raw_report_sha256=sha256(report_path),
                          engine_provenance=result.get("provenance"), source_duration=duration,
                          upstream_chart_complete=not upstream_incomplete,
                          source_bounds_valid=not bool(parsed["source_bounds_issues"]))
        _save(folder/"provenance.json", provenance)
        _save(folder/"expert-events.json", parsed)
        from .song_checks import write_song_checks
        progress("Checking whole-song guitar coverage and repeated patterns (notes stay unchanged)")
        checks = write_song_checks(folder, parsed, duration)
        from .fretformer_preview import create_fretformer_preview
        review = create_fretformer_preview(folder, local_audio, parsed, duration,
                    options.title or source.stem, options.artist, warnings, baseline, checks=checks)
        result = {"status": "fretformer_incomplete_review" if incomplete else "fretformer_review",
                  "title": options.title or source.stem, "artist": options.artist,
                  "chart": str(chart), "authoring_policy": "original_autochart_output",
                  "folder": str(folder), "review": str(review), "warnings": warnings,
                  "counts": {"guitar": {"expert": parsed["counts"]["events"]}},
                  "details": parsed["counts"], "package": None, "production_admitted": False,
                  "elapsed_seconds": elapsed, "chart_profile": "Fretformer 2 Expert (research)",
                  "song_checks": {"status":checks["status"],"flag_count":len(checks["findings"]),"report":str(folder/"song-checks.json")}}
        _save(folder/"result.json", result)
        progress(f"Fretformer review: {review}")
        return result
    except BaseException as exc:
        _save(folder/"failure.json", {"status": "cancelled" if isinstance(exc, FretformerCancelled) else "failed",
                                     "error": str(exc), "production_admitted": False})
        raise


def review_fretformer(run, output=Path("output"), baseline=None):
    """New review from hash-verified cached output; no inference or source edits."""
    run = Path(run).resolve()
    provenance = _json(run/"provenance.json")
    job = _json(run/"job.json")
    recovering = not (run/"result.json").exists()
    previous = {} if recovering else _json(run/"result.json")
    if recovering:
        failure = _json(run/"failure.json")
        if failure.get("error") != "Generated note outside original audio duration":
            raise ValueError("Only an audio-end review rejection can be recovered this way")
    elif previous.get("status") not in ("fretformer_review", "fretformer_incomplete_review"):
        raise ValueError("Expected a completed Fretformer research run")
    source = _contained(run, job["audioPath"])
    digest = provenance["source"]["sha256"]
    if sha256(source) != digest or job.get("audioSha256") != digest:
        raise ValueError("Cached source audio changed")
    engine_result_path = run/"engine-output/result.json"
    if not recovering and sha256(engine_result_path) != provenance["engine_result_sha256"]:
        raise ValueError("Cached engine result changed")
    engine_result = _json(engine_result_path)
    if engine_result.get("status")!="completed" or engine_result.get("generatorId")!=GENERATOR or engine_result.get("jobId")!=job["jobId"]:
        raise ValueError("Cached engine did not complete the requested generation")
    chart = _contained(run/"engine-output", engine_result["chartPath"])
    report_path = _contained(run/"engine-output", engine_result["reportPath"])
    if not recovering and (sha256(chart) != provenance["raw_chart_sha256"] or sha256(report_path) != provenance["raw_report_sha256"]):
        raise ValueError("Cached chart/report changed")
    report = _json(report_path)
    if report.get("generatorId")!=GENERATOR or report.get("difficulty")!="expert" or report.get("seed")!=job["generation"]["resolved"]["seed"]:
        raise ValueError("Cached report does not match the requested generation")
    if any(report.get("decode_issues",{}).get(k,0) for k in ("orphan_modifiers","orphan_positions","notes_without_position","duplicate_positions")):
        raise ValueError("Cached chart has malformed decoded tokens")
    identity = hashlib.sha256((digest+sha256(chart)+json.dumps(job["generation"], sort_keys=True)).encode()).hexdigest()[:24]
    parsed = parse_expert_chart(chart.read_text(encoding="utf-8-sig"), identity, float(report["timing"]["audioDuration"]), allow_audio_overrun=True)
    if report.get("event_count") != parsed["counts"]["events"]:
        raise ValueError("Cached report event count disagrees with the chart")
    if recovering:
        provenance.update(engine_result_sha256=sha256(engine_result_path),raw_chart_sha256=sha256(chart),
                          raw_report_sha256=sha256(report_path),source_duration=float(report["timing"]["audioDuration"]),
                          recovery="Original import rejected audio-end overrun; hashes checkpointed during recovery")
        previous={"status":"fretformer_incomplete_review","warnings":[
            "Recovered completed Autochart output without rerunning inference. Original source and chart are unchanged.",
            "Diagnostic review only; RB3 export and packaging remain disabled."],
            "counts":{"guitar":{"expert":len(parsed["events"])}},"details":parsed["counts"],
            "package":None,"production_admitted":False,"chart_profile":"Fretformer 2 Expert (research)"}
    if _audio_bounds_warning(parsed):
        previous={**previous,"status":"fretformer_incomplete_review", "warnings":list(previous["warnings"])}
        if _audio_bounds_warning(parsed) not in previous["warnings"]:
            previous["warnings"].append(_audio_bounds_warning(parsed))
    comparison = _baseline(baseline, digest)
    folder = Path(output).resolve()/f"fretformer-review-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:10]}"
    folder.mkdir(parents=True, exist_ok=False)
    local_audio = folder/source.name
    shutil.copyfile(source, local_audio)
    if sha256(local_audio) != digest: raise ValueError("Cached audio changed while copying")
    (folder/"engine-output/chart").mkdir(parents=True)
    shutil.copyfile(chart, folder/"engine-output/chart/notes.chart")
    shutil.copyfile(report_path, folder/"engine-output/chart/full_song_report.json")
    _save(folder/"expert-events.json", parsed)
    provenance.update(review_mode="cached_output_no_inference", origin_run=str(run),
                      baseline={k:v for k,v in comparison.items() if k!="events"} if comparison else None)
    _save(folder/"provenance.json", provenance)
    from .song_checks import write_song_checks
    checks = write_song_checks(folder, parsed, report["timing"]["audioDuration"], source_run=run)
    from .fretformer_preview import create_fretformer_preview
    path = create_fretformer_preview(folder, local_audio, parsed, report["timing"]["audioDuration"],
                                    job["title"], job["metadata"]["artist"], previous["warnings"], comparison, checks=checks)
    result = {**previous, "folder": str(folder), "review": str(path),
              "title": job["title"], "artist": job["metadata"]["artist"],
              "chart": str(folder/"engine-output/chart/notes.chart"),
              "mode": "cached_output_no_inference",
              "song_checks": {"status":checks["status"],"flag_count":len(checks["findings"]),"report":str(folder/"song-checks.json")}}
    _save(folder/"result.json", result)
    return result
