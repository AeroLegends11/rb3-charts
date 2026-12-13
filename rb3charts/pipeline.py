from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
from copy import deepcopy
import json
from math import isfinite
import re
import shutil
import traceback
from .model import Options, save_json
from .audio import decode, fingerprint, separate, expose_stems, write_guitar_stereo_views, read_mono, write_padded_audio, detect_chart_profile, prepare_guitar_audio
from .timing import analyze_tempo
from .transcribe import analyze_band_guitar_voice, pitched, neural_drums, import_gm_drums, electronic_bass_events, band_guitar_lead_events, guitar_voice_candidates
from .chart import ELECTRONIC_SUSTAIN_SECONDS, BAND_GUITAR_SUSTAIN_SECONDS, map_pitched, clean, reductions, overdrive, align_drum_activations, enforce_playability, analyze_patterns, conform_expert_to_reference
from .midi import write_midi
from .validate import validate, report_text
from .export import write_import, compile_rb3, find_onyx
from .preview import create_preview
from .assessment import (
    analyze_structure_diagnostics,
    assess_chart,
    write_song_review_notes,
    write_batch_review,
)
from .events import write_event_trace
from .audio_motifs import analyze_guitar_repetitions
from .phrases import (
    analyze_guitar_lane_quality,
    author_guitar_phrases,
    select_lead_phrases,
)
from .regression import (
    compute_regression_metrics,
    git_state,
    hash_file,
    reductions_entry,
    runtime_versions,
    stage_entry,
    summarize_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = {".mp3",".wav",".flac",".ogg",".m4a",".aiff",".aif",".wma"}


def _new_output_folder(base_output: Path, artist: str, title: str):
    slug=re.sub(r"[^a-zA-Z0-9]+","_",artist+"_"+title).strip("_")[:48] or "song"
    folder=base_output.resolve()/f"{slug}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    for part in ("source","audio","analysis","midi","metadata","logs","rb3"):
        (folder/part).mkdir(parents=True,exist_ok=True)
    return folder


def _record_stage_snapshot(store: dict, instrument: str, stage: str, notes):
    payload=store.setdefault(instrument,{"instrument":instrument,"source_join":"source_id","stages":[]})
    payload["stages"].append(stage_entry(stage,notes))


def _record_reduction_snapshot(store: dict, instrument: str, charts: dict):
    payload=store.setdefault(instrument,{"instrument":instrument,"source_join":"source_id","stages":[]})
    payload["reductions"]=reductions_entry("after_reductions",charts)


def _tempo_from_payload(payload: dict):
    from .model import TempoMap

    return TempoMap(payload["beats"],payload.get("numerator",4),payload.get("confidence",0.0),payload.get("warnings",[]))


def _notes_from_payload(rows):
    from .model import Note

    return [
        Note(
            start=float(row["start"]),
            end=float(row["end"]),
            lanes=tuple(int(lane) for lane in row["lanes"]),
            confidence=float(row.get("confidence",1.0)),
            source_id=str(row.get("source_id","")),
            pitch=(float(row["pitch"]) if row.get("pitch") is not None else None),
            toms=tuple(int(item) for item in row.get("toms",())),
        )
        for row in rows
    ]


def _load_accepted_event_groups(
    analysis_folder: Path,
    instrument: str,
    report_paths=None,
):
    groups=[]
    paths=(
        sorted(report_paths)
        if report_paths is not None
        else sorted(analysis_folder.glob(f"{instrument}-*-events.json"))
    )
    for report_path in paths:
        payload=json.loads(report_path.read_text(encoding="utf-8"))
        events=payload.get("events",[])
        if not isinstance(events,list):
            continue
        accepted=[dict(row) for row in events if isinstance(row,dict) and row.get("accepted")]
        if accepted:
            groups.append(accepted)
    return groups


def _focus_band_guitar_events(
    path, events, beat_period, experimental=False, *, focus_policy="legacy",
):
    kwargs={"concurrent_voice":True} if experimental else {}
    if focus_policy != "legacy":
        kwargs["focus_policy"] = focus_policy
    return band_guitar_lead_events(path,events,beat_period,**kwargs)


def _author_band_guitar_candidate(
    raw, chord_evidence, tempo, duration, audio_repetitions=None, *,
    experimental_voice=False, local_mapping=False,
):
    notes=map_pitched(
        raw,
        "guitar",
        "range",
        BAND_GUITAR_SUSTAIN_SECONDS,
        **({"local_context": True, "tempo": tempo} if local_mapping else {}),
    )
    stages=[stage_entry("after_map_pitched",notes)]
    notes=[note for note in notes if note.start<duration and note.end>note.start]
    for note in notes:
        note.end=min(duration,note.end)
    notes,playability=enforce_playability(
        notes,
        "guitar",
        tempo,
        "band",
        phrase_aware=True,
    )
    stages.append(stage_entry("after_enforce_playability",notes))
    notes,reference_conformance=conform_expert_to_reference(
        notes,
        tempo,
        "guitar",
    )
    stages.append(stage_entry("after_conform_expert_to_reference",notes))
    notes,phrase_authoring=author_guitar_phrases(
        notes,
        tempo,
        chord_evidence=chord_evidence,
        audio_repetitions=audio_repetitions,
        sustain_threshold=BAND_GUITAR_SUSTAIN_SECONDS,
        experimental_voice=experimental_voice,
    )
    stages.append(stage_entry("after_author_guitar_phrases",notes))
    return {
        "raw":raw,
        "notes":notes,
        "playability":playability,
        "reference_conformance":reference_conformance,
        "phrase_authoring":phrase_authoring,
        "stages":stages,
    }


def _refine_band_guitar_attack_voice(
    path, baseline, chord_evidence, tempo, duration, audio_repetitions=None, *,
    experimental_voice=False, local_mapping=False,
):
    from .attack_voice import correct_repeated_attack_octaves

    raw, report = correct_repeated_attack_octaves(
        path, baseline["raw"], baseline["notes"], chord_evidence, tempo
    )
    result = dict(baseline, attack_voice=report)
    if not report["proposed_corrections"]:
        return result
    candidate = _author_band_guitar_candidate(
        raw, chord_evidence, tempo, duration, audio_repetitions,
        experimental_voice=experimental_voice,
        **({"local_mapping": True} if local_mapping else {}),
    )
    requested = {
        row["source_id"]: row["pitch"] for row in raw
        if "attack_voice_evidence" in row
    }

    def preserved(note):
        return (
            note.source_id, note.start, note.end, note.confidence, note.toms,
            tuple(lane - note.lanes[0] for lane in note.lanes),
        )

    reasons = []
    if [preserved(note) for note in candidate["notes"]] != [
        preserved(note) for note in baseline["notes"]
    ]:
        reasons.append("source timing, identity, duration, confidence or chord shape changed")
    elif any(
        new.pitch != requested.get(old.source_id, old.pitch)
        for old, new in zip(baseline["notes"], candidate["notes"])
    ):
        reasons.append("final pitch did not match complete-family proposal")
    before = baseline["phrase_authoring"]
    after = candidate["phrase_authoring"]
    for key in (
        "collapsed_contour_runs", "long_same_lane_runs", "max_same_lane_run",
        "long_varied_pitch_runs", "max_varied_pitch_run",
    ):
        if after["lane_quality"][key] > before["lane_quality"][key]:
            reasons.append(f"lane quality worsened: {key}")
    if (
        after["final_motif_consistency"]["inconsistent_exact_repeat_pairs"]
        > before["final_motif_consistency"]["inconsistent_exact_repeat_pairs"]
    ):
        reasons.append("final exact-repeat conflicts increased")
    if not reasons:
        from .repeat_fingering import exact_repeat_pairs

        by_source = {note.source_id: note for note in candidate["notes"]}
        original_by_source = {
            note.source_id: note for note in baseline["notes"]
        }
        for left, right, _ in exact_repeat_pairs(baseline["notes"], tempo):
            if (
                [note.lanes for note in left] == [note.lanes for note in right]
                and [by_source[note.source_id].lanes for note in left]
                != [by_source[note.source_id].lanes for note in right]
            ):
                reasons.append("previously equal exact-repeat pair changed")
                break
        for match in before["final_motif_consistency"].get("matches", ()):
            pitch_changed = any(
                by_source[source].pitch != original_by_source[source].pitch
                for source in match["source_ids"] + match["target_ids"]
            )
            if pitch_changed and any(
                abs(
                    by_source[right].pitch - by_source[left].pitch
                    - match["transposition"]
                ) > 1
                for left, right in zip(match["source_ids"], match["target_ids"])
            ):
                report.setdefault("superseded_pitch_projections", []).append({
                    "source_ids": match["source_ids"],
                    "target_ids": match["target_ids"],
                    "reason": "independently corrected pitches no longer support old transposition",
                })
                continue
            if (
                [by_source[source].lanes for source in match["source_ids"]]
                != [by_source[source].lanes for source in match["target_ids"]]
            ):
                reasons.append("previously accepted motif projection changed")
                break
    if reasons:
        report.update(status="authoring_rejected", rejection_reasons=reasons)
        return result
    report.update(
        status="applied", applied_corrections=report["proposed_corrections"]
    )
    candidate["attack_voice"] = report
    return candidate


def _select_stereo_guitar_candidate(baseline_notes, baseline_authoring, candidates):
    baseline_quality=baseline_authoring["lane_quality"]
    baseline_attacks=len(baseline_notes)
    report={
        "schema_version":1,
        "method":"source-only safety gate after severe collapsed-contour detection",
        "baseline":{
            "expert_attacks":baseline_attacks,
            "lane_quality":baseline_quality,
        },
        "candidates":{},
        "selected":None,
    }
    eligible=[]
    for side,candidate in sorted(candidates.items()):
        quality=candidate["phrase_authoring"]["lane_quality"]
        attacks=len(candidate["notes"])
        ratio=attacks/max(1,baseline_attacks)
        rejections=[]
        if quality["collapsed_contour_runs"]>=baseline_quality["collapsed_contour_runs"]:
            rejections.append("did not reduce collapsed contours")
        if quality["long_same_lane_runs"]>baseline_quality["long_same_lane_runs"]:
            rejections.append("increased long same-lane runs")
        if quality["max_same_lane_run"]>baseline_quality["max_same_lane_run"]:
            rejections.append("increased maximum same-lane run")
        if not .98<=ratio<=1.02:
            rejections.append("Expert attack count differs by more than 2%")
        report["candidates"][side]={
            "expert_attacks":attacks,
            "attack_ratio":round(ratio,4),
            "lane_quality":quality,
            "eligible":not rejections,
            "rejections":rejections,
        }
        if not rejections:
            eligible.append((
                quality["collapsed_contour_runs"],
                quality["long_same_lane_runs"],
                quality["max_same_lane_run"],
                abs(1-ratio),
                side,
            ))
    if eligible:
        report["selected"]=min(eligible)[-1]
    return report["selected"],report


def _localized_stereo_guitar_candidate(
    baseline_notes,
    baseline_authoring,
    candidate,
    tempo,
):
    windows=[
        row for row in baseline_authoring["lane_quality"]["runs"]
        if row["collapsed_contour"]
    ]
    notes=[]
    window_reports=[]
    for window in windows:
        baseline_window=[
            note for note in baseline_notes
            if window["start"]<=note.start<=window["end"]
        ]
        candidate_window=[
            note for note in candidate["notes"]
            if window["start"]<=note.start<=window["end"]
        ]
        minimum=max(1,(len(baseline_window)+1)//2)
        maximum=max(minimum,int(len(baseline_window)*1.5))
        window_reports.append({
            "start":window["start"],
            "end":window["end"],
            "baseline_attacks":len(baseline_window),
            "candidate_attacks":len(candidate_window),
            "minimum_attacks":minimum,
            "maximum_attacks":maximum,
            "eligible":minimum<=len(candidate_window)<=maximum,
        })
    if not windows or not all(row["eligible"] for row in window_reports):
        return None,{
            "windows":window_reports,
            "rejection":"candidate attack count outside a collapsed window is unbounded",
        }
    notes.extend(
        note for note in baseline_notes
        if not any(
            window["start"]<=note.start<=window["end"]
            for window in windows
        )
    )
    notes.extend(
        note for note in candidate["notes"]
        if any(
            window["start"]<=note.start<=window["end"]
            for window in windows
        )
    )
    notes.sort(key=lambda note:note.start)
    phrase_authoring=deepcopy(baseline_authoring)
    phrase_authoring["lane_quality"]=analyze_guitar_lane_quality(
        notes,
        tempo,
    )
    phrase_authoring["stereo_role_splice"]={
        "scope":"collapsed windows only",
        "windows":window_reports,
    }
    return {
        **candidate,
        "notes":notes,
        "phrase_authoring":phrase_authoring,
        "localized_windows":window_reports,
    },{
        "windows":window_reports,
        "rejection":None,
    }


def _replay_provenance(source_folder: Path, consumed_inputs: list[Path], options_payload: dict, profile_payload: dict):
    return {
        "mode":"cached_replay",
        "replay_source_folder":str(source_folder),
        "consumed_inputs":[{"path":str(path),"sha256":hash_file(path)} for path in sorted(consumed_inputs,key=lambda row:str(row))],
        "settings":options_payload,
        "chart_profile":profile_payload,
        "git":git_state(ROOT),
        "runtime_versions":runtime_versions(),
        "timestamp_utc":datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z"),
    }


def _write_package_input_manifest(folder: Path):
    folder=Path(folder).resolve()
    paths=(
        folder/"import"/"notes.mid",
        folder/"import"/"song.wav",
        folder/"import"/"song.ini",
    )
    save_json(folder/"analysis"/"package-inputs.json",{
        "schema_version":1,
        "files":[
            {
                "path":str(path.relative_to(folder)).replace("\\","/"),
                "sha256":hash_file(path),
            }
            for path in paths
        ],
    })


def _verify_package_input_manifest(folder: Path):
    folder=Path(folder).resolve()
    path=folder/"analysis"/"package-inputs.json"
    if not path.is_file():
        return False
    try:
        payload=json.loads(path.read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Package-input manifest is malformed"
        ) from exc
    if not isinstance(payload,dict):
        raise RuntimeError("Package-input manifest is malformed")
    files=payload.get("files")
    if (
        payload.get("schema_version")!=1
        or not isinstance(files,list)
        or not all(isinstance(item,dict) for item in files)
    ):
        raise RuntimeError("Package-input manifest is malformed")
    expected_paths={
        "import/notes.mid",
        "import/song.wav",
        "import/song.ini",
    }
    manifest_paths={
        str(item.get("path","")).replace("\\","/")
        for item in files
    }
    if manifest_paths!=expected_paths or len(files)!=3:
        raise RuntimeError("Package-input manifest is incomplete")
    for item in files:
        relative=Path(str(item.get("path","")))
        candidate=(folder/relative).resolve()
        if folder not in candidate.parents:
            raise RuntimeError("Package-input manifest path escapes the run folder")
        if not candidate.is_file():
            raise RuntimeError(f"Reviewed package input is missing: {relative}")
        if hash_file(candidate)!=item.get("sha256"):
            raise RuntimeError(
                f"Reviewed package input changed after validation: {relative}"
            )
    return True

def _fretformer_guitar_expert(options, source, folder, log):
    """Run opt-in Fretformer 2 and apply the strict RB3 policy; never packages blocked output."""
    from .fretformer import FretformerOptions, generate_fretformer
    from .fretformer_compat import adapt_expert
    run=generate_fretformer(
        FretformerOptions(
            source=source,output=folder/"fretformer2",
            autochart=options.fretformer_autochart,models=options.fretformer_models,
            title=options.title,artist=options.artist,seed=options.fretformer_seed,
            preset=options.fretformer_preset,device=options.device,
        ),
        progress=log,
    )
    if run["status"]!="fretformer_review":
        raise RuntimeError("Fretformer 2 output is incomplete; no RB3 chart was authored from it")
    run_folder=Path(run["folder"])
    parsed=json.loads((run_folder/"expert-events.json").read_text(encoding="utf-8"))
    adaptation=adapt_expert(parsed)
    analysis=folder/"analysis"
    save_json(analysis/"guitar-fretformer-events.json",parsed)
    save_json(analysis/"guitar-fretformer-adaptation.json",{
        **{k:v for k,v in adaptation.items() if k!="notes"},
        "generation_folder":str(run_folder),
        "provenance":json.loads((run_folder/"provenance.json").read_text(encoding="utf-8")),
        "notes_after":adaptation["notes"],
    })
    if adaptation["status"]=="blocked":
        kinds=sorted({r for item in adaptation["blocked"] for r in item["reasons"]})
        raise RuntimeError(
            f"Fretformer 2 Guitar cannot be exported to RB3 without losing chart decisions: "
            f"{len(adaptation['blocked'])} events blocked ({', '.join(kinds)}). "
            "See analysis/guitar-fretformer-adaptation.json."
        )
    return adaptation,{
        "backend":"fretformer2","gate":"not applied; model-authored Expert preserved",
        "before":len(adaptation["notes"]),"after":len(adaptation["notes"]),"removed":0,
        "peak_four_second_nps":0,
    }


def _write_fretformer_trace(folder, adaptation, expert_chart):
    """Backend-aware ancestry: model events to adaptations and retained difficulties."""
    retained={}
    for difficulty,notes in expert_chart.items():
        for note in notes:
            for source_id in note.source_id.split("+"):
                retained.setdefault(source_id,[]).append(difficulty)
    decisions={}
    for item in adaptation["decisions"]:
        decisions.setdefault(item["source_id"],[]).append(item)
    save_json(folder/"analysis"/"guitar-fretformer-trace.json",{
        "schema_version":1,"evidence_kind":"model_authored_chart_event",
        "audio_corroboration":"none; pitch and confidence are unknown",
        "events":[{"source_id":n.source_id,"start":n.start,"end":n.end,"lanes":list(n.lanes),
                   "adaptations":decisions.get(n.source_id,[]),
                   "difficulties":retained.get(n.source_id,[])} for n in adaptation["notes"]],
    })


def generate(options: Options, progress=print):
    source=options.source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Audio file not found: {source}")
    if not options.instruments or any(i not in ("guitar","bass","drums","keys") for i in options.instruments):
        raise ValueError("Select at least one supported instrument")
    if options.chart_profile not in ("auto","band","electronic"):
        raise ValueError("Chart profile must be 'auto', 'band' or 'electronic'")
    if options.guitar_generator not in ("current","fretformer2"):
        raise ValueError("Guitar generator must be 'current' or 'fretformer2'")
    fretformer_guitar=options.guitar_generator=="fretformer2"
    if fretformer_guitar and "guitar" not in options.instruments:
        raise ValueError("The Fretformer 2 Guitar generator requires Guitar to be selected")
    if fretformer_guitar and (options.guitar_audio is not None or options.guitar_channel is not None):
        raise ValueError("Fretformer 2 charts the original source audio; assisted guitar input is not supported")
    if fretformer_guitar and options.experimental_guitar_voice:
        raise ValueError("Experimental guitar voice applies only to the current Guitar generator")
    assisted=options.guitar_audio is not None or options.guitar_channel is not None
    if assisted and "guitar" not in options.instruments:
        raise ValueError("Assisted guitar audio requires Guitar to be selected")
    if options.guitar_channel not in (None,"left","right"):
        raise ValueError("Guitar channel must be 'left' or 'right'")
    if options.guitar_audio is not None and not options.guitar_audio.is_file():
        raise FileNotFoundError(f"Guitar audio not found: {options.guitar_audio}")
    metadata={k:getattr(options,k) for k in ("title","artist","album","year","genre")}
    metadata["chart_profile"]=options.chart_profile
    if options.experimental_guitar_voice:
        metadata["experimental_guitar_voice"]=True
    if fretformer_guitar:
        metadata["guitar_generator"]="fretformer2"
    bpm_hint=None
    try:
        import mutagen
        tags=mutagen.File(source,easy=True)
        if tags:
            for k in ("title","artist","album","year","genre"):
                metadata[k]=metadata[k] or (tags.get("date" if k=="year" else k,[""])[0])
            try:bpm_hint=float(tags.get("bpm",[0])[0]) or None
            except (TypeError,ValueError):bpm_hint=None
    except Exception:
        pass
    metadata["title"]=metadata["title"] or source.stem
    metadata["artist"]=metadata["artist"] or "Unknown Artist"
    metadata["genre"]=metadata["genre"] or "Other"
    digest=fingerprint(source)
    song_id="rb3c_"+digest[:12]
    folder=_new_output_folder(options.output,metadata["artist"],metadata["title"])
    logfile=folder/"logs"/"generation.log"
    def log(message):
        text=str(message)
        with logfile.open("a",encoding="utf-8") as f:
            f.write(text+"\n")
        try:
            progress(text)
        except UnicodeEncodeError:
            # Library callers may supply `print` backed by a legacy Windows
            # code page. Keep the UTF-8 log intact and degrade display only.
            progress(text.encode("ascii",errors="replace").decode("ascii"))
    save_json(folder/"source"/"source.json",{"path":str(source),"sha256":digest})
    save_json(folder/"metadata"/"options.json",asdict(options))
    try:
        log("Decoding source audio")
        wav=folder/"source"/"decoded.wav"
        duration=decode(source,wav,log)
        if options.stems:
            stems={p.stem:p for p in options.stems.resolve().glob("*.wav")}
            log("Using supplied stems (must share source timing)")
        elif options.guitar_audio and set(options.instruments)=={"guitar"}:
            stems={}
            log("Guitar-only assisted input: automatic separation is not needed")
        elif fretformer_guitar and set(options.instruments)=={"guitar"}:
            stems={}
            log("Fretformer 2 Guitar charts the original audio: separation is not needed")
        else:
            stems=separate(wav,ROOT/"cache"/"stems",options.quality,options.device,log)
        profile_stems=dict(stems)
        if assisted:
            guitar_source=options.guitar_audio or stems.get("guitar")
            if not guitar_source:
                raise ValueError("No guitar audio is available for channel selection")
            prepared=folder/"source"/"guitar-assisted.wav"
            guitar_provenance=prepare_guitar_audio(
                guitar_source,wav,prepared,log,options.guitar_channel,
            )
            if "guitar" in stems:
                stems["guitar-unassisted"]=stems["guitar"]
            stems["guitar"]=prepared
            save_json(folder/"analysis"/"guitar-source.json",guitar_provenance)
            metadata["guitar_source_mode"]="assisted"
            if not profile_stems:
                profile_stems={"guitar":stems["guitar"]}
        stems=expose_stems(stems,folder/"source"/"stems",log)
        guitar_stereo_views=(
            {} if assisted else write_guitar_stereo_views(
                stems.get("guitar"),folder/"source"/"stems",log
            )
        )
        save_json(folder/"analysis"/"stems.json",stems)
        if options.chart_profile=="auto":
            resolved_profile,profile_evidence=detect_chart_profile(profile_stems,metadata["genre"])
            log(f"Automatic charting style: {resolved_profile} ({profile_evidence['reason']})")
        else:
            resolved_profile=options.chart_profile
            profile_evidence={"resolved":resolved_profile,"reason":"manual override","genre":metadata["genre"]}
        metadata["chart_profile_requested"]=options.chart_profile
        metadata["chart_profile"]=resolved_profile
        save_json(folder/"analysis"/"chart-profile.json",profile_evidence)
        log("Analyzing tempo and beat positions")
        y,sr=read_mono(stems.get("drums",wav))
        tempo=analyze_tempo(
            y, sr, duration, options.bpm, options.first_beat, options.meter,
            options.beats_file, bpm_hint, prefer_constant=True,
        )
        save_json(folder/"analysis"/"tempo.json",asdict(tempo))
        charts={}
        playability={}
        reference_conformance={}
        pattern_stabilization={}
        lead_focus={}
        voice_continuity={}
        phrase_authoring={}
        guitar_audio_repetitions=None
        stage_snapshots={}
        warnings=[]
        if options.experimental_guitar_voice:
            warnings.append(
                "Experimental register suppression and seed-chord policies are enabled. "
                "This candidate was rejected by listening review and is not the default."
            )
        if assisted:
            warnings.append(
                "Assisted Guitar uses explicitly selected source audio; source origin "
                "is user-supplied. This is not automatic separation or role recognition."
            )
        ordered=list(options.instruments)
        if resolved_profile=="electronic" and "drums" in ordered:
            ordered.remove("drums")
            ordered.insert(0,"drums")
        for instrument in ordered:
            log(f"Generating {instrument} Expert chart")
            chord_evidence=None
            if instrument=="guitar" and fretformer_guitar:
                adaptation,playability[instrument]=_fretformer_guitar_expert(options,source,folder,log)
                notes=adaptation["notes"]
                warnings.append(
                    "Guitar Expert is an experimental Fretformer 2 model-authored chart; pitch, "
                    "confidence and audio corroboration are unknown and it is not production-admitted."
                )
                if adaptation["decisions"]:
                    warnings.append(
                        f"Guitar: {len(adaptation['decisions'])} documented RB3 adaptations "
                        "(see analysis/guitar-fretformer-adaptation.json)."
                    )
                _record_stage_snapshot(stage_snapshots,instrument,"after_fretformer_adaptation",notes)
                log("Reducing guitar: Expert → Hard → Medium → Easy")
                charts[instrument]=reductions(notes,instrument,tempo)
                _record_reduction_snapshot(stage_snapshots,instrument,charts[instrument])
                _write_fretformer_trace(folder,adaptation,charts[instrument])
                continue
            stem=stems.get("piano" if instrument=="keys" else instrument)
            if resolved_profile=="electronic" and instrument in ("guitar","bass"):
                role_sources=(("guitar",) if assisted else ("other","piano","guitar")) if instrument=="guitar" else ("bass","other")
                stem=next((stems.get(name) for name in role_sources if stems.get(name)),None)
            if not stem:
                warnings.append(f"{instrument}: stem unavailable; instrument omitted")
                continue
            import soundfile as sf
            if abs(sf.info(stem).duration-duration)>0.15:
                raise ValueError(f"{instrument} stem length differs from source; use stems aligned to the original audio")
            if instrument=="drums":
                gm=options.stems/"drums.mid" if options.stems else None
                if gm and gm.exists():
                    notes=clean(import_gm_drums(gm),instrument)
                else:
                    notes=clean(neural_drums(stem,options.confidence,options.device,log,folder/"analysis"),instrument)
                    warnings.append("ADTOF distinguishes kick, snare, tom, hi-hat and cymbal. Tom height and ride versus crash remain simplified; Pro Drum markers need listening review.")
                _record_stage_snapshot(
                    stage_snapshots,instrument,"after_clean_drums",notes
                )
            else:
                if resolved_profile=="electronic" and instrument in ("guitar","bass"):
                    source_names=role_sources
                    candidates=[]
                    for source_name in source_names:
                        candidate_stem=stems.get(source_name)
                        if candidate_stem:
                            log(f"Analyzing {source_name} stem for electronic {instrument} role")
                            candidates.append(pitched(candidate_stem,instrument,options.confidence,log,source_name,True,
                                                      tempo=tempo,analysis_folder=folder/"analysis"))
                    candidate_count=sum(len(group) for group in candidates)
                    if instrument=="guitar":
                        raw,lead_focus[instrument]=select_lead_phrases(candidates)
                    else:
                        raw=electronic_bass_events(candidates,charts.get("drums",{}).get("expert",[]))
                    if instrument=="guitar":
                        warnings.append(f"Electronic lead focus retained {len(raw)} of {candidate_count} pitched candidates using phrase voice continuity.")
                else:
                    raw=pitched(stem,instrument,options.confidence,log,
                                refine_articulations=(
                                    resolved_profile=="band" and instrument=="guitar"
                                ),
                                tempo=tempo,analysis_folder=folder/"analysis",
                                octave_evidence=(
                                    resolved_profile=="band"
                                    and instrument=="guitar"
                                    and options.quality=="precision"
                                ))
                    if resolved_profile=="band" and instrument=="guitar":
                        log("Selecting the lead-guitar contour from ambiguous pitched candidates")
                        chord_candidates=[dict(event) for event in raw]
                        raw,lead_focus[instrument]=_focus_band_guitar_events(
                            stem,raw,60/tempo.bpm,options.experimental_guitar_voice,
                        )
                        chord_evidence={
                            "candidates":guitar_voice_candidates(chord_candidates,lead_focus[instrument]),
                            "focus":lead_focus[instrument],
                        }
                        focus=lead_focus[instrument]
                        warnings.append(
                            f"Guitar lead focus resolved {focus.get('groups_resolved',0)} ambiguous onset groups "
                            f"and removed {focus.get('sequential_outliers_removed',0)} unsupported sequential pitch spikes."
                        )
                save_json(folder/"analysis"/f"{instrument}-transcription.json",raw)
                if resolved_profile=="band" and instrument=="guitar":
                    voice_continuity[instrument]=analyze_band_guitar_voice(raw,tempo)
                    save_json(folder/"analysis"/"guitar-voice-continuity.json",
                              voice_continuity[instrument])
                notes=map_pitched(raw,instrument,
                                  "electronic_lead" if resolved_profile=="electronic" and instrument=="guitar" else "range",
                                  0.09 if resolved_profile=="electronic" and instrument!="guitar"
                                  else BAND_GUITAR_SUSTAIN_SECONDS
                                  if resolved_profile=="band" and instrument=="guitar"
                                  else 0.22)
                _record_stage_snapshot(
                    stage_snapshots,instrument,"after_map_pitched",notes
                )
            notes=[n for n in notes if n.start<duration and n.end>n.start]
            for n in notes:
                n.end=min(duration,n.end)
            if not notes:
                if instrument!="drums":
                    write_event_trace(folder/"analysis",instrument,raw,[])
                warnings.append(f"{instrument}: no confident notes; omitted")
                continue
            notes,playability[instrument]=enforce_playability(notes,instrument,tempo,resolved_profile,
                                                           phrase_aware=instrument=="guitar")
            _record_stage_snapshot(
                stage_snapshots,instrument,"after_enforce_playability",notes
            )
            if resolved_profile=="band" and instrument in ("guitar","bass","keys"):
                notes,reference_conformance[instrument]=conform_expert_to_reference(notes,tempo,instrument)
                _record_stage_snapshot(
                    stage_snapshots,
                    instrument,
                    "after_conform_expert_to_reference",
                    notes,
                )
            if instrument=="guitar":
                if (
                    resolved_profile=="band"
                    and options.quality=="precision"
                    and guitar_audio_repetitions is None
                ):
                    log("Comparing repeated multi-second guitar regions")
                    guitar_audio_repetitions=analyze_guitar_repetitions(stem)
                    save_json(
                        folder/"analysis"/"guitar-audio-repetitions.json",
                        guitar_audio_repetitions,
                    )
                notes,phrase_authoring[instrument]=author_guitar_phrases(
                    notes,tempo,chord_evidence=chord_evidence,
                    audio_repetitions=guitar_audio_repetitions,
                    experimental_voice=options.experimental_guitar_voice,
                    sustain_threshold=(
                        ELECTRONIC_SUSTAIN_SECONDS
                        if resolved_profile=="electronic"
                        else BAND_GUITAR_SUSTAIN_SECONDS
                    ),
                )
                attack_voice_allowed = True
                if (
                    resolved_profile=="band"
                    and options.quality=="precision"
                    and phrase_authoring[instrument]["lane_quality"][
                        "collapsed_contour_runs"
                    ]>0
                    and guitar_stereo_views
                ):
                    log(
                        "Severe guitar contour collapse detected; evaluating "
                        "panned channel roles"
                    )
                    stereo_candidates={}
                    for side in ("left","right"):
                        label=f"guitar-{side}-channel"
                        channel=guitar_stereo_views.get(label)
                        if not channel:
                            continue
                        channel_events=pitched(
                            channel,
                            "guitar",
                            options.confidence,
                            log,
                            label,
                            True,
                            tempo=tempo,
                            analysis_folder=folder/"analysis",
                        )
                        channel_raw,channel_focus=_focus_band_guitar_events(
                            channel,
                            channel_events,
                            60/tempo.bpm,
                            options.experimental_guitar_voice,
                        )
                        save_json(
                            folder/"analysis"/f"guitar-stereo-{side}-transcription.json",
                            channel_raw,
                        )
                        candidate=_author_band_guitar_candidate(
                            channel_raw,
                            {
                                "candidates":guitar_voice_candidates(channel_events,channel_focus),
                                "focus":channel_focus,
                            },
                            tempo,
                            duration,
                            guitar_audio_repetitions,
                            experimental_voice=options.experimental_guitar_voice,
                        )
                        candidate["focus"]=channel_focus
                        stereo_candidates[side]=candidate
                    selected,stereo_report=_select_stereo_guitar_candidate(
                        notes,
                        phrase_authoring[instrument],
                        stereo_candidates,
                    )
                    selection_scope="whole song"
                    if selected is None:
                        localized_candidates={}
                        localized_inputs={}
                        for side,candidate in stereo_candidates.items():
                            localized,localized_input=_localized_stereo_guitar_candidate(
                                notes,
                                phrase_authoring[instrument],
                                candidate,
                                tempo,
                            )
                            localized_inputs[side]=localized_input
                            if localized is not None:
                                localized_candidates[side]=localized
                        localized_selected,localized_report=(
                            _select_stereo_guitar_candidate(
                                notes,
                                phrase_authoring[instrument],
                                localized_candidates,
                            )
                            if localized_candidates else (None,{
                                "schema_version":1,
                                "method":"source-only localized safety gate",
                                "baseline":{
                                    "expert_attacks":len(notes),
                                    "lane_quality":phrase_authoring[
                                        instrument
                                    ]["lane_quality"],
                                },
                                "candidates":{},
                                "selected":None,
                            })
                        )
                        localized_report["inputs"]=localized_inputs
                        stereo_report["localized"]=localized_report
                        if localized_selected is not None:
                            selected=localized_selected
                            selection_scope="collapsed windows"
                            stereo_candidates=localized_candidates
                            stereo_report["selected"]=(
                                f"{selected}-localized"
                            )
                    save_json(
                        folder/"analysis"/"guitar-stereo-authoring.json",
                        stereo_report,
                    )
                    if selected is not None:
                        attack_voice_allowed = False
                        candidate=stereo_candidates[selected]
                        notes=candidate["notes"]
                        phrase_authoring[instrument]=candidate[
                            "phrase_authoring"
                        ]
                        if selection_scope=="whole song":
                            raw=candidate["raw"]
                            lead_focus[instrument]=candidate["focus"]
                            playability[instrument]=candidate["playability"]
                            reference_conformance[instrument]=candidate[
                                "reference_conformance"
                            ]
                            stage_snapshots[instrument]={
                                "instrument":instrument,
                                "source_join":"source_id",
                                "stages":candidate["stages"],
                            }
                            voice_continuity[
                                instrument
                            ]=analyze_band_guitar_voice(raw,tempo)
                            save_json(
                                folder/"analysis"/f"{instrument}-transcription.json",
                                raw,
                            )
                            save_json(
                                folder/"analysis"/"guitar-voice-continuity.json",
                                voice_continuity[instrument],
                            )
                        else:
                            _record_stage_snapshot(
                                stage_snapshots,
                                instrument,
                                "after_stereo_role_splice",
                                notes,
                            )
                        warnings.append(
                            f"Guitar stereo role selected the {selected} channel "
                            f"for {selection_scope} "
                            "after removing a severe collapsed contour without "
                            "inflating attack density or same-lane runs."
                        )
                    else:
                        warnings.append(
                            "Panned guitar alternatives were rejected because "
                            "they inflated density or worsened same-lane runs."
                        )
                if resolved_profile == "band" and options.quality == "precision":
                    if attack_voice_allowed:
                        candidate = _refine_band_guitar_attack_voice(
                            stem,
                            {
                                "raw": raw, "notes": notes,
                                "phrase_authoring": phrase_authoring[instrument],
                                "playability": playability[instrument],
                                "reference_conformance": reference_conformance[instrument],
                            },
                            chord_evidence, tempo, duration,
                            guitar_audio_repetitions,
                            experimental_voice=options.experimental_guitar_voice,
                        )
                        attack_voice = candidate["attack_voice"]
                        if attack_voice["applied_corrections"]:
                            raw, notes = candidate["raw"], candidate["notes"]
                            phrase_authoring[instrument] = candidate["phrase_authoring"]
                            playability[instrument] = candidate["playability"]
                            reference_conformance[instrument] = candidate["reference_conformance"]
                            stage_snapshots[instrument]["stages"] = candidate["stages"][:-1]
                            voice_continuity[instrument] = analyze_band_guitar_voice(raw, tempo)
                            save_json(folder/"analysis"/"guitar-transcription.json", raw)
                            save_json(folder/"analysis"/"guitar-voice-continuity.json", voice_continuity[instrument])
                    else:
                        attack_voice = {
                            "status": "stereo_role_selected",
                            "applied_corrections": 0,
                        }
                    save_json(folder/"analysis"/"guitar-attack-voice.json", attack_voice)
                    log(
                        f"Guitar attack voice: {attack_voice['status']}; "
                        f"{attack_voice['applied_corrections']} complete-family octave corrections"
                    )
                changed=phrase_authoring[instrument]["chord_sections"]["notes_changed"]
                if changed:
                    warnings.append(
                        f"Guitar phrase authoring inferred {changed} power-chord attacks "
                        "inside repeated, source-supported texture sections."
                    )
                _record_stage_snapshot(stage_snapshots,instrument,"after_author_guitar_phrases",notes)
            removed=playability[instrument]["removed"]
            if removed:
                warnings.append(f"{instrument}: playability gate removed {removed} crowded attacks; retained {playability[instrument]['after']} with a peak four-second density of {playability[instrument]['peak_four_second_nps']:.2f}/s.")
            log(f"Reducing {instrument}: Expert → Hard → Medium → Easy")
            charts[instrument]=reductions(notes,instrument,tempo)
            _record_reduction_snapshot(
                stage_snapshots,instrument,charts[instrument]
            )
            if instrument!="drums":
                write_event_trace(folder/"analysis",instrument,raw,charts[instrument]["expert"])
        phrases={i:overdrive(parts,tempo,duration) for i,parts in charts.items()}
        patterns={instrument:analyze_patterns(parts["expert"],tempo,instrument) for instrument,parts in charts.items()}
        for instrument,details in pattern_stabilization.items():
            patterns.setdefault(instrument,{})["stabilization"]=details
        for instrument,pattern in patterns.items():
            families=pattern["recurring_pattern_families"]
            if families:
                warnings.append(f"{instrument}: detected {families} recurring four-note pattern families and favored their attacks during playability filtering.")
        if resolved_profile=="electronic":
            warnings.append("Electronic profile maps lead synth/piano hooks to Guitar and low synth plus kick-supported pulses to Bass. Review role choices by listening.")
        corrections=align_drum_activations(charts["drums"],tempo,phrases.get("drums",[]),duration) if "drums" in charts else []
        structure_diagnostics=analyze_structure_diagnostics(
            charts,tempo,duration
        )
        save_json(folder/"analysis"/"timing-adjustments.json",corrections)
        save_json(
            folder/"analysis"/"structure-diagnostics.json",
            structure_diagnostics,
        )
        save_json(folder/"analysis"/"playability.json",playability)
        save_json(folder/"analysis"/"patterns.json",patterns)
        save_json(folder/"analysis"/"reference-conformance.json",reference_conformance)
        save_json(folder/"analysis"/"pattern-stabilization.json",pattern_stabilization)
        save_json(folder/"analysis"/"lead-focus.json",lead_focus)
        save_json(folder/"analysis"/"phrase-authoring.json",phrase_authoring)
        save_json(folder/"analysis"/"charts.json",charts)
        save_json(folder/"analysis"/"overdrive.json",phrases)
        for instrument,payload in stage_snapshots.items():
            save_json(folder/"analysis"/f"{instrument}-stage-snapshots.json",payload)
        log("Writing tempo-aware Rock Band MIDI")
        midi=folder/"midi"/"notes.mid"
        lead=write_midi(midi,tempo,charts,duration,phrases)
        gain=write_padded_audio(wav,folder/"audio"/"song.wav",lead)
        metadata.update({"song_id":song_id,"source_seconds":duration,"lead_seconds":lead,"gain":gain,
                         "preview_ms":round((lead+min(30,duration*0.25))*1000),
                         "analysis_mode":"complete_audio_reanalysis"})
        save_json(folder/"metadata"/"song.json",metadata)
        report=validate(charts,tempo,duration,midi)
        report["warnings"].extend(warnings)
        (folder/"validation_report.txt").write_text(report_text(report),encoding="utf-8")
        save_json(folder/"validation_report.json",report)
        if not report["passed"]:
            raise RuntimeError("Chart validation failed. See validation_report.txt")
        log("Creating audible timing check and chart review")
        create_preview(
            folder,
            charts,
            tempo,
            lead,
            metadata,
            voice_continuity,
            resolved_profile,
            patterns,
            structure_diagnostics,
        )
        missing=[i for i in options.instruments if i not in charts]
        assessment=assess_chart(
            charts,
            patterns,
            playability,
            resolved_profile,
            missing,
            structure_diagnostics,
            phrase_authoring,
        )
        difficulty_tiers={name:item["difficulty_tier"] for name,item in assessment["instruments"].items() if "difficulty_tier" in item}
        write_import(folder/"import",midi,folder/"audio"/"song.wav",metadata,charts,difficulty_tiers)
        _write_package_input_manifest(folder)
        save_json(folder/"analysis"/"quality-assessment.json",assessment)
        write_song_review_notes(folder/"review_notes.md",metadata["title"],metadata["artist"],assessment)
        result={"status":"draft_ready","folder":str(folder),"review":str(folder/"review.html"),"review_notes":str(folder/"review_notes.md"),"title":metadata["title"],"artist":metadata["artist"],"chart_profile_requested":options.chart_profile,"chart_profile":resolved_profile,"analysis_mode":"complete_audio_reanalysis","assessment":assessment,"warnings":report["warnings"],"counts":report["counts"],"missing_instruments":missing,"package":None,"xbox_tested":False}
        if options.compile:
            log("Compiling with Onyx and its Magma toolchain")
            try:
                result["package"]=str(compile_rb3(folder/"import",folder,song_id,options.onyx or find_onyx(),log))
                result["status"]="compiled_needs_playtest"
            except Exception as exc:
                log(f"Compilation failed: {exc}")
                result["status"]="compile_failed"
                result["warnings"].append(str(exc))
        save_json(folder/"result.json",result)
        log(f"Finished: {result['status']} — {folder}")
        return result
    except Exception:
        log(traceback.format_exc())
        save_json(folder/"result.json",{"status":"failed","folder":str(folder)})
        raise

def package_existing(folder, progress=print, onyx=None):
    """Compile an already generated and reviewed run without re-analysis."""
    folder=Path(folder).resolve()
    result_path=folder/"result.json"
    metadata_path=folder/"metadata"/"song.json"
    validation_path=folder/"validation_report.json"
    required=(result_path,metadata_path,validation_path,folder/"import"/"notes.mid",folder/"import"/"song.wav",folder/"import"/"song.ini")
    missing=[str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Reviewed chart is incomplete: "+", ".join(missing))
    result=json.loads(result_path.read_text(encoding="utf-8"))
    report=json.loads(validation_path.read_text(encoding="utf-8"))
    if not report.get("passed"):
        raise RuntimeError("Chart validation did not pass; packaging was stopped")
    metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
    logfile=folder/"logs"/"generation.log"
    def log(message):
        text=str(message)
        with logfile.open("a",encoding="utf-8") as stream:stream.write(text+"\n")
        try:progress(text)
        except UnicodeEncodeError:progress(text.encode("ascii",errors="replace").decode("ascii"))
    recheck_inputs=(
        folder/"analysis"/"charts.json",
        folder/"analysis"/"tempo.json",
    )
    current_recheck=all(path.is_file() for path in recheck_inputs)
    if current_recheck:
        recheck=validate_existing_run(folder)
        if not recheck["passed"]:
            raise RuntimeError(
                "Current chart revalidation failed; packaging was stopped"
            )
        log("Current structural and package-input revalidation passed")
        result["validation_recheck"]="passed"
        result["validation_recheck_report"]=str(
            folder/"validation_recheck_report.json"
        )
    elif not _verify_package_input_manifest(folder):
        warning=(
            "Legacy run has no package-input manifest; package inputs could "
            "not be checked for changes after validation."
        )
        result.setdefault("warnings",[]).append(warning)
        log(warning)
        result["validation_recheck"]="legacy_unavailable"
        result["validation_recheck_report"]=None
    else:
        result["validation_recheck"]="legacy_manifest_only"
        result["validation_recheck_report"]=None
    log("Packaging reviewed chart with Onyx and Magma")
    try:
        package=compile_rb3(folder/"import",folder,metadata["song_id"],onyx or find_onyx(),log)
        result.update({"status":"compiled_needs_playtest","package":str(package),"xbox_tested":False})
        log(f"Reviewed chart package created: {package}")
    except Exception as exc:
        result["status"]="compile_failed"
        result.setdefault("warnings",[]).append(str(exc))
        log(f"Packaging failed: {exc}")
    save_json(result_path,result)
    return result


def validate_existing_run(folder):
    """Recheck an existing draft without changing its authored artifacts."""
    folder=Path(folder).resolve()
    charts_path=folder/"analysis"/"charts.json"
    tempo_path=folder/"analysis"/"tempo.json"
    metadata_path=folder/"metadata"/"song.json"
    midi_path=folder/"import"/"notes.mid"
    required=(charts_path,tempo_path,metadata_path,midi_path)
    missing=[str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run validation inputs are incomplete: "+", ".join(missing)
        )
    chart_payload=json.loads(charts_path.read_text(encoding="utf-8"))
    charts={
        instrument:{
            difficulty:_notes_from_payload(notes)
            for difficulty,notes in difficulties.items()
        }
        for instrument,difficulties in chart_payload.items()
    }
    tempo=_tempo_from_payload(
        json.loads(tempo_path.read_text(encoding="utf-8"))
    )
    metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
    duration=float(metadata.get("source_seconds",0))
    if duration<=0:
        raise ValueError(
            "Run metadata requires a positive source_seconds value"
        )
    report=validate(charts,tempo,duration,midi_path)
    try:
        manifest_verified=_verify_package_input_manifest(folder)
    except RuntimeError as exc:
        manifest_verified=False
        report["errors"].append(str(exc))
    if manifest_verified:
        report["package_input_manifest"]="verified"
    else:
        report["package_input_manifest"]="missing_or_invalid"
        if not any(
            "package input" in error.lower()
            for error in report["errors"]
        ):
            report["warnings"].append(
                "Package-input manifest is missing; audio and song.ini "
                "post-validation integrity could not be verified."
            )
    report["passed"]=not report["errors"]
    (folder/"validation_recheck_report.txt").write_text(
        report_text(report),encoding="utf-8"
    )
    save_json(folder/"validation_recheck_report.json",report)
    return report


def validate_existing_runs(root, output=None):
    """Recheck every draft below a root and retain individual failures."""
    root=Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Validation root does not exist: {root}")
    run_folders=sorted({
        path.parent.parent
        for path in root.rglob("analysis/charts.json")
    })
    if not run_folders:
        raise ValueError(f"No existing draft runs found under: {root}")
    runs=[]
    for folder in run_folders:
        try:
            result=validate_existing_run(folder)
            runs.append({
                "folder":str(folder),
                "passed":result["passed"],
                "errors":result["errors"],
                "warnings":result["warnings"],
            })
        except (EOFError,KeyError,OSError,TypeError,ValueError) as exc:
            runs.append({
                "folder":str(folder),
                "passed":False,
                "errors":[str(exc)],
                "warnings":[],
            })
    passed=sum(item["passed"] for item in runs)
    report={
        "schema_version":1,
        "root":str(root),
        "runs_total":len(runs),
        "runs_passed":passed,
        "runs_failed":len(runs)-passed,
        "runs":runs,
    }
    output=Path(output) if output else root/"validation-batch-report.json"
    save_json(output,report)
    report["output"]=str(output.resolve())
    return report


def replay_cached(
    folder,
    output=None,
    progress=print,
    compile=False,
    onyx=None,
    fretnet_shadow=None,
    experimental_guitar_voice=None,
    guitar_focus_policy=None,
    local_guitar_mapping=None,
    guitar_revision_region=None,
):
    """Replay authoring from cached analysis artifacts without new audio inference."""
    source_folder=Path(folder).resolve()
    analysis_source=source_folder/"analysis"
    metadata_source=source_folder/"metadata"
    required=[analysis_source/"tempo.json",metadata_source/"song.json"]
    missing=[str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Replay source is incomplete: "+", ".join(missing))
    consumed_inputs=set()
    song_path=metadata_source/"song.json"
    song_metadata=json.loads(song_path.read_text(encoding="utf-8"))
    consumed_inputs.add(song_path)
    options_path=metadata_source/"options.json"
    options_payload=(json.loads(options_path.read_text(encoding="utf-8")) if options_path.is_file() else {})
    if experimental_guitar_voice is not None:
        if not isinstance(experimental_guitar_voice,bool):
            raise ValueError("Experimental guitar voice override must be a boolean")
        options_payload["experimental_guitar_voice"]=experimental_guitar_voice
    if guitar_focus_policy is not None:
        options_payload["guitar_focus_policy"] = guitar_focus_policy
    focus_policy = options_payload.get("guitar_focus_policy", "legacy")
    if focus_policy not in ("legacy", "preserve_onsets"):
        raise ValueError(f"Unknown Guitar focus policy: {focus_policy}")
    if local_guitar_mapping is not None:
        options_payload["local_guitar_mapping"] = local_guitar_mapping
    local_mapping = options_payload.get("local_guitar_mapping", False)
    if not isinstance(local_mapping, bool):
        raise ValueError("Local Guitar mapping override must be a boolean")
    if guitar_revision_region is not None:
        if (
            not isinstance(guitar_revision_region, (tuple, list))
            or len(guitar_revision_region) != 2
            or any(isinstance(value, bool) for value in guitar_revision_region)
        ):
            raise ValueError("A Guitar revision requires two source-time seconds")
        guitar_revision_region = tuple(float(value) for value in guitar_revision_region)
        start, end = guitar_revision_region
        if not all(isfinite(value) for value in (start, end)) or start < 0 or end <= start:
            raise ValueError("Invalid source-time Guitar revision interval")
    options_payload["guitar_revision_region"] = guitar_revision_region
    if options_path.is_file():
        consumed_inputs.add(options_path)
    title=song_metadata.get("title") or "Replay"
    artist=song_metadata.get("artist") or "Unknown Artist"
    folder=_new_output_folder(Path(output) if output else source_folder.parent,artist,title)
    logfile=folder/"logs"/"generation.log"

    def log(message):
        text=str(message)
        with logfile.open("a",encoding="utf-8") as stream:
            stream.write(text+"\n")
        try:
            progress(text)
        except UnicodeEncodeError:
            progress(text.encode("ascii",errors="replace").decode("ascii"))

    log("Starting cached replay (no source decoding, stem separation, or model inference)")
    analysis_folder=folder/"analysis"
    copied_candidates=[]
    for path in sorted(analysis_source.glob("*-events.json"))+sorted(analysis_source.glob("*-transcription.json")):
        shutil.copy2(path,analysis_folder/path.name)
        copied_candidates.append(path)
    for shared in ("chart-profile.json","tempo.json","stems.json","guitar-source.json"):
        shared_path=analysis_source/shared
        if shared_path.is_file():
            shutil.copy2(shared_path,analysis_folder/shared)
            copied_candidates.append(shared_path)
    source_json=source_folder/"source"/"source.json"
    decoded_wav=source_folder/"source"/"decoded.wav"
    if source_json.is_file():
        shutil.copy2(source_json,folder/"source"/"source.json")
        consumed_inputs.add(source_json)
    if not decoded_wav.is_file():
        raise FileNotFoundError(f"Replay requires cached decoded audio: {decoded_wav}")
    shutil.copy2(decoded_wav,folder/"source"/"decoded.wav")
    tempo_path=analysis_source/"tempo.json"
    tempo=_tempo_from_payload(json.loads(tempo_path.read_text(encoding="utf-8")))
    consumed_inputs.add(tempo_path)
    profile_path=analysis_source/"chart-profile.json"
    profile_payload=(json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.is_file() else {})
    if profile_path.is_file():
        consumed_inputs.add(profile_path)
    previous_charts_path=analysis_source/"charts.json"
    previous_charts=(json.loads(previous_charts_path.read_text(encoding="utf-8")) if previous_charts_path.is_file() else {})
    if previous_charts_path.is_file():
        consumed_inputs.add(previous_charts_path)
    stems_path=analysis_source/"stems.json"
    cached_stems=(
        json.loads(stems_path.read_text(encoding="utf-8"))
        if stems_path.is_file() else {}
    )
    cached_stems=expose_stems(
        {name:Path(path) for name,path in cached_stems.items()},
        folder/"source"/"stems",
        log,
    )
    guitar_source_path=analysis_source/"guitar-source.json"
    assisted=guitar_source_path.is_file()
    if assisted:
        guitar_provenance=json.loads(guitar_source_path.read_text(encoding="utf-8"))
        guitar_path=cached_stems.get("guitar")
        if not guitar_path or fingerprint(guitar_path)!=guitar_provenance["prepared_sha256"]:
            raise RuntimeError("Assisted guitar audio is missing or changed since generation")
        consumed_inputs.add(guitar_path)
        song_metadata["guitar_source_mode"]="assisted"
    else:
        if options_payload.get("guitar_audio") or options_payload.get("guitar_channel"):
            raise RuntimeError("Assisted replay is missing guitar-source.json provenance")
        write_guitar_stereo_views(
            cached_stems.get("guitar"),folder/"source"/"stems",log
        )
    save_json(analysis_folder/"stems.json",cached_stems)
    resolved_profile=profile_payload.get("resolved") or song_metadata.get("chart_profile") or "band"
    duration=float(song_metadata.get("source_seconds",0))
    if duration<=0:
        import soundfile as sf

        duration=float(sf.info(decoded_wav).duration)
    available_transcriptions=[
        path.name.replace("-transcription.json","")
        for path in analysis_source.glob("*-transcription.json")
    ]
    instruments=tuple(options_payload.get("instruments") or sorted(set(previous_charts)|set(available_transcriptions)) or ("guitar","bass","drums"))
    ordered=list(instruments)
    if resolved_profile=="electronic" and "drums" in ordered:
        ordered.remove("drums")
        ordered.insert(0,"drums")
    charts={}
    playability={}
    reference_conformance={}
    pattern_stabilization={}
    lead_focus={}
    voice_continuity={}
    phrase_authoring={}
    guitar_audio_repetitions=None
    stage_snapshots={}
    warnings=[]
    experimental=bool(options_payload.get("experimental_guitar_voice",False))
    if (focus_policy != "legacy" or local_mapping or guitar_revision_region is not None) and (
        resolved_profile != "band" or "guitar" not in ordered
    ):
        raise ValueError("Experimental Guitar authoring requires a Band Guitar replay")
    if guitar_revision_region is not None:
        if guitar_revision_region[1] > duration:
            raise ValueError("Guitar revision interval exceeds the source duration")
        if "guitar" not in previous_charts:
            raise ValueError("Scoped Guitar revision requires a generated baseline Expert chart")
        warnings.append(
            "Scoped Guitar revision: Expert notes outside the supplied source-time interval "
            "are reused exactly from the generated replay baseline."
        )
    if focus_policy != "legacy":
        warnings.append(
            "Experimental onset-preserving Guitar focus; musical voice ownership is unvalidated."
        )
    if local_mapping:
        warnings.append(
            "Experimental local Guitar pitch dictionaries; whole-song motif passes remain active."
        )
    if experimental:
        warnings.append("Cached replay retains the rejected experimental concurrent-register policy.")
    if assisted:
        warnings.append("Cached replay retains assisted Guitar input; no automatic role recognition is claimed.")
    shadow_payload=None
    shadow_path=None
    if fretnet_shadow is not None:
        shadow_path=Path(fretnet_shadow).resolve()
        if not shadow_path.is_file():
            raise FileNotFoundError(
                f"FretNet shadow evidence not found: {shadow_path}"
            )
        shadow_payload=json.loads(shadow_path.read_text(encoding="utf-8"))
        consumed_inputs.add(shadow_path)
    for instrument in ordered:
        chord_evidence=None
        if instrument=="guitar" and options_payload.get("guitar_generator")=="fretformer2":
            # The accepted Fretformer Expert and its strict-RB3 adaptation are the
            # cached authority; no pitched-candidate authoring applies.
            adaptation_path=analysis_source/"guitar-fretformer-adaptation.json"
            if "guitar" not in previous_charts or not adaptation_path.is_file():
                warnings.append("guitar: cached Fretformer 2 chart unavailable; instrument omitted")
                continue
            for name in ("guitar-fretformer-events.json","guitar-fretformer-adaptation.json"):
                shutil.copy2(analysis_source/name,analysis_folder/name)
                consumed_inputs.add(analysis_source/name)
            expert=_notes_from_payload(previous_charts["guitar"]["expert"])
            saved=json.loads(adaptation_path.read_text(encoding="utf-8"))
            charts[instrument]=reductions(expert,instrument,tempo)
            _record_stage_snapshot(stage_snapshots,instrument,"replay_source_expert",expert)
            _record_reduction_snapshot(stage_snapshots,instrument,charts[instrument])
            _write_fretformer_trace(folder,{"decisions":saved["decisions"],"notes":expert},charts[instrument])
            warnings.append(
                "Guitar Expert is an experimental Fretformer 2 model-authored chart replayed from cache; "
                "pitch, confidence and audio corroboration are unknown."
            )
            continue
        if instrument=="drums":
            if instrument not in previous_charts:
                warnings.append("drums: prior chart unavailable in replay source; instrument omitted")
                continue
            expert=_notes_from_payload(
                previous_charts[instrument]["expert"]
            )
            charts[instrument]=reductions(expert,instrument,tempo)
            _record_stage_snapshot(
                stage_snapshots,
                instrument,
                "replay_source_expert",
                expert,
            )
            _record_reduction_snapshot(
                stage_snapshots,instrument,charts[instrument]
            )
            continue
        if resolved_profile=="electronic" and instrument in ("guitar","bass"):
            report_paths=(
                [analysis_source/"guitar-guitar-events.json"]
                if instrument=="guitar" and assisted
                else sorted(analysis_source.glob(f"{instrument}-*-events.json"))
            )
            if any(not path.is_file() for path in report_paths):
                raise FileNotFoundError("Assisted electronic replay requires guitar-guitar-events.json")
            consumed_inputs.update(report_paths)
            groups=_load_accepted_event_groups(analysis_source,instrument,report_paths)
            if not groups:
                raise FileNotFoundError(f"Cached replay for electronic {instrument} requires {instrument}-*-events.json event reports")
            if instrument=="guitar":
                raw,lead_focus[instrument]=select_lead_phrases(groups)
                save_json(analysis_folder/f"{instrument}-replay-selected.json",raw)
                log(f"Replayed electronic lead selection for {instrument} from cached event reports")
            else:
                raw=electronic_bass_events(groups,charts.get("drums",{}).get("expert",[]))
                save_json(analysis_folder/f"{instrument}-replay-selected.json",raw)
                log("Replayed electronic bass role selection from cached event reports")
        else:
            transcription_path=analysis_source/f"{instrument}-transcription.json"
            if not transcription_path.is_file():
                warnings.append(f"{instrument}: cached transcription missing; instrument omitted")
                continue
            raw=json.loads(transcription_path.read_text(encoding="utf-8"))
            consumed_inputs.add(transcription_path)
            if resolved_profile=="band" and instrument=="guitar":
                primary_report=analysis_source/"guitar-guitar-events.json"
                report_paths=(
                    [primary_report]
                    if primary_report.is_file()
                    else [
                        path for path in sorted(
                            analysis_source.glob("guitar-*-events.json")
                        )
                        if "-channel-events.json" not in path.name
                    ]
                )
                candidate_groups=_load_accepted_event_groups(
                    analysis_source,
                    instrument,
                    report_paths,
                )
                guitar_stem=Path(cached_stems.get("guitar",""))
                if candidate_groups and guitar_stem.is_file():
                    raw,lead_focus[instrument]=_focus_band_guitar_events(
                        guitar_stem,
                        [event for group in candidate_groups for event in group],
                        60/tempo.bpm,
                        experimental,
                        focus_policy=focus_policy,
                    )
                    save_json(
                        analysis_folder/f"{instrument}-transcription.json",raw
                    )
                    log(
                        "Replayed Band guitar lead selection from cached "
                        "candidate evidence and stem"
                    )
                    chord_evidence={
                        "candidates":guitar_voice_candidates(
                            [event for group in candidate_groups for event in group],
                            lead_focus[instrument],
                        ),
                        "focus":lead_focus[instrument],
                    }
                    consumed_inputs.update(report_paths)
                    consumed_inputs.add(stems_path)
                else:
                    warnings.append(
                        "Cached guitar candidate evidence or stem unavailable; "
                        "lead selection and section texture authoring were not replayed."
                    )
            save_json(analysis_folder/f"{instrument}-transcription.json",raw)
        if resolved_profile=="band" and instrument=="guitar":
            voice_continuity[instrument]=analyze_band_guitar_voice(raw,tempo)
            save_json(analysis_folder/"guitar-voice-continuity.json",
                      voice_continuity[instrument])
        notes=map_pitched(raw,instrument,
                          "electronic_lead" if resolved_profile=="electronic" and instrument=="guitar" else "range",
                          0.09 if resolved_profile=="electronic" and instrument!="guitar"
                          else BAND_GUITAR_SUSTAIN_SECONDS
                          if resolved_profile=="band" and instrument=="guitar"
                          else 0.22,
                          **({"local_context": True, "tempo": tempo}
                             if local_mapping and instrument == "guitar" else {}))
        if local_mapping and instrument == "guitar":
            from .chart import guitar_mapping_contexts

            save_json(analysis_folder/"guitar-mapping-contexts.json", {
                "policy": "rests_and_polyphony",
                "scope": "initial mapping only; later motif and authoring passes may link contexts",
                "contexts": [{
                    "start": min(event["start"] for event in context),
                    "end": max(event["end"] for event in context),
                    "source_ids": [event["source_id"] for event in context],
                    "pitches": sorted({event["pitch"] for event in context}),
                } for context in guitar_mapping_contexts(raw, tempo)],
            })
        _record_stage_snapshot(
            stage_snapshots,instrument,"after_map_pitched",notes
        )
        notes=[note for note in notes if note.start<duration and note.end>note.start]
        for note in notes:
            note.end=min(duration,note.end)
        if not notes:
            warnings.append(f"{instrument}: no replay notes after mapping; instrument omitted")
            continue
        notes,playability[instrument]=enforce_playability(notes,instrument,tempo,resolved_profile,phrase_aware=instrument=="guitar")
        _record_stage_snapshot(
            stage_snapshots,instrument,"after_enforce_playability",notes
        )
        if resolved_profile=="band" and instrument in ("guitar","bass","keys"):
            notes,reference_conformance[instrument]=conform_expert_to_reference(notes,tempo,instrument)
            _record_stage_snapshot(
                stage_snapshots,
                instrument,
                "after_conform_expert_to_reference",
                notes,
            )
        if instrument=="guitar":
            if resolved_profile=="band" and guitar_audio_repetitions is None:
                cached_repetitions=analysis_source/"guitar-audio-repetitions.json"
                if cached_repetitions.is_file():
                    guitar_audio_repetitions=json.loads(
                        cached_repetitions.read_text(encoding="utf-8")
                    )
                    consumed_inputs.add(cached_repetitions)
                else:
                    guitar_stem=Path(cached_stems.get("guitar",""))
                    if guitar_stem.is_file():
                        log("Comparing repeated multi-second guitar regions")
                        guitar_audio_repetitions=analyze_guitar_repetitions(
                            guitar_stem
                        )
                if guitar_audio_repetitions is not None:
                    save_json(
                        analysis_folder/"guitar-audio-repetitions.json",
                        guitar_audio_repetitions,
                    )
            notes,phrase_authoring[instrument]=author_guitar_phrases(
                notes,tempo,chord_evidence=chord_evidence,
                audio_repetitions=guitar_audio_repetitions,
                experimental_voice=experimental,
                sustain_threshold=(
                    ELECTRONIC_SUSTAIN_SECONDS
                    if resolved_profile=="electronic"
                    else BAND_GUITAR_SUSTAIN_SECONDS
                ),
            )
            if (
                resolved_profile == "band"
                and options_payload.get("quality", "precision") == "precision"
            ):
                guitar_stem = Path(cached_stems.get("guitar", ""))
                if guitar_stem.is_file() and chord_evidence:
                    candidate = _refine_band_guitar_attack_voice(
                        guitar_stem,
                        {
                            "raw": raw, "notes": notes,
                            "phrase_authoring": phrase_authoring[instrument],
                            "playability": playability[instrument],
                            "reference_conformance": reference_conformance[instrument],
                        },
                        chord_evidence, tempo, duration, guitar_audio_repetitions,
                        experimental_voice=experimental,
                        **({"local_mapping": True} if local_mapping else {}),
                    )
                    attack_voice = candidate["attack_voice"]
                    if attack_voice["applied_corrections"]:
                        raw, notes = candidate["raw"], candidate["notes"]
                        phrase_authoring[instrument] = candidate["phrase_authoring"]
                        playability[instrument] = candidate["playability"]
                        reference_conformance[instrument] = candidate["reference_conformance"]
                        stage_snapshots[instrument]["stages"] = candidate["stages"][:-1]
                        voice_continuity[instrument] = analyze_band_guitar_voice(raw, tempo)
                        save_json(analysis_folder/"guitar-transcription.json", raw)
                        save_json(analysis_folder/"guitar-voice-continuity.json", voice_continuity[instrument])
                else:
                    attack_voice = {
                        "status": "unavailable_candidate_evidence_or_stem",
                        "applied_corrections": 0,
                    }
                save_json(analysis_folder/"guitar-attack-voice.json", attack_voice)
                log(
                    f"Guitar attack voice: {attack_voice['status']}; "
                    f"{attack_voice['applied_corrections']} complete-family octave corrections"
                )
            changed=phrase_authoring[instrument]["chord_sections"]["notes_changed"]
            if changed:
                warnings.append(
                    f"Guitar phrase authoring inferred {changed} power-chord attacks "
                    "inside repeated, source-supported texture sections."
                )
            _record_stage_snapshot(stage_snapshots,instrument,"after_author_guitar_phrases",notes)
            if shadow_payload is not None:
                from .shadow import apply_fretnet_note_shadow

                shadow_notes,shadow_report=apply_fretnet_note_shadow(
                    notes,shadow_payload
                )
                shadow_report.update({
                    "diagnostic_only":True,
                    "source":str(shadow_path),
                    "source_sha256":hash_file(shadow_path),
                })
                save_json(
                    analysis_folder/"guitar-fretnet-shadow.json",
                    shadow_report,
                )
                _record_stage_snapshot(
                    stage_snapshots,
                    instrument,
                    "fretnet_shadow_diagnostic",
                    shadow_notes,
                )
                log(
                    "Recorded diagnostic-only FretNet pitch shadow for "
                    f"{shadow_report['changed']} repeated single guitar "
                    "notes; generated chart unchanged"
                )
        if instrument == "guitar" and guitar_revision_region is not None:
            from .phrases import localize_guitar_revision

            notes, revision = localize_guitar_revision(
                _notes_from_payload(previous_charts["guitar"]["expert"]),
                notes, *guitar_revision_region,
            )
            revision["baseline_run"] = str(source_folder)
            revision["baseline_chart_sha256"] = hash_file(previous_charts_path)
            save_json(analysis_folder/"guitar-local-revision.json", revision)
            if revision["status"] == "rejected":
                raise ValueError("Scoped Guitar revision rejected: " + "; ".join(revision["reasons"]))
            from .repeat_fingering import exact_repeat_pairs

            save_json(
                analysis_folder/"guitar-local-candidate-authoring.json",
                phrase_authoring[instrument],
            )
            repeat_pairs = exact_repeat_pairs(notes, tempo)
            phrase_authoring[instrument] = {
                "method": "Scoped generated-Expert revision with exact outside-note preservation",
                "local_revision": revision,
                "lane_quality": analyze_guitar_lane_quality(notes, tempo),
                "final_motif_consistency": {
                    "exact_repeat_pairs_checked": len(repeat_pairs),
                    "inconsistent_exact_repeat_pairs": sum(
                        [note.lanes for note in left] != [note.lanes for note in right]
                        for left, right, _ in repeat_pairs
                    ),
                },
                "candidate_authoring_report": "guitar-local-candidate-authoring.json",
                "chord_sections": {
                    "status": "unavailable_for_combined_baseline_and_revision",
                },
            }
            playability[instrument]["report_scope"] = "full candidate before scoped revision"
            reference_conformance[instrument]["report_scope"] = "full candidate before scoped revision"
            warnings.append(
                "Scoped revision chord-realization diagnostics are unavailable for the combined graph; "
                "lane/repeat metrics and MIDI validation use the final Expert notes."
            )
            _record_stage_snapshot(
                stage_snapshots, instrument, "after_local_guitar_revision", notes
            )
            log(
                f"Scoped Guitar revision {revision['status']}; "
                f"{revision['protected_attacks']} outside Expert attacks preserved exactly"
            )
        charts[instrument]=reductions(notes,instrument,tempo)
        _record_reduction_snapshot(
            stage_snapshots,instrument,charts[instrument]
        )
        write_event_trace(analysis_folder,instrument,raw,charts[instrument]["expert"])
    phrases={instrument:overdrive(parts,tempo,duration) for instrument,parts in charts.items()}
    patterns={instrument:analyze_patterns(parts["expert"],tempo,instrument) for instrument,parts in charts.items()}
    for instrument,details in pattern_stabilization.items():
        patterns.setdefault(instrument,{})["stabilization"]=details
    if resolved_profile=="electronic":
        warnings.append("Cached replay used electronic role selection from saved event reports.")
    # Replay preserves the already-aligned drum Expert chart from charts.json.
    # Reapplying activation alignment would shift drums twice.
    corrections=[]
    structure_diagnostics=analyze_structure_diagnostics(
        charts,tempo,duration
    )
    save_json(analysis_folder/"timing-adjustments.json",corrections)
    save_json(
        analysis_folder/"structure-diagnostics.json",
        structure_diagnostics,
    )
    save_json(analysis_folder/"playability.json",playability)
    save_json(analysis_folder/"patterns.json",patterns)
    save_json(analysis_folder/"reference-conformance.json",reference_conformance)
    save_json(analysis_folder/"pattern-stabilization.json",pattern_stabilization)
    save_json(analysis_folder/"lead-focus.json",lead_focus)
    save_json(analysis_folder/"phrase-authoring.json",phrase_authoring)
    save_json(analysis_folder/"charts.json",charts)
    save_json(analysis_folder/"overdrive.json",phrases)
    for instrument,payload in stage_snapshots.items():
        save_json(analysis_folder/f"{instrument}-stage-snapshots.json",payload)
    metrics_by_instrument={
        instrument:compute_regression_metrics(payload,tempo)
        for instrument,payload in stage_snapshots.items()
    }
    save_json(
        analysis_folder/"regression-metrics-by-instrument.json",
        {
            "schema_version":1,
            "instruments":metrics_by_instrument,
        },
    )
    for instrument,metrics in metrics_by_instrument.items():
        save_json(
            analysis_folder/f"{instrument}-regression-metrics.json",metrics
        )
        log(f"{instrument}: {summarize_metrics(metrics)}")
    guitar_metrics=metrics_by_instrument.get(
        "guitar",{"instrument":"guitar","stage_count":0,"stage_rates":{},"transitions":[],"reductions":{}}
    )
    save_json(analysis_folder/"regression-metrics.json",guitar_metrics)
    save_json(analysis_folder/"replay-provenance.json",_replay_provenance(source_folder,sorted(consumed_inputs|set(copied_candidates),key=lambda row:str(row)),options_payload,profile_payload))
    log("Writing tempo-aware Rock Band MIDI from cached replay")
    midi=folder/"midi"/"notes.mid"
    lead=write_midi(midi,tempo,charts,duration,phrases)
    gain=write_padded_audio(decoded_wav,folder/"audio"/"song.wav",lead)
    metadata=dict(song_metadata)
    if experimental:
        metadata["experimental_guitar_voice"]=True
    else:
        metadata.pop("experimental_guitar_voice",None)
    metadata["authoring_experiments"] = [
        name for name, enabled in (
            ("onset-preserving-focus", focus_policy != "legacy"),
            ("local-guitar-mapping", local_mapping),
            ("scoped-guitar-revision", guitar_revision_region is not None),
        ) if enabled
    ]
    metadata.update({
        "source_seconds":duration,
        "lead_seconds":lead,
        "gain":gain,
        "preview_ms":round((lead+min(30,duration*0.25))*1000),
        "analysis_mode":"cached_replay",
        "replay_source_folder":str(source_folder),
    })
    metadata.setdefault("album","")
    metadata.setdefault("year","")
    metadata.setdefault("genre","Other")
    save_json(folder/"metadata"/"song.json",metadata)
    save_json(folder/"metadata"/"options.json",options_payload)
    report=validate(charts,tempo,duration,midi)
    report["warnings"].extend(warnings)
    (folder/"validation_report.txt").write_text(report_text(report),encoding="utf-8")
    save_json(folder/"validation_report.json",report)
    if not report["passed"]:
        raise RuntimeError("Cached replay validation failed. See validation_report.txt")
    create_preview(
        folder,
        charts,
        tempo,
        lead,
        metadata,
        voice_continuity,
        resolved_profile,
        patterns,
        structure_diagnostics,
    )
    missing=[instrument for instrument in instruments if instrument not in charts]
    assessment=assess_chart(
        charts,
        patterns,
        playability,
        resolved_profile,
        missing,
        structure_diagnostics,
        phrase_authoring,
    )
    difficulty_tiers={name:item["difficulty_tier"] for name,item in assessment["instruments"].items() if "difficulty_tier" in item}
    write_import(folder/"import",midi,folder/"audio"/"song.wav",metadata,charts,difficulty_tiers)
    _write_package_input_manifest(folder)
    save_json(analysis_folder/"quality-assessment.json",assessment)
    write_song_review_notes(folder/"review_notes.md",metadata["title"],metadata["artist"],assessment)
    result={"status":"draft_ready","folder":str(folder),"review":str(folder/"review.html"),
            "review_notes":str(folder/"review_notes.md"),"title":metadata["title"],"artist":metadata["artist"],
            "chart_profile_requested":song_metadata.get("chart_profile_requested",resolved_profile),
            "chart_profile":resolved_profile,"analysis_mode":"cached_replay",
            "replay_source_folder":str(source_folder),"assessment":assessment,"warnings":report["warnings"],
            "counts":report["counts"],"missing_instruments":missing,"package":None,"xbox_tested":False}
    if compile:
        log("Compiling cached replay with Onyx and its Magma toolchain")
        try:
            result["package"]=str(compile_rb3(folder/"import",folder,metadata["song_id"],onyx or find_onyx(),log))
            result["status"]="compiled_needs_playtest"
        except Exception as exc:
            result["status"]="compile_failed"
            result["warnings"].append(str(exc))
            log(f"Compilation failed: {exc}")
    save_json(folder/"result.json",result)
    log(f"Finished cached replay: {result['status']} — {folder}")
    return result

def batch(options, progress=print):
    from dataclasses import replace
    if options.guitar_audio is not None or options.guitar_channel is not None:
        raise ValueError("Assisted guitar input is single-song only; generate each song separately")
    files=sorted(p for p in options.source.iterdir() if p.suffix.lower() in SUPPORTED)
    if not files:
        raise ValueError("No supported audio files in selected folder")
    results=[]
    for file in files:
        try:
            results.append(generate(replace(options,source=file,title="",artist=""),progress))
        except Exception as exc:
            results.append({"source":str(file),"status":"failed","error":str(exc)})
    options.output.mkdir(parents=True,exist_ok=True)
    stamp=f"{datetime.now():%Y%m%d_%H%M%S}"
    save_json(options.output/f"batch_report_{stamp}.json",results)
    review_path=options.output/f"batch_review_{stamp}.md"
    write_batch_review(review_path,results)
    progress(f"Batch assessment written: {review_path}")
    return results
