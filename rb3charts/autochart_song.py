"""One song session: untouched Autochart guitar plus the existing band engines."""
from dataclasses import dataclass, replace
from pathlib import Path
import math
import os
import shutil
import threading
import time
import uuid

from . import fretformer as ff
from .model import Options


@dataclass
class AutochartSongOptions(ff.FretformerOptions):
    instruments: tuple[str, ...] = ("guitar", "bass", "drums")
    quality: str = "precision"
    chart_profile: str = "auto"
    stems: Path | None = None
    bpm: float | None = None
    first_beat: float = 0.0
    album: str = ""
    year: str = ""
    sources: tuple[Path, ...] = ()


def _folder(output):
    folder = Path(output).resolve()/f"autochart-song-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:10]}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def _assemble(folder, guitar, backing, instruments, mode):
    """Compose reviews; never adapt Guitar or merge a partial MIDI into a package."""
    guitar_folder = Path(guitar["folder"])
    provenance = ff._json(guitar_folder/"provenance.json")
    parsed = ff._json(guitar_folder/"expert-events.json")
    digest = provenance["source"]["sha256"]
    # Generation and cached-review paths both copy exactly one source audio.
    audio_files = [p for p in guitar_folder.glob("source.*") if p.is_file()]
    if len(audio_files) != 1 or ff.sha256(audio_files[0]) != digest:
        raise ValueError("Original Guitar review audio is missing or changed")
    raw_chart = Path(guitar["chart"])
    raw_report = guitar_folder/"engine-output/chart/full_song_report.json"
    if ff.sha256(raw_chart) != provenance["raw_chart_sha256"] or ff.sha256(raw_report) != provenance["raw_report_sha256"]:
        raise ValueError("Original Guitar chart/report changed")
    # Reconstruct from the pinned raw chart instead of trusting an edited event file.
    canonical = ff.parse_expert_chart(raw_chart.read_text(encoding="utf-8-sig"), "verify", provenance["source_duration"], allow_audio_overrun=True)
    if [{k:v for k,v in e.items() if k!="source_id"} for e in canonical["events"]] != [
        {k:v for k,v in e.items() if k!="source_id"} for e in parsed["events"]
    ]:
        raise ValueError("Guitar events disagree with original Autochart chart")
    parts, backing_evidence = {}, None
    warnings = list(guitar["warnings"])
    requested = tuple(i for i in instruments if i != "guitar")
    if backing is not None:
        backing_folder = Path(backing["folder"])
        if backing["status"] != "draft_ready":
            raise ValueError("Other instruments did not produce a review draft")
        if ff._json(backing_folder/"source/source.json")["sha256"] != digest:
            raise ValueError("Other instruments use different source audio")
        charts_path = backing_folder/"analysis/charts.json"
        charts = ff._json(charts_path)
        for instrument in requested:
            if instrument not in charts:
                continue
            parts[instrument] = charts[instrument]
            for difficulty, notes in parts[instrument].items():
                if difficulty not in ("expert", "hard", "medium", "easy"):
                    raise ValueError("Unexpected difficulty in other instruments")
                for note in notes:
                    a, b = note["start"], note["end"]
                    if (not math.isfinite(a) or not math.isfinite(b) or a < 0 or b < a
                        or b > provenance["source_duration"]+.1 or not note["lanes"]
                        or any(type(l) is not int or l not in range(5) for l in note["lanes"])):
                        raise ValueError("Invalid source-timed band note")
        backing_evidence = {"folder": str(backing_folder), "charts_sha256": ff.sha256(charts_path),
                            "result_sha256": ff.sha256(backing_folder/"result.json"),
                            "source_draft_warnings": backing.get("warnings", [])}
        if mode=="cached_reviews_no_inference" and "guitar" in charts:
            warnings.append("Only the selected non-guitar parts were reused from the saved project draft. Its old Guitar chart and Guitar rules are not part of this session.")
        else:
            warnings.extend(backing.get("warnings", []))
    missing = [i for i in requested if i not in parts]
    if missing:
        warnings.append("Missing selected instruments: " + ", ".join(missing))
    audio = folder/audio_files[0].name
    shutil.copyfile(audio_files[0], audio)
    if ff.sha256(audio) != digest:
        raise ValueError("Source audio changed while building combined review")
    raw = folder/"engine-output/chart"
    raw.mkdir(parents=True)
    shutil.copyfile(raw_chart, raw/"notes.chart")
    shutil.copyfile(raw_report, raw/"full_song_report.json")
    ff._save(folder/"expert-events.json", parsed)
    ff._save(folder/"band-charts.json", parts)
    ff._save(folder/"provenance.json", {
        "source_sha256": digest, "mode": mode, "instruments": list(instruments),
        "guitar": {"folder": str(guitar_folder), "raw_chart_sha256": provenance["raw_chart_sha256"],
                   "authoring_policy": "original_autochart_output", "rules_applied": False},
        "other_instruments": backing_evidence,
        "package": None, "production_admitted": False,
    })
    warnings.append("Combined listening session: Guitar is original Autochart; other instruments use RB3 Charts. Full-song RB3 export remains a separate reviewed compatibility step.")
    from .fretformer_preview import create_fretformer_preview
    title, artist = guitar.get("title", "Song"), guitar.get("artist", "")
    from urllib.parse import quote
    links = {"Original guitar / A/B": quote(Path(os.path.relpath(guitar["review"], folder)).as_posix())}
    if backing:
        links["Other instruments: detailed review"] = quote(Path(os.path.relpath(backing["review"], folder)).as_posix())
    checks_path = guitar_folder/"song-checks.json"
    checks = ff._json(checks_path) if checks_path.exists() else None
    if checks is not None:
        ff._save(folder/"song-checks.json",checks)
    review = create_fretformer_preview(folder, audio, parsed, provenance["source_duration"],
                                      title, artist, warnings, parts=parts, links=links, checks=checks)
    incomplete = bool(missing or guitar["status"] == "fretformer_incomplete_review")
    result = {"status": "autochart_song_incomplete" if incomplete else "autochart_song_review",
              "folder": str(folder), "review": str(review), "title": title, "artist": artist,
              "chart_profile": "Original Autochart Guitar + RB3 Charts band",
              "counts": {"guitar": {"expert": len(parsed["events"])},
                         **{i:{d:len(n) for d,n in charts.items()} for i,charts in parts.items()}},
              "guitar_review": guitar["review"], "backing_review": backing["review"] if backing else None,
              "warnings": warnings, "missing_instruments": missing,
              "package": None, "package_ready": False, "mode": mode,
              "song_checks": {"status":checks["status"],"flag_count":len(checks["findings"]),"report":str(folder/"song-checks.json")} if checks else None}
    ff._save(folder/"result.json", result)
    return result


def generate_autochart_song(options, progress=print, cancel=None):
    """One action, sequential model stages to avoid GPU contention; review first."""
    cancel = cancel or threading.Event()
    if ("guitar" not in options.instruments or len(set(options.instruments)) != len(options.instruments)
        or any(i not in ("guitar", "bass", "drums", "keys") for i in options.instruments)):
        raise ValueError("Select Guitar and any supported accompanying instruments")
    source = options.source.resolve()
    digest = ff.sha256(source)
    folder = _folder(options.output)
    guitar = None
    def log(message):
        if cancel.is_set():
            raise ff.FretformerCancelled("Song generation cancelled; completed parts were retained")
        progress(message)
    try:
        log("Step 1: original Autochart Expert guitar")
        guitar_options = ff.FretformerOptions(**{k:getattr(options,k) for k in ff.FretformerOptions.__dataclass_fields__})
        guitar = ff.generate_fretformer(replace(guitar_options, output=folder/"guitar"), log, cancel)
        others = tuple(i for i in options.instruments if i != "guitar")
        backing = None
        if others:
            log("Step 2: generating " + ", ".join(others) + " with the existing instrument engines")
            from .pipeline import generate
            backing = generate(Options(
                source=source, output=folder/"band", instruments=others, compile=False,
                title=options.title, artist=options.artist, album=options.album, year=options.year,
                quality=options.quality, chart_profile=options.chart_profile, device=options.device,
                stems=options.stems, bpm=options.bpm, first_beat=options.first_beat,
            ), log)
        log("Assembling the full-song listening review")
        if ff.sha256(source) != digest:
            raise ValueError("Source audio changed during song generation")
        return _assemble(folder, guitar, backing, options.instruments, "fresh_generation")
    except BaseException as exc:
        ff._save(folder/"failure.json", {"error": str(exc), "status": "cancelled" if isinstance(exc,ff.FretformerCancelled) else "failed",
                                        "guitar_review": guitar["review"] if guitar else None})
        progress(f"Song session retained for diagnosis: {folder}")
        raise


def review_autochart_song(guitar_run, backing_run, output=Path("output"), instruments=("guitar","bass","drums")):
    """Compose a new source-matched listening review without running models."""
    folder = _folder(output)
    try:
        guitar = ff.review_fretformer(guitar_run, folder/"guitar")
        backing = ff._json(Path(backing_run)/"result.json") if backing_run else None
        if backing is not None:
            backing = {**backing, "folder": str(Path(backing_run).resolve())}
        return _assemble(folder, guitar, backing, instruments, "cached_reviews_no_inference")
    except BaseException as exc:
        ff._save(folder/"failure.json", {"status":"failed", "error":str(exc)})
        raise


AUDIO_EXTENSIONS = frozenset({'.mp3','.wav','.flac','.ogg','.m4a','.aiff','.aif','.wma'})


def album_sources(options):
    """Snapshot a deterministic queue, excluding symlink files and duplicate paths."""
    import re
    source=Path(options.source).resolve()
    if options.sources:
        paths=[Path(p) for p in options.sources]
    elif source.is_dir():
        paths=[p for p in source.rglob('*') if p.is_file() and not p.is_symlink()
               and not p.resolve().is_relative_to(Path(options.output).resolve())]
    else:
        paths=[source]
    paths={p.resolve() for p in paths if p.is_file() and not p.is_symlink() and p.suffix.lower() in AUDIO_EXTENSIONS}
    if not paths: raise ValueError('No supported audio files found in the album selection')
    return sorted(paths,key=lambda p:[(0,int(x)) if x.isdigit() else (1,x.casefold()) for x in re.split(r'(\d+)',str(p))])


def generate_autochart_album(options, progress=print, cancel=None):
    """Sequential, review-only queue. Each song retains its independent result."""
    import html
    from urllib.parse import quote
    cancel=cancel or threading.Event()
    if options.baseline or options.stems or options.bpm is not None or options.first_beat:
        raise ValueError('Album processing needs automatic timing and separation; clear single-song baseline, stems and timing overrides')
    sources=album_sources(options)
    folder=Path(options.output).resolve()/f'autochart-album-{time.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:10]}'
    folder.mkdir(parents=True,exist_ok=False)
    rows=[{'source':str(p),'title':p.stem,'status':'pending'} for p in sources]
    result={'status':'autochart_album_running','folder':str(folder),'review':str(folder/'review.html'),
            'songs':rows,'seed':options.seed,'preset':options.preset,'instruments':list(options.instruments),
            'package':None,'package_ready':False,'warnings':[]}
    def save():
        ff._save(folder/'result.json',result)
        body=[]
        for row in rows:
            link=html.escape(row['title'])
            if row.get('review'):
                url=quote(Path(os.path.relpath(row['review'],folder)).as_posix())
                link=f'<a href="{url}">{link}</a>'
            check=row.get('song_checks') or {}
            detail=row.get('error') or (f"{check.get('flag_count',0)} review flags ({check.get('status','unavailable')})" if row.get('review') else '')
            body.append(f'<tr><td>{link}</td><td>{html.escape(row["status"])}</td><td>{html.escape(detail)}</td></tr>')
        page='<!doctype html><meta charset="utf-8"><title>Album review</title><style>body{background:#101722;color:#edf2ff;font:16px Segoe UI;margin:40px}a{color:#75e2c0}td,th{padding:12px;text-align:left}table{border-collapse:collapse}tr{border-bottom:1px solid #46566a}</style><h1>Album review</h1><p>Each song has its own original Autochart Guitar and selected band parts. Notes are not changed by whole-song checks. Nothing is packaged automatically.</p>'
        page+=f'<p>Seed {options.seed}; preset {html.escape(options.preset)}. Status: {result["status"]}. Refresh this page for progress.</p><table><tr><th>Song</th><th>Status</th><th>Checks / error</th></tr>'+''.join(body)+'</table>'
        (folder/'review.html').write_text(page,encoding='utf-8')
    save()
    for index,path in enumerate(sources):
        if cancel.is_set(): break
        rows[index]['status']='running';save()
        progress(f'Album {index+1}/{len(sources)}: {path.name}')
        try:
            song=generate_autochart_song(replace(options,source=path,output=folder,title=path.stem,sources=()),progress,cancel)
            rows[index].update(song)
        except ff.FretformerCancelled as exc:
            rows[index].update(status='cancelled',error=str(exc));cancel.set()
        except Exception as exc:
            rows[index].update(status='failed',error=str(exc))
            progress(f'Failed: {path.name}: {exc}. Continuing with the next song.')
        save()
    if cancel.is_set():
        for row in rows:
            if row['status']=='pending':row['status']='cancelled_pending'
        result['status']='autochart_album_cancelled'
    else:
        result['status']='autochart_album_complete'
    result['completed']=sum(r['status']=='autochart_song_review' for r in rows)
    result['failed']=sum(r['status']=='failed' for r in rows)
    result['incomplete']=sum(r['status']=='autochart_song_incomplete' for r in rows)
    save();progress(f'Album review: {result["review"]}')
    return result
