"""Export a completed RB3 Autochart guitar run for the local Stage Tour adapter."""
from pathlib import Path
import argparse
import bisect
import json
import math
import os
import shutil
import tempfile
from bridge import stage_chart, sha256

from settings import game_root
from song_metadata import read_metadata,FIELDS


def prepare(run, open_notes="reject"):
    run = Path(run).resolve()
    staged = stage_chart(run)
    if staged["source_format"] != "rb3charts-original-autochart":
        raise ValueError("This first adapter supports completed Original Autochart song runs only.")
    events, timing = staged["events"], staged["timing"]
    if open_notes not in ("reject", "skip"):
        raise ValueError("Unknown open-note policy")
    skipped = [e["source_id"] for e in events if e.get("open")]
    if skipped and open_notes == "reject":
        raise ValueError("This chart contains open notes. Choose another run: five-button open-note mapping is not implemented.")
    events = [e for e in events if not e.get("open")]
    if not events:
        raise ValueError("No playable colored notes remain")
    if timing.get("offset_seconds", 0) != 0:
        raise ValueError("Nonzero chart offsets need separate validation before export.")
    if timing.get("time_signatures", [{"tick": 0, "numerator": 4, "denominator": 4}]) != [{"tick": 0, "numerator": 4, "denominator": 4}]:
        raise ValueError("This first adapter supports a constant 4/4 time signature.")
    resolution = timing["resolution"]
    tempos = []
    for t in timing["tempos"]:
        tick = t["tick"] * 480 / resolution
        bpm = t["bpm1000"] / 1000
        if not math.isfinite(bpm) or bpm <= 0 or tick != int(tick):
            raise ValueError("Invalid tempo or nonrepresentable tempo tick.")
        if not tempos:
            if tick != 0:
                raise ValueError("Tempo map must start at zero.")
            seconds = 0.0
        else:
            prev = tempos[-1]
            if tick <= prev["tick"]:
                raise ValueError("Tempo ticks must strictly increase.")
            seconds = prev["seconds"] + (tick - prev["tick"]) / 480 * prev["quarter_seconds"]
        tempos.append(dict(tick=int(tick), seconds=seconds, quarter_seconds=60 / bpm))
    if not tempos:
        raise ValueError("Missing tempo map.")
    starts = [t["seconds"] for t in tempos]
    def ticks(seconds):
        t = tempos[max(0, bisect.bisect_right(starts, seconds) - 1)]
        return round(t["tick"] + (seconds - t["seconds"]) * 480 / t["quarter_seconds"])
    notes = []
    for event in events:
        start = event["start"]
        note_tick = round(event["tick"] * 480 / resolution)
        if abs(ticks(start) - note_tick) > 1:
            raise ValueError("Source event timing disagrees with its tempo map.")
        sustains = []
        for lane in event["lanes"]:
            end = event.get("ends_by_lane", {}).get(str(lane), event["end"])
            if end > start + 0.000001:
                sustains.append(dict(mask=1 << lane, seconds=end-start, ticks=ticks(end)-note_tick))
        notes.append(dict(source_id=event.get("source_id", ""), seconds=start, tick=note_tick,
                          mask=sum(1 << lane for lane in event["lanes"]), sustains=sustains))
    result = json.loads((run / "result.json").read_text(encoding="utf-8-sig"))
    sources = [p for p in run.glob("source.*") if p.suffix.lower() in (".flac", ".mp3", ".wav", ".ogg")]
    if len(sources) != 1:
        raise ValueError("Expected exactly one source audio file (FLAC, MP3, WAV or OGG).")
    source = sources[0]
    saved_metadata=result.get("song_metadata")
    if saved_metadata:
        metadata={**saved_metadata,**{f:str(result.get(f,saved_metadata.get(f,""))) for f in FIELDS}}
    else:
        metadata=read_metadata(source,fallback_title=result.get("title",run.name))
        for field in ("artist","album","year"):
            if result.get(field):metadata[field]=str(result[field])
    from online_metadata import selection
    chosen=selection(source)
    if chosen:
        local=read_metadata(source,fallback_title=result.get("title",run.name),use_online=False)
        for field in FIELDS:
            origin=metadata.get("origins",{}).get(field)
            if origin=="manual":continue
            if chosen["mode"]!="keep":
                metadata[field]=chosen["values"].get(field,metadata.get(field,""))
                metadata.setdefault("origins",{})[field]="online_choice" if chosen["mode"]=="chosen" else "online_confident"
            elif origin in ("online_choice","online_confident"):
                metadata[field]=local[field];metadata.setdefault("origins",{})[field]=local.get("origins",{}).get(field,"missing")
    chart_hash = sha256(run / "expert-events.json")
    audio_hash = sha256(source)
    return staged, source, dict(schema=1, id="rb3-local-"+chart_hash[:16]+audio_hash[:8]+("-skip-open" if skipped else ""),
        title=metadata["title"] or result.get("title",run.name), artist=metadata["artist"] or "RB3 Charts local export",
        album=metadata["album"],year=metadata["year"],song_metadata=metadata,
        source_run=str(run), source_chart_sha256=chart_hash, source_audio_sha256=audio_hash,
        difficulty="expert", tempos=tempos, notes=notes,
        adaptation={"mode":"Arcade 5-Lane guitar only", "open_note_policy":open_notes, "skipped_open_source_ids":skipped, "force_markers":sum(bool(e.get("force")) for e in events),
                    "tap_markers":sum(bool(e.get("tap")) for e in events),
                    "technique_policy":"All notes are button hits in Arcade mode; source technique flags remain in source.json.",
                    "power_phrases":"Runtime: four measures every sixteen, starting at measure five; at least two attacks.", "difficulty_policy":"Expert only; other menu difficulties repeat Expert"})


def export(run, destination=None, open_notes="reject"):
    staged, source, payload = prepare(run, open_notes)
    return write_packet(staged, source, payload, destination)


def write_packet(staged, source, payload, destination=None):
    """Publish a validated packet atomically; shared by generated and authored charts."""
    import soundfile as sf
    destination = Path(destination) if destination is not None else game_root() / "BepInEx/plugins/RB3Bridge"
    songs = destination / "Songs"
    songs.mkdir(parents=True, exist_ok=True)
    packet = songs / payload["id"]
    if not packet.exists():
        temp = Path(tempfile.mkdtemp(prefix=".export-", dir=songs))
        try:
            with sf.SoundFile(source) as reader:
                payload["duration"] = reader.frames / reader.samplerate
                if not 1 <= payload["duration"] <= 7200:
                    raise ValueError("Audio must have a measured duration of at least one second and at most two hours.")
                if max(e["end"] for e in staged["events"]) > payload["duration"] + .1:
                    raise ValueError("Chart extends beyond its source audio.")
                with sf.SoundFile(temp / "audio.wav", "w", samplerate=reader.samplerate,
                                  channels=reader.channels, subtype="PCM_16") as writer:
                    while len(block := reader.read(65536, dtype="float32")):
                        writer.write(block)
            payload["audio_path"] = str(packet / "audio.wav")
            payload["audio_sha256"] = sha256(temp / "audio.wav")
            from difficulty_ratings import calculate
            payload['difficulty_rating']=calculate(payload)
            (temp / "source.json").write_text(json.dumps(staged, indent=2), encoding="utf-8")
            (temp / "song.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
            temp.rename(packet)
        except BaseException:
            if temp.resolve().parent != songs.resolve():
                raise RuntimeError("Temporary export escaped its intended directory")
            shutil.rmtree(temp)
            raise
    else:
        updated_metadata={k:payload[k] for k in ("title","artist","album","year","song_metadata")}
        payload = json.loads((packet / "song.json").read_text(encoding="utf-8"))
        if sha256(packet / "audio.wav") != payload["audio_sha256"]:
            raise ValueError("Existing exported audio failed its hash check.")
        if any(payload.get(k)!=v for k,v in updated_metadata.items()):
            payload.update(updated_metadata)
            fd,temp_name=tempfile.mkstemp(prefix="metadata-",suffix=".tmp",dir=packet)
            with os.fdopen(fd,"w",encoding="utf-8") as f:json.dump(payload,f,indent=2,allow_nan=False)
            os.replace(temp_name,packet/"song.json")
    # Retain a last-export manifest for older single-song plugin versions.
    # Library versions discover every complete Songs/<id>/song.json packet.
    fd, name = tempfile.mkstemp(prefix="active-", suffix=".tmp", dir=destination)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    os.replace(name, destination / "active-song.json")
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--open-notes", choices=("reject", "skip"), default="reject")
    args = p.parse_args()
    if args.gui:
        from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
        app = QApplication([])
        run = args.run or QFileDialog.getExistingDirectory(None, "Choose a completed Autochart song folder")
        if not run:
            return
        try:
            destination = game_root(choose=True) / "BepInEx/plugins/RB3Bridge"
            if not (destination / "StageTourBridge.dll").is_file():
                raise ValueError("Install the Stage Tour mod first using the supplied installer.")
            policy=args.open_notes
            open_count=sum(bool(e.get("open")) for e in stage_chart(run)["events"])
            if open_count and policy=="reject":
                choice=QMessageBox.question(None,"Open notes need adaptation",f"This chart has {open_count} open note(s), which the five-button adapter cannot play. Skip those notes in the Stage Tour export? The source chart stays unchanged.",QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
                if choice!=QMessageBox.StandardButton.Yes:
                    return
                policy="skip"
            result = export(run, destination, policy)
            skipped=len(result.get("adaptation",{}).get("skipped_open_source_ids",[]))
            QMessageBox.information(None, "Added to Stage Tour library", f"Exported {result['title']}\n{len(result['notes'])} guitar events; {skipped} open notes skipped.\n\nRestart Stage Tour, then choose [RB3] in Quickplay and Arcade 5-Lane / Expert. Your earlier custom songs stay in the menu with library mod 0.2.0 or newer.\n\nHit complete Star Power phrases to charge power, then click the touchpad (with the supplied controller mapping). Arcade notes use button hits; HOPO/tap distinctions are not implemented.")
        except Exception as exc:
            QMessageBox.warning(None, "Could not export song", str(exc))
    else:
        if args.run is None:
            p.error("--run is required")
        result = export(args.run, open_notes=args.open_notes)
        print(json.dumps({"title":result["title"],"id":result["id"],"notes":len(result["notes"]),"duration":result["duration"]}))


if __name__ == "__main__":
    main()
