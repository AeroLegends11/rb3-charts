"""Import supplied authored guitar charts; never invokes a chart generator."""
from pathlib import Path
import argparse
import bisect
import configparser
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import time
import uuid
import zipfile

from bridge import sha256, validate_events
from settings import rb3_root, game_root

MAX_BYTES = 2 * 1024**3
AUDIO_NAMES = ("song", "guitar", "bass", "rhythm", "keys", "vocals", "drums",
               "drums_1", "drums_2", "drums_3", "drums_4", "vocals_1", "vocals_2")
AUDIO_EXTS = {".ogg", ".wav", ".flac", ".mp3", ".opus"}
VERSION = "authored-guitar-v1"


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def onyx_path():
    found = next((rb3_root() / "tools/onyx").rglob("onyx.exe"), None)
    if not found:
        raise ValueError("Onyx is needed to unpack this package. Run the existing RB3 setup first.")
    return found


def run_tool(args, log):
    log("Running " + Path(str(args[0])).name + " " + str(args[1]))
    result = subprocess.run([str(a) for a in args], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", timeout=600,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log(result.stdout[-12000:])
    if result.returncode:
        raise ValueError("Conversion tool failed: " + result.stdout[-2000:])


def safe_unzip(source, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) > 2000 or sum(x.file_size for x in entries) > MAX_BYTES:
            raise ValueError("Archive exceeds the single-song import limits.")
        seen = set()
        for entry in entries:
            name = entry.filename.replace("\\", "/")
            parts = Path(name).parts
            target = (destination / name).resolve()
            if (not target.is_relative_to(destination) or target == destination
                or ":" in name or any(p in ("..", ".") for p in parts)
                or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("Unsafe archive path: " + entry.filename)
            key = str(target).casefold()
            if key in seen:
                raise ValueError("Duplicate archive path")
            seen.add(key)
        destination.mkdir(exist_ok=False)
        for entry in entries:
            target = destination / entry.filename.replace("\\", "/")
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)


def read_ini(path):
    parser = configparser.ConfigParser(interpolation=None, strict=True)
    if path.exists():
        parser.read_string(path.read_text(encoding="utf-8-sig"))
    sections = [section for section in parser.sections() if section.casefold() == "song"]
    if len(sections) > 1:
        raise ValueError("Duplicate song metadata sections.")
    return dict(parser[sections[0]]) if sections else {}


def safe_unrar(source,destination):
    try:import rarfile
    except ImportError:raise ValueError('RAR support requires rarfile 4.2. Install companion requirements first.')
    tar=str(Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/tar.exe') if os.name=='nt' else shutil.which('bsdtar')
    if not tar or not Path(tar).is_file():raise ValueError('RAR decompression requires Windows tar.exe or bsdtar.')
    destination=Path(destination).resolve()
    with rarfile.RarFile(source,errors='strict') as archive:
        entries=archive.infolist()
        if archive.needs_password() or len(archive.volumelist())!=1:
            raise ValueError('Encrypted or multipart RAR files need manual preparation.')
        if len(entries)>2000 or sum(e.file_size for e in entries)>MAX_BYTES:
            raise ValueError('Archive exceeds the single-song import limits.')
        seen=set()
        for entry in entries:
            name=entry.filename.replace('\\','/');target=(destination/name).resolve()
            if not target.is_relative_to(destination) or target==destination or ':' in name or '..' in Path(name).parts or entry.is_symlink() or getattr(entry,'file_redir',None) or not (entry.is_file() or entry.is_dir()):
                raise ValueError('Unsafe archive path: '+entry.filename)
            if str(target).casefold() in seen:raise ValueError('Duplicate archive path')
            seen.add(str(target).casefold())
        destination.mkdir(exist_ok=False)
        for entry in entries:
            target=destination/entry.filename.replace('\\','/')
            if entry.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            # Stream one validated member to a file we opened ourselves. Do not
            # let an external extractor create paths or links from the archive.
            pattern=''.join('['+c+']' if c in '*?' else '[[]' if c=='[' else c for c in entry.filename)
            with target.open('xb') as dst:
                result=subprocess.run([tar,'-x','--to-stdout','-f',str(source),'--',pattern],stdout=dst,stderr=subprocess.PIPE,timeout=120,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode or target.stat().st_size!=entry.file_size:
                raise ValueError('RAR decompression failed for '+entry.filename+'. The archive may be damaged or use unsupported compression.')


def copy_song_folder(source, dest, selected=None):
    source = source.resolve()
    files = [p for p in source.iterdir() if p.is_file() and
             (p.suffix.lower() in AUDIO_EXTS | {".mid", ".chart", ".ini", ".png", ".jpg"})]
    if any(p.is_symlink() or not p.resolve().is_relative_to(source) for p in files):
        raise ValueError("Song folders containing linked input files are unsupported.")
    if sum(p.stat().st_size for p in files) > MAX_BYTES:
        raise ValueError("Song folder exceeds the import size limit.")
    dest.mkdir()
    for p in files:
        shutil.copy2(p, dest / p.name)
    chart = dest / selected if selected else None
    if chart is None:
        candidates = [dest / n for n in ("notes.mid", "notes.chart") if (dest / n).is_file()]
        if len(candidates) != 1:
            raise ValueError("Select notes.mid or notes.chart directly when both exist; otherwise supply one chart.")
        chart = candidates[0]
    if not chart.exists():
        raise ValueError("Selected chart is missing.")
    return chart


def safe_un7z(source,destination):
    try:import py7zr
    except ImportError:raise ValueError('7z support requires companion requirements to be installed.')
    destination=Path(destination).resolve()
    with py7zr.SevenZipFile(source,'r') as archive:
        entries=archive.list()
        if archive.needs_password():raise ValueError('Encrypted archives need manual preparation.')
        if len(entries)>2000 or sum(e.uncompressed for e in entries)>MAX_BYTES:
            raise ValueError('Archive exceeds the single-song import limits.')
        if any(e.is_symlink or e.is_junction or e.is_socket for e in archive.files):raise ValueError('Unsafe archive links or special files.')
        seen=set()
        for entry in entries:
            name=entry.filename.replace('\\','/');target=(destination/name).resolve()
            if not target.is_relative_to(destination) or target==destination or ':' in name or '..' in Path(name).parts or not (entry.is_file or entry.is_directory):raise ValueError('Unsafe archive path: '+name)
            if str(target).casefold() in seen:raise ValueError('Duplicate archive path')
            seen.add(str(target).casefold())
        destination.mkdir(exist_ok=False)
        archive.extractall(path=destination)
        for entry in entries:
            if entry.is_file and (destination/entry.filename).stat().st_size!=entry.uncompressed:raise ValueError('Truncated archive member.')


def input_files(source, work, log):
    source = Path(source).resolve()
    if not source.exists():
        raise ValueError("Input file or folder does not exist.")
    if source.is_symlink():
        raise ValueError("Select the actual file or folder, not a symbolic link.")
    if source.is_file() and source.stat().st_size > MAX_BYTES:
        raise ValueError("Package exceeds the import size limit.")
    magic = b""
    if source.is_file():
        with source.open("rb") as stream:
            magic = stream.read(4)
    if magic in (b"CON ", b"LIVE", b"PIRS"):
        tool = onyx_path()
        original = work / "original-package.con"
        shutil.copy2(source, original)
        run_tool([tool, "extract", original, "--to", work / "extracted"], log)
        mids = list((work / "extracted").rglob("*.mid"))
        if len(mids) != 1:
            raise ValueError("This importer requires a single-song Rock Band package with one MIDI.")
        run_tool([tool, "import", original, "--to", work / "onyx-project"], log)
        import yaml
        project = yaml.safe_load((work / "onyx-project/song.yml").read_text(encoding="utf-8"))
        plans = project.get("plans", {})
        if len(plans) != 1 or "file-mogg" not in next(iter(plans.values()), {}):
            raise ValueError("Unsupported Rock Band audio plan; expected one MOGG.")
        plan = next(iter(plans.values()))
        mogg = (work / "onyx-project" / plan["file-mogg"]).resolve()
        if not mogg.is_relative_to((work / "onyx-project").resolve()):
            raise ValueError("Audio plan escapes its project.")
        run_tool([tool, "unwrap", mogg, "--to", work / "multichannel.ogg"], log)
        metadata = project.get("metadata", {})
        return mids[0], metadata, {"kind":"mogg", "files":[work / "multichannel.ogg"],
                                  "pans":plan.get("pans"), "vols":plan.get("vols"),
                                  "crowd":plan.get("crowd", [])}, {
            "format":"rock-band-stfs", "original":str(source), "original_sha256":sha256(original),
            "onyx_sha256":sha256(tool), "all_original_parts_preserved":True}

    folder, selected = source, None
    if source.is_file() and (zipfile.is_zipfile(source) or magic in (b'Rar!',b'7z\xbc\xaf')):
        extension,unpack=('rar',safe_unrar) if magic==b'Rar!' else ('7z',safe_un7z) if magic==b'7z\xbc\xaf' else ('zip',safe_unzip)
        shutil.copy2(source, work / ('original-package.'+extension))
        unpack(source, work / "archive")
        choices = list((work / "archive").rglob("song.ini"))
        if not choices:
            choices = list((work / "archive").rglob("notes.chart")) + list((work / "archive").rglob("notes.mid"))
        if len(choices) != 1:
            raise ValueError("Archive must contain one song. Extract it and select a specific chart.")
        folder = choices[0].parent
    elif source.is_file():
        if source.suffix.lower() not in (".mid", ".chart", ".ini"):
            raise ValueError("Choose a Rock Band CON/LIVE package, a Clone Hero ZIP, song.ini, notes.mid, notes.chart, or a song folder.")
        folder = source.parent
        selected = source.name if source.suffix.lower() in (".mid", ".chart") else None
    chart = copy_song_folder(folder, work / "original-song", selected)
    ini = read_ini(chart.parent / "song.ini")
    delay = float(ini.get("delay", "0"))
    if not math.isfinite(delay) or delay != 0:
        raise ValueError("Nonzero song.ini delay needs timing support before this song can be imported.")
    audio = []
    for stem in AUDIO_NAMES:
        matches = [p for p in chart.parent.iterdir() if p.stem.lower() == stem and p.suffix.lower() in AUDIO_EXTS]
        if len(matches) > 1:
            raise ValueError("Ambiguous audio versions for " + stem)
        audio.extend(matches)
    if not audio:
        raise ValueError("Matching audio is required beside the chart (song.ogg, song.wav, guitar.ogg, etc.). MIDI alone contains no music.")
    if any(p.stem == "drums" for p in audio) and any(p.stem.startswith("drums_") for p in audio):
        raise ValueError("Choose either combined or split drum audio, not both.")
    metadata = {"title":ini.get("name", folder.name), "artist":ini.get("artist", ""),
                "album":ini.get("album", ""), "year":ini.get("year", ""),
                "author":ini.get("charter", ini.get("frets", "")),
                "sustain_cutoff_threshold":ini.get("sustain_cutoff_threshold")}
    if chart.suffix.lower() == ".chart" and not ini:
        import re
        text = chart.read_text(encoding="utf-8-sig")
        for key, field in (("Name","title"),("Artist","artist"),("Album","album"),("Year","year"),("Charter","author")):
            match = re.search(r'^\s*' + key + r'\s*=\s*"([^"]*)"\s*$', text, re.M)
            if match:
                metadata[field] = match[1]
    return chart, metadata, {"kind":"stems", "files":audio}, {
        "format":"clone-hero-folder", "original":str(source), "all_original_parts_preserved":True}


def mix_audio(plan, destination, work, log):
    """Sample-aligned sum with one global anti-clipping gain; never shifts audio."""
    import numpy as np
    import soundfile as sf
    import imageio_ffmpeg
    paths = []
    for index, source in enumerate(plan["files"]):
        target = work / f"decoded-{index}.wav"
        if plan["kind"] == "mogg":
            paths.append(source)
        else:
            run_tool([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n", "-i", source,
                      "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le", target], log)
            paths.append(target)
    readers = [sf.SoundFile(p) for p in paths]
    try:
        rate = readers[0].samplerate
        if any(r.samplerate != rate for r in readers):
            raise ValueError("Decoded audio sample rates disagree.")
        frames = max(r.frames for r in readers)
        if not 0 < frames / rate <= 7200:
            raise ValueError("Audio duration must be between zero and two hours.")
        matrix = None
        if plan["kind"] == "mogg":
            channels = readers[0].channels
            pans, vols = plan["pans"], plan["vols"]
            crowd = plan["crowd"]
            if not isinstance(pans,list) or not isinstance(vols,list) or len(pans)!=channels or len(vols)!=channels:
                raise ValueError("MOGG channel layout is incomplete.")
            matrix = np.zeros((channels,2))
            for i,(pan,vol) in enumerate(zip(pans,vols)):
                if i in crowd:
                    continue
                if not math.isfinite(pan) or not -1 <= pan <= 1 or not math.isfinite(vol) or not -120 <= vol <= 24:
                    raise ValueError("Invalid MOGG pan/volume.")
                angle = (pan + 1) * math.pi / 4
                matrix[i] = [math.cos(angle)*10**(vol/20), math.sin(angle)*10**(vol/20)]
        raw = work / "mix-float.wav"
        peak = 0.0
        with sf.SoundFile(raw, "w", samplerate=rate, channels=2, subtype="FLOAT") as writer:
            for offset in range(0, frames, 65536):
                count = min(65536, frames-offset)
                block = np.zeros((count,2))
                for reader in readers:
                    data = reader.read(count, dtype="float64", always_2d=True)
                    if matrix is not None:
                        data = data @ matrix
                    if data.shape[1] != 2 or not np.isfinite(data).all():
                        raise ValueError("Invalid decoded audio.")
                    block[:len(data)] += data
                peak = max(peak, float(np.max(np.abs(block))))
                writer.write(block)
        if peak < 1e-9:
            raise ValueError("The audio mix is silent.")
        gain = min(1.0, .98 / peak)
        with sf.SoundFile(raw) as reader, sf.SoundFile(destination, "w", samplerate=rate, channels=2, subtype="PCM_16") as writer:
            for block in reader.blocks(blocksize=65536, dtype="float64", always_2d=True):
                writer.write(block * gain)
        return {"frames":frames,"sample_rate":rate,"duration":frames/rate,"peak_before_gain":peak,
                "global_gain":gain,"offset_seconds":0,"crowd_channels_omitted":plan.get("crowd",[]),
                "input_audio":[{"path":str(p),"sha256":sha256(p)} for p in plan["files"]]}
    finally:
        for reader in readers:
            reader.close()


def parse_midi(path, duration, sustain_cutoff=None):
    import mido
    sys.path.insert(0, str(rb3_root()))
    from rb3charts.model import TempoMap
    try:midi = mido.MidiFile(path)
    except OSError as exc:
        if 'data byte must be in range' in str(exc):
            raise ValueError('This MIDI uses byte values the standard MIDI reader cannot accept (some Phase Shift phrase markers use these). Choose a .chart version; the importer will not clip or discard unknown chart data.') from exc
        raise
    if midi.type not in (0,1) or midi.ticks_per_beat <= 0:
        raise ValueError("Only standard PPQ MIDI timing is supported.")
    tracks = [t for t in midi.tracks if t.name.upper() == "PART GUITAR"]
    if len(tracks) != 1:
        raise ValueError("Expected exactly one PART GUITAR track with authored five-fret notes.")
    resolution = midi.ticks_per_beat
    cutoff = resolution // 3 + 1 if sustain_cutoff is None else int(sustain_cutoff)
    if cutoff < 0:
        raise ValueError("Sustain cutoff must be nonnegative.")
    tempos, signatures = {}, {}
    for track in midi.tracks:
        tick = 0
        for message in track:
            tick += message.time
            if message.type == "set_tempo":
                if message.tempo <= 0 or (tick in tempos and tempos[tick] != message.tempo):
                    raise ValueError("Invalid or conflicting MIDI tempos.")
                tempos[tick] = message.tempo
            elif message.type == "time_signature":
                sig = (message.numerator,message.denominator)
                if tick in signatures and signatures[tick] != sig:
                    raise ValueError("Conflicting MIDI meters.")
                signatures[tick] = sig
    tempos.setdefault(0,500000)
    signatures.setdefault(0,(4,4))
    ticks = sorted(tempos)
    maps = [TempoMap([0,tempos[0]/1e6])]
    for i in range(1,len(ticks)):
        start = maps[-1].seconds_at((ticks[i]-ticks[i-1])/resolution)
        maps.append(TempoMap([start,start+tempos[ticks[i]]/1e6]))
    def at(tick):
        i=bisect.bisect_right(ticks,tick)-1
        return maps[i].seconds_at((tick-ticks[i])/resolution)
    active, groups, markers = {}, {}, []
    tick = 0
    for index,message in enumerate(tracks[0]):
        tick += message.time
        if message.type == "sysex":
            raise ValueError("Guitar MIDI SysEx requires explicit open/tap phrase support; export a .chart version first.")
        if message.type not in ("note_on","note_off"):
            if message.type in ("text","marker"):
                markers.append({"tick":tick,"message":message.dict()})
            continue
        key=(message.channel,message.note)
        on=message.type=="note_on" and message.velocity>0
        if not 95 <= message.note <= 100:
            markers.append({"tick":tick,"message":message.dict()})
            continue
        if on:
            if key in active:
                raise ValueError("Overlapping MIDI notes on the same lane/channel.")
            active[key]=(tick,index)
        else:
            if key not in active:
                raise ValueError("Unpaired MIDI note-off.")
            start,source_index=active.pop(key)
            if tick < start:
                raise ValueError("Invalid MIDI sustain.")
            lane=message.note-96 if message.note!=95 else 7
            group=groups.setdefault(start,{})
            if lane in group:
                raise ValueError("Duplicate MIDI lane at the same tick.")
            group[lane]={"end_tick":tick,"index":source_index}
    if active:
        raise ValueError("Unterminated MIDI notes.")
    digest=sha256(path)
    events=[]
    for tick,group in sorted(groups.items()):
        lanes=sorted(l for l in group if l<5)
        raw_ends={str(l):at(v["end_tick"]) for l,v in group.items()}
        blips=[l for l,v in group.items() if v["end_tick"]-tick <= cutoff]
        ends={str(l):(at(tick) if l in blips else raw_ends[str(l)]) for l in group}
        events.append({"source_id":f"authored:{digest[:24]}:guitar:expert:{tick}",
                       "tick":tick,"start":at(tick),"end":max(ends.values()),
                       "lanes":lanes,"open":7 in group,"ends_by_lane":ends,
                       "source_ends_by_lane":{str(l):v["end_tick"] for l,v in group.items()},
                       "source_end_seconds_by_lane":raw_ends,"midi_blip_lanes":blips,
                       "force":False,"tap":False,"evidence_kind":"authored_chart_event"})
    if not events or max(max(e["source_end_seconds_by_lane"].values()) for e in events)>duration+1e-6:
        raise ValueError("Expert guitar is empty or extends beyond the matching audio.")
    validate_events(events)
    return {"events":events,"timing":{"resolution":resolution,"offset_seconds":0,
            "tempos":[{"tick":t,"microseconds_per_quarter":tempos[t]} for t in ticks],
            "time_signatures":[{"tick":t,"numerator":n,"denominator":d} for t,(n,d) in sorted(signatures.items())]},
            "raw_markers":markers,"available_tracks":[t.name for t in midi.tracks],
            "source_format":"authored-midi", "midi_sustain_cutoff_ticks":cutoff}


def parse_chart(path, duration):
    sys.path.insert(0,str(rb3_root()))
    from rb3charts.fretformer import parse_expert_chart
    import re
    text=path.read_text(encoding='utf-8-sig');lines=[];signatures=[];section=None
    # The generation parser caps meters at 32. Native authored imports support
    # MIDI's full byte numerator; parse those independently, without changing
    # the source file or any tempo/note entry passed to the shared parser.
    for line in text.splitlines():
        header=re.fullmatch(r'\s*\[([^\]]+)\]\s*',line)
        if header:section=header[1]
        match=re.fullmatch(r'\s*(\d+)\s*=\s*TS\s+(\d+)(?:\s+(\d+))?\s*',line) if section=='SyncTrack' else None
        if match:
            tick,n,exponent=match.groups();tick=int(tick);n=int(n);exponent=int(exponent or 2)
            if not 1<=n<=255 or not 0<=exponent<=7:raise ValueError('Invalid meter')
            signatures.append(dict(tick=tick,numerator=n,denominator=2**exponent))
            line=f'{tick} = TS 4'
        lines.append(line)
    parsed=parse_expert_chart('\n'.join(lines),sha256(path)[:24],duration)
    if not any(s['tick']==0 for s in signatures):signatures.append(dict(tick=0,numerator=4,denominator=4))
    parsed['timing']['time_signatures']=sorted(signatures,key=lambda s:s['tick'])
    if parsed["timing"]["offset_seconds"] != 0:
        raise ValueError("Nonzero .chart offsets need validated support before import.")
    if parsed.get("source_bounds_issues"):
        raise ValueError("Chart extends beyond matching audio.")
    for event in parsed["events"]:
        event["evidence_kind"]="authored_chart_event"
        event["source_id"]="authored:"+event["source_id"]
    parsed["source_format"]="authored-chart"
    return parsed


def make_payload(parsed, audio, metadata, provenance, run, policy="reject"):
    if policy not in ("reject","skip"):
        raise ValueError("Unknown open-note policy.")
    validate_events(parsed["events"])
    if any(e.get("open") and e["lanes"] for e in parsed["events"]):
        raise ValueError("Mixed open and colored notes at one tick require separate support.")
    skipped=[e["source_id"] for e in parsed["events"] if e.get("open")]
    if skipped and policy=="reject":
        raise ValueError(f"{len(skipped)} open notes cannot be played in Arcade 5-Lane. Enable 'Skip open notes' to omit them explicitly.")
    events=[e for e in parsed["events"] if not e.get("open")]
    if not events:
        raise ValueError("No colored Expert guitar notes remain.")
    resolution=parsed["timing"]["resolution"]
    if type(resolution) is not int or resolution<=0:raise ValueError('Invalid source resolution.')
    native_resolution=math.lcm(480,resolution)
    if native_resolution>1000000:raise ValueError('Source resolution exceeds the validated runtime range.')
    def native_tick(tick):
        scaled=tick*native_resolution/resolution
        if abs(scaled-round(scaled))>1e-7:
            raise ValueError("A source tick cannot be represented exactly at the selected resolution.")
        return round(scaled)
    signatures=[]
    for sig in parsed['timing']['time_signatures']:
        n,d=sig['numerator'],sig['denominator'];tick=native_tick(sig['tick'])
        if type(n) is not int or type(d) is not int or not 1<=n<=255 or d not in (1,2,4,8,16,32,64,128):
            raise ValueError('Invalid or unsupported time signature.')
        if tick<0 or (not signatures and tick!=0) or (signatures and tick<=signatures[-1]['tick']):
            raise ValueError('Invalid time-signature positions.')
        signatures.append(dict(tick=tick,numerator=n,denominator=d))
    if not signatures:raise ValueError('Missing time-signature map.')
    tempos=[]
    for t in parsed["timing"]["tempos"]:
        quarter=t["microseconds_per_quarter"]/1e6 if "microseconds_per_quarter" in t else 60000/t["bpm1000"]
        tick=native_tick(t["tick"])
        seconds=0.0 if not tempos else tempos[-1]["seconds"]+(tick-tempos[-1]["tick"])/native_resolution*tempos[-1]["quarter_seconds"]
        tempos.append({"tick":tick,"seconds":seconds,"quarter_seconds":quarter})
    starts=[t["seconds"] for t in tempos]
    def tick_at(seconds):
        t=tempos[max(0,bisect.bisect_right(starts,seconds)-1)]
        return t["tick"]+(seconds-t["seconds"])*native_resolution/t["quarter_seconds"]
    notes=[]
    for event in events:
        tick=native_tick(event["tick"])
        expected=tick_at(event["start"])
        if abs(expected-tick)>1e-6:
            raise ValueError("Source attack and tempo map disagree.")
        holds=[]
        for lane in event["lanes"]:
            end=event["ends_by_lane"].get(str(lane),event["end"])
            if end>event["start"]+1e-9:
                release=tick_at(end)
                if abs(release-round(release))>1e-6:
                    raise ValueError("A sustain release is not exactly representable at the selected resolution.")
                holds.append({"mask":1<<lane,"seconds":end-event["start"],"ticks":round(release)-tick})
        notes.append({"source_id":event["source_id"],"seconds":event["start"],"tick":tick,
                      "mask":sum(1<<lane for lane in event["lanes"]),"sustains":holds})
    chart_hash=sha256(run/"authored-events.json")
    audio_hash=sha256(audio)
    metadata={k:str(metadata.get(k,"")) for k in ("title","artist","album","year","author")}
    metadata["title"]=metadata["title"] or "Untitled custom"
    identity=hashlib.sha256((VERSION+chart_hash+audio_hash+policy).encode()).hexdigest()[:24]
    return {"schema":1,"id":"rb3-local-authored-"+identity,"title":metadata["title"],"artist":metadata["artist"],
            "album":metadata["album"],"year":metadata["year"],"song_metadata":metadata,"charter":metadata["author"],
            "source_run":str(run),"source_chart_sha256":chart_hash,"source_audio_sha256":audio_hash,
            "source_format":parsed["source_format"],"difficulty":"expert","resolution":native_resolution,"tempos":tempos,"notes":notes,"time_signatures":signatures,
            "adaptation":{"mode":"Arcade 5-Lane guitar only","open_note_policy":policy,
                          "skipped_open_source_ids":skipped,"technique_policy":"Arcade button hits; original MIDI/chart technique markers are preserved in the import.",
                          "difficulty_policy":"Expert only; other menu difficulties repeat Expert",
                          "power_phrases":"Runtime generates power windows; original authored phrases remain in the source.",
                          "notes_regenerated":False,
                          "midi_sustain_cutoff_ticks":parsed.get("midi_sustain_cutoff_ticks"),
                          "midi_blip_lanes_as_taps":sum(len(e.get("midi_blip_lanes",[])) for e in events)},
            "import_provenance":provenance}


def validate_catalog_identity(metadata,expected):
    if not expected:return
    def normalized(value):return ''.join(c for c in str(value).casefold() if c.isalnum())
    conflicts=[]
    for field in ('title','artist'):
        if metadata.get(field) and expected.get(field) and normalized(metadata[field])!=normalized(expected[field]):conflicts.append(field)
    if len(conflicts)==2:
        raise ValueError('Downloaded chart identifies a different song: '+str(metadata['artist'])+' — '+str(metadata['title'])+'. Choose another catalog version or manually review the source file.')


def prepare_custom(source, output=None, log=print, expected=None):
    output=Path(output) if output else rb3_root()/"output"
    work=output.resolve()/("custom-import-"+time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8])
    work.mkdir(parents=True,exist_ok=False)
    try:
        chart,metadata,plan,provenance=input_files(Path(source),work,log)
        validate_catalog_identity(metadata,expected)
        log("Preparing source-aligned audio")
        mix=mix_audio(plan,work/"source.wav",work,log)
        log("Reading authored Expert guitar notes")
        parsed=parse_midi(chart,mix["duration"],metadata.get("sustain_cutoff_threshold")) if chart.suffix.lower()==".mid" else parse_chart(chart,mix["duration"])
        provenance.update(importer=VERSION,source_chart=str(chart),source_chart_sha256=sha256(chart),
                          audio=mix,notes_regenerated=False)
        save(work/"authored-events.json",parsed)
        save(work/"provenance.json",provenance)
        save(work/"metadata.json",metadata)
        # Check the installed runtime's exact timing constraints during preparation.
        payload=make_payload(parsed,work/"source.wav",metadata,provenance,work,"skip")
        manifest={str(p.relative_to(work)):sha256(p) for p in work.rglob("*") if p.is_file()}
        save(work/"manifest.json",manifest)
        result={"status":"authored_chart_ready","folder":str(work),"title":payload["title"],
                "artist":payload["artist"],"charter":metadata.get("author",""),
                "format":provenance["format"],"events":len(parsed["events"]),
                "colored_events":len(payload["notes"]),"open_events":len(payload["adaptation"]["skipped_open_source_ids"]),
                "duration":mix["duration"],"audio_gain":mix["global_gain"],
                "warnings":["Expert Guitar only. Other menu difficulties repeat Expert.",
                            "Arcade uses button hits; original technique, solo and power markers are preserved but are not played verbatim.",
                            "Original package/files and other instruments are preserved. No in-game playtest performed."]}
        save(work/"result.json",result)
        return result
    except Exception as exc:
        save(work/"failure.json",{"error":str(exc),"source":str(source)})
        raise


def install_prepared(folder, policy="reject"):
    from export_song import write_packet
    from auto_export import lock_file
    work=Path(folder).resolve()
    result=read(work/"result.json")
    if result.get("status")!="authored_chart_ready":
        raise ValueError("Expected a prepared authored chart.")
    for name,digest in read(work/"manifest.json").items():
        path=(work/name).resolve()
        if not path.is_relative_to(work) or not path.is_file() or sha256(path)!=digest:
            raise ValueError("Prepared input changed: "+name)
    parsed=read(work/"authored-events.json")
    provenance=read(work/"provenance.json")
    payload=make_payload(parsed,work/"source.wav",read(work/"metadata.json"),provenance,work,policy)
    destination=game_root()/"BepInEx/plugins/RB3Bridge"
    if not (destination/"StageTourBridge.dll").exists():
        raise ValueError("Install the Stage Tour bridge first.")
    staged={"source_format":parsed["source_format"],"events":parsed["events"],"timing":parsed["timing"],
            "raw_markers":parsed.get("raw_markers"),"provenance":provenance}
    with lock_file(destination/"auto-export.lock"):
        packet=write_packet(staged,work/"source.wav",payload,destination)
    save(work/"installed.json",{"id":packet["id"],"path":str(destination/"Songs"/packet["id"]),
                              "notes":len(packet["notes"]),"skipped_open_notes":len(packet["adaptation"]["skipped_open_source_ids"])})
    return packet


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,nargs="?")
    p.add_argument("--output",type=Path)
    p.add_argument("--prepared",type=Path)
    p.add_argument("--install",action="store_true")
    p.add_argument("--open-notes",choices=("reject","skip"),default="reject")
    args=p.parse_args()
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    if not args.source and not args.prepared:
        p.error("Select a source chart/package or --prepared folder.")
    try:
        result=read(args.prepared/"result.json") if args.prepared else prepare_custom(args.source,args.output)
        if args.install:
            packet=install_prepared(result["folder"],args.open_notes)
            result={**result,"installed_id":packet["id"],"installed_notes":len(packet["notes"])}
        print("RESULT_JSON:"+json.dumps(result,ensure_ascii=False),flush=True)
        return 0
    except Exception as exc:
        print("IMPORT_ERROR:"+str(exc),flush=True)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
