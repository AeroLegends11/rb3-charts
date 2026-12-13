"""Export completed song reviews in a folder, or watch a running album queue."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from export_song import export
from settings import game_root

ROOT=Path(__file__).resolve().parent
READY={"autochart_song_review","fretformer_review"}

def read_json(path):
    try:return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError,ValueError):return None

def discover(root,since=0):
    """Prune each song session so its internal guitar copy is never exported twice."""
    for directory,dirs,files in os.walk(root):
        path=Path(directory)
        dirs[:]=[d for d in dirs if not d.startswith('.') and d not in ("Songs","cache","band")]
        is_song=path.name.startswith("autochart-song-") or "expert-events.json" in files
        if not is_song:continue
        dirs[:]=[]
        result=path/"result.json"
        if not result.exists() or result.stat().st_mtime<since:continue
        metadata=read_json(result)
        if metadata is not None:yield path,metadata

def signature(path,policy):
    from online_metadata import revision
    files=[path/"result.json",path/"expert-events.json",*sorted(path.glob("source.*"))]
    return repr(("metadata-v2",revision(),policy,[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in files if p.is_file()]))

def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    os.replace(temp,path)

@contextmanager
def lock_file(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        if f.tell()==0:f.write(b"0");f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=="nt":msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def scan(root,destination,report,since=0,policy="reject",exporter=export):
    root=Path(root).resolve();destination=Path(destination);report=Path(report)
    previous=read_json(report) or {}
    records=previous.get("songs",{})
    for path,metadata in discover(root,since):
        key=str(path);stamp=signature(path,policy);prior=records.get(key,{})
        if prior.get("signature")==stamp:
            if prior.get("status")=="exported" and (destination/"Songs"/prior["id"]/"song.json").exists():continue
            if prior.get("status")!="exported" and time.time()-prior.get("last_attempt",0)<300:continue
        row={"title":metadata.get("title",path.name),"signature":stamp,"status":"pending","last_attempt":time.time()}
        if metadata.get("status") not in READY:
            row["reason"]="Song review is incomplete or unsuccessful: "+str(metadata.get("status"))
        elif not (path/"expert-events.json").is_file():
            row["reason"]="Completed review has no supported Original Autochart guitar data"
        else:
            try:
                payload=exporter(path,destination,open_notes=policy)
                row.update(status="exported",id=payload["id"],skipped_open_notes=len(payload.get("adaptation",{}).get("skipped_open_source_ids",[])))
            except Exception as exc:
                row.update(status="pending",reason=str(exc))
        records[key]=row
        # Persist each success so an interrupted scan resumes without redoing audio.
        atomic_json(report,{"root":str(root),"songs":records,"updated":time.time()})
    summary={"root":str(root),"songs":records,"updated":time.time(),
             "exported":sum(r["status"]=="exported" for r in records.values()),
             "pending":sum(r["status"]!="exported" for r in records.values()),
             "skipped_open_notes":sum(r.get("skipped_open_notes",0) for r in records.values())}
    album=read_json(root/"result.json") or {}
    summary["album_status"]=album.get("status","")
    summary["album_total"]=len(album.get("songs",[]))
    atomic_json(report,summary)
    return summary

def report_path(root):
    key=hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:16]
    return ROOT/"auto-export-state"/(key+".json")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--since",type=float,default=0)
    parser.add_argument("--open-notes",choices=("reject","skip"),default="reject")
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--gui",action="store_true")
    parser.add_argument("--stop-on-album-complete",action="store_true")
    args=parser.parse_args()
    report=report_path(args.root)
    app=None
    if args.gui:
        from PySide6.QtWidgets import QApplication,QMessageBox
        app=QApplication([])
    try:
        if not args.root.is_dir():raise ValueError("Choose an existing completed-review or album output folder")
        destination=game_root(choose=args.gui)/"BepInEx/plugins/RB3Bridge"
        if not (destination/"StageTourBridge.dll").is_file():raise ValueError("Install the Stage Tour mod first")
        # A held OS lock prevents duplicate watchers. The lock releases even on a crash.
        with lock_file(report.with_suffix(".lock")):
            while True:
                # Serialize album and app-wide watchers writing the same song library.
                try:
                    with lock_file(destination/"auto-export.lock"):
                        summary=scan(args.root,destination,report,args.since,args.open_notes)
                except (BlockingIOError,PermissionError,OSError) as exc:
                    if not args.watch:raise
                    time.sleep(15);continue
                message=f"Stage Tour: {summary['exported']} exported, {summary['pending']} pending; {summary['skipped_open_notes']} open notes skipped."
                if not args.watch or (args.stop_on_album_complete and summary['album_status'] in ("autochart_album_complete","autochart_album_cancelled")):
                    break
                time.sleep(15)
        print(message,flush=True)
        if args.gui:QMessageBox.information(None,"Stage Tour folder export",message+f"\n\nRestart Stage Tour to see added songs.\nDetails: {report}")
    except Exception as exc:
        if args.gui:QMessageBox.warning(None,"Stage Tour folder export",str(exc))
        else:print(str(exc),flush=True)
        return 1
    return 0

if __name__=="__main__":raise SystemExit(main())
