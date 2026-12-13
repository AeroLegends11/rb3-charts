"""MusicBrainz lookup, conservative matching, and local content-keyed selections."""
from pathlib import Path
import hashlib
import json
import re
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
import urllib.error
from difflib import SequenceMatcher

STATE=Path(__file__).with_name("metadata-state")
FIELDS=("title","artist","album","year")
AUDIO={".mp3",".flac",".wav",".ogg",".opus",".m4a",".aiff",".aif",".wma"}
USER_AGENT="RB3StageTourBridge/0.5.0 (https://github.com/AeroLegends11/rb3-charts)"

def load(path,default=None):
    try:return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError,ValueError):return default

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f".{threading.get_ident()}.tmp")
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8");temp.replace(path)

def audio_key(source):
    digest=hashlib.sha256()
    with Path(source).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()

def selection(source):
    if not (STATE/"selections").exists():return None
    return load(STATE/"selections"/(audio_key(source)+".json"))

def accept(source,metadata,mode="chosen"):
    path=STATE/"selections"/(audio_key(source)+".json")
    prior=load(path)
    # A repeat automatic lookup must never replace a user's choice or keep decision.
    if mode=="automatic" and prior and prior.get("mode") in ("chosen","keep"):return prior
    item={"mode":mode,"values":{f:str(metadata.get(f,"")).strip() for f in FIELDS},
          "recording_id":metadata.get("recording_id",""),"release_id":metadata.get("release_id",""),
          "saved":time.time(),"provider":"MusicBrainz" if mode!="keep" else "local"}
    save(path,item);save(STATE/"revision.json",{"updated_ns":time.time_ns()});return item

def revision():
    return (load(STATE/"revision.json",{}) or {}).get("updated_ns",0)

def norm(value):
    return " ".join(re.sub(r"[^\w\s]"," ",unicodedata.normalize("NFKC",value).casefold()).split())

def candidates(response,local,duration):
    rows=[];seen=set()
    for recording in response.get("recordings",[]):
        artist="".join(c.get("name",c.get("artist",{}).get("name",""))+c.get("joinphrase","") for c in recording.get("artist-credit",[]))
        title=recording.get("title","")
        length=recording.get("length",0)/1000
        for release in recording.get("releases",[]) or [{}]:
            date=release.get("date","");year=date[:4] if re.match(r"^\d{4}",date) else ""
            row=dict(title=title,artist=artist,album=release.get("title",""),year=year,
                     recording_id=recording.get("id",""),release_id=release.get("id",""),
                     version=recording.get("disambiguation",""),country=release.get("country",""),
                     length=length,status=release.get("status",""))
            key=(row["recording_id"],row["album"],year,row["version"])
            if key in seen:continue
            seen.add(key)
            title_score=SequenceMatcher(None,norm(local.get("title","")),norm(title)).ratio()
            artist_score=SequenceMatcher(None,norm(local.get("artist","")),norm(artist)).ratio() if local.get("artist") else 0
            album_match=bool(local.get("album")) and norm(local["album"])==norm(row["album"])
            duration_match=bool(duration and length and abs(duration-length)<=2)
            row["rank"]=title_score*45+artist_score*30+album_match*15+duration_match*10
            row["strong"]=bool(norm(local.get("title",""))==norm(title) and local.get("artist") and norm(local["artist"])==norm(artist)
                and album_match and duration_match and year and (not local.get("year") or local["year"]==year)
                and not row["version"] and row["status"]=="Official")
            rows.append(row)
    return sorted(rows,key=lambda r:r["rank"],reverse=True)

def confident(rows):
    strong=[r for r in rows if r["strong"]]
    # Identical metadata across editions is harmless; conflicting years/versions aren't.
    if len({tuple(r[f] for f in FIELDS) for r in strong})!=1:return None
    if not strong:return None
    best=strong[0]
    for other in rows:
        if other["rank"]>=best["rank"]-3 and tuple(other[f] for f in FIELDS)!=tuple(best[f] for f in FIELDS):return None
    return best

def quote(value):return '"'+value.replace('\\','\\\\').replace('"','\\"')+'"'

class MusicBrainz:
    def __init__(self,cancel=None):self.cancel=cancel or threading.Event()
    def search(self,query):
        from auto_export import lock_file
        cache=STATE/"cache"/(hashlib.sha256(query.encode()).hexdigest()+".json")
        cached=load(cache)
        if cached and time.time()-cached["fetched"]<7*86400:return cached["response"]
        while not self.cancel.is_set():
            try:
                with lock_file(STATE/"request.lock"):
                    last=load(STATE/"rate.json",{}).get("time",0)
                    if self.cancel.wait(max(0,1.1-(time.time()-last))):raise InterruptedError("Lookup cancelled")
                    save(STATE/"rate.json",{"time":time.time()})
                    url="https://musicbrainz.org/ws/2/recording/?"+urllib.parse.urlencode({"query":query,"fmt":"json","limit":25})
                    request=urllib.request.Request(url,headers={"User-Agent":USER_AGENT,"Accept":"application/json"})
                    try:
                        with urllib.request.urlopen(request,timeout=12) as response:data=json.load(response)
                    except urllib.error.HTTPError as exc:
                        if exc.code in (429,503):
                            retry=exc.headers.get("Retry-After","10")
                            delay=min(60,max(10,int(retry))) if str(retry).isdigit() else 10
                            save(STATE/"rate.json",{"time":time.time()+delay})
                        raise
                    if not isinstance(data.get("recordings"),list):raise ValueError("Unexpected MusicBrainz response")
                    save(cache,{"fetched":time.time(),"response":data});return data
            except (BlockingIOError,PermissionError):
                if self.cancel.wait(.25):break
        raise InterruptedError("Lookup cancelled")

def lookup(source,client=None):
    from song_metadata import read_metadata
    import mutagen
    source=Path(source);local=read_metadata(source,use_online=False)
    hints=dict(local)
    if not hints["artist"] and hints.get("origins",{}).get("title")=="filename" and len(hints["title"].split(" - "))==2:
        hints["artist"],hints["title"]=hints["title"].split(" - ",1)
    audio=mutagen.File(source);duration=getattr(getattr(audio,"info",None),"length",0)
    prior=selection(source)
    if prior and prior.get("mode") in ("chosen","keep","automatic"):
        return {"local":local,"rows":[],"status":"Saved choice" if prior['mode']!="keep" else "Kept local", "selected":prior["values"]}
    if not hints["title"]:return {"local":local,"rows":[],"status":"Needs title","selected":None}
    client=client or MusicBrainz()
    query="recording:"+quote(hints["title"])
    if hints["artist"]:query+=" AND artist:"+quote(hints["artist"])
    response=client.search(query)
    if not response["recordings"] and hints["artist"]:
        terms=" ".join(w+"~1" for w in re.findall(r"\w+",hints["title"]) if len(w)>2)
        if terms:response=client.search("artist:"+quote(hints["artist"])+" AND recording:("+terms+")")
    rows=candidates(response,hints,duration)
    # A truncated recording search cannot establish uniqueness.
    best=confident(rows) if int(response.get("count",response.get("recording-count",len(response["recordings"]))))<=25 else None
    if best:accept(source,best,"automatic")
    return {"local":local,"rows":rows,"status":"Auto-filled" if best else ("Choose a match" if rows else "No match"),"selected":best}

def audio_files(root):
    root=Path(root)
    if root.is_file():return [root] if root.suffix.lower() in AUDIO else []
    return sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix.lower() in AUDIO)
