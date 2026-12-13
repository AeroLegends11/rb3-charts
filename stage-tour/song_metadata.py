"""Read local audio tags without changing audio or contacting online services."""
from pathlib import Path
import re

FIELDS=("title","artist","album","year")

def read_metadata(source, fallback_title="", overrides=None, use_online=True):
    source=Path(source)
    values={field:"" for field in FIELDS};origins={}
    try:
        import mutagen
        audio=mutagen.File(source,easy=True)
        tags=audio.tags if audio is not None and audio.tags else {}
        def first(*keys):
            for key in keys:
                raw=tags.get(key,[])
                if isinstance(raw,str):raw=[raw]
                for value in raw:
                    if str(value).strip():return str(value).strip()
            return ""
        for field in ("title","artist","album"):
            values[field]=first(field)
        date=first("date","year")
        match=re.match(r"^(\d{4})(?:\D|$)",date)
        if match and 1000<=int(match[1])<=9999:values["year"]=match[1]
        origins.update({field:"audio_tag" for field in FIELDS if values[field]})
    except Exception:
        # Corrupt/unsupported tags must not prevent manual metadata or charting.
        pass
    if not values["title"]:
        name=fallback_title or (source.stem if source.stem!="source" else "")
        values["title"]=re.sub(r"^\s*\d{1,3}\s*[.\-]\s*", "", name).strip()
        origins["title"]="filename" if values["title"] else "missing"
    if use_online and source.is_file():
        from online_metadata import selection
        chosen=selection(source)
        if chosen and chosen.get("mode")!="keep":
            for field,value in chosen.get("values",{}).items():
                if field in FIELDS:
                    values[field]=value;origins[field]="online_choice" if chosen["mode"]=="chosen" else "online_confident"
    for field,value in (overrides or {}).items():
        if field in FIELDS and str(value or "").strip():
            values[field]=str(value).strip();origins[field]="manual"
    return {**values,"origins":origins}

def install_generation_hook():
    """Apply per-song metadata to the companion's workers, leaving the base app untouched."""
    from dataclasses import replace
    from rb3charts import autochart_song
    from auto_export import atomic_json
    original=autochart_song.generate_autochart_song
    if getattr(original,"_metadata_hook",False):return
    def generate(options,*args,**kwargs):
        overrides={field:getattr(options,field,"") for field in FIELDS}
        # Album queues supply the filename as a fallback title, not a manual edit.
        if overrides["title"]==Path(options.source).stem:overrides["title"]=""
        base=read_metadata(options.source)
        overrides={f:v for f,v in overrides.items() if v and str(v)!=base.get(f)}
        metadata=read_metadata(options.source,overrides=overrides)
        result=original(replace(options,**{f:metadata[f] for f in FIELDS}),*args,**kwargs)
        result.update({f:metadata[f] for f in FIELDS})
        result["song_metadata"]=metadata
        atomic_json(Path(result["folder"])/"result.json",result)
        return result
    generate._metadata_hook=True
    autochart_song.generate_autochart_song=generate
