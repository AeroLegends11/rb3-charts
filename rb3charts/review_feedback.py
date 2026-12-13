"""Source-timed listening annotations, never generation or training inputs."""
import json
import math
import re
from collections import Counter
from pathlib import Path

from .audio import fingerprint


SCHEMA="rb3charts-source-review-feedback"
CATEGORIES=(
    "wrong_part","missing_notes","extra_notes","wrong_chord","wrong_pattern",
    "timing","separation_artifact","good_example",
)
ROLES=("unspecified","keep_current","follow_moving","follow_repeated","uncertain")


def _number(value,context):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError(f"{context} must be a finite number")
    return value


def validate_review_feedback(path,run=None):
    payload=json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload,dict) or payload.get("schema")!=SCHEMA or payload.get("schema_version")!=1:
        raise ValueError("Unsupported source-review feedback schema")
    if payload.get("scope")!="post-generation listening feedback only":
        raise ValueError("Feedback must remain post-generation listening feedback only")
    source=payload.get("source")
    if not isinstance(source,dict):
        raise ValueError("Feedback source identity is missing")
    for key in ("audio_sha256","midi_sha256"):
        if not isinstance(source.get(key),str) or not re.fullmatch(r"[a-f0-9]{64}",source[key]):
            raise ValueError(f"source.{key} must be a SHA-256 digest")
    duration=_number(source.get("duration_seconds"),"source.duration_seconds")
    if duration<=0:
        raise ValueError("Source duration must be positive")
    entries=payload.get("entries")
    if not isinstance(entries,list):
        raise ValueError("Feedback entries must be an array")
    counts={}
    for index,item in enumerate(entries):
        context=f"entries[{index}]"
        if not isinstance(item,dict):
            raise ValueError(f"{context} must be an object")
        start=_number(item.get("start_seconds"),f"{context}.start_seconds")
        end=_number(item.get("end_seconds"),f"{context}.end_seconds")
        if not 0<=start<end<=duration:
            raise ValueError(f"{context} must be a nonempty interval within source duration")
        if item.get("instrument") not in ("guitar","bass","drums","keys"):
            raise ValueError(f"{context} has an unsupported instrument")
        if item.get("difficulty") not in ("expert","hard","medium","easy"):
            raise ValueError(f"{context} has an unsupported difficulty")
        if item.get("category") not in CATEGORIES or item.get("desired_role") not in ROLES:
            raise ValueError(f"{context} has an unsupported category or desired role")
        if item["instrument"]!="guitar" and item["desired_role"]!="unspecified":
            raise ValueError(f"{context} guitar-role hints require the Guitar instrument")
        if not isinstance(item.get("comment"),str):
            raise ValueError(f"{context}.comment must be text")
        if not isinstance(item.get("audio_mode"),str):
            raise ValueError(f"{context}.audio_mode must be text")
        counts[item["category"]]=counts.get(item["category"],0)+1
    if run is not None:
        folder=Path(run)
        original=json.loads((folder/"source"/"source.json").read_text(encoding="utf-8"))
        metadata=json.loads((folder/"metadata"/"song.json").read_text(encoding="utf-8"))
        if source["audio_sha256"]!=original["sha256"]:
            raise ValueError("Feedback audio identity does not match the selected run")
        if source["midi_sha256"]!=fingerprint(folder/"midi"/"notes.mid"):
            raise ValueError("Feedback chart identity does not match the selected run")
        if abs(duration-float(metadata["source_seconds"]))>1e-6:
            raise ValueError("Feedback source duration does not match the selected run")
        charts=json.loads((folder/"analysis"/"charts.json").read_text(encoding="utf-8"))
        for item in entries:
            if item["instrument"] not in charts or item["difficulty"] not in charts[item["instrument"]]:
                raise ValueError("Feedback instrument/difficulty is absent from the selected run")
    return {
        "schema_version":1,
        "scope":"post-generation listening feedback only",
        "entries":len(entries),
        "category_counts":counts,
        "source":source,
        "run_identity_verified":run is not None,
        "training_admitted":False,
    }


def diagnose_review_feedback(path,run):
    """Attach observed stage evidence without assuming a listener's diagnosis is correct."""
    validation=validate_review_feedback(path,run)
    payload=json.loads(Path(path).read_text(encoding="utf-8"))
    folder=Path(run)
    consumed={str(Path(path).resolve()):fingerprint(path)}
    cache={}
    entries=[]
    for observation in payload["entries"]:
        instrument=observation["instrument"]
        if instrument not in cache:
            cache[instrument]={}
            for kind,suffix in (("trace","event-trace"),("snapshots","stage-snapshots")):
                artifact=folder/"analysis"/f"{instrument}-{suffix}.json"
                if artifact.is_file():
                    cache[instrument][kind]=json.loads(artifact.read_text(encoding="utf-8"))
                    consumed[str(artifact.resolve())]=fingerprint(artifact)
        artifacts=cache[instrument]
        start,end=observation["start_seconds"],observation["end_seconds"]
        def in_window(row):
            return start<=float(row["start"])<end
        trace=artifacts.get("trace")
        trace_rows=[row for row in trace["events"] if in_window(row)] if trace is not None else []
        trace_evidence=(
            {
                "status":"available",
                "candidates":len(trace_rows),
                "outcomes":dict(Counter(row["outcome"] for row in trace_rows)),
                "representation_counts":{
                    key:dict(Counter(row.get(key,"unavailable_in_legacy_trace") for row in trace_rows))
                    for key in ("selection_representation","expert_representation")
                },
                "revoiced_candidates":[
                    {
                        "source_id":row["source_id"],"start":row["start"],"pitch":row["pitch"],
                        "selection_representation":row.get("selection_representation"),
                        "expert_representation":row.get("expert_representation"),
                        "selected_events":row.get("selected_events"),
                        "expert_notes":row.get("expert_notes",[]),
                    }
                    for row in trace_rows
                    if "revoiced" in (row.get("selection_representation"),row.get("expert_representation"))
                ],
            } if trace is not None else {"status":"unavailable"}
        )
        snapshots=artifacts.get("snapshots")
        stages=[]
        if snapshots is not None:
            source_stages=list(snapshots["stages"])
            reduction=snapshots.get("reductions",{}).get("difficulties",{}).get(observation["difficulty"])
            if reduction is not None:
                source_stages.append(reduction)
            for stage in source_stages:
                notes=[row for row in stage["notes"] if in_window(row)]
                stages.append({
                    "stage":stage["stage"],"attacks":len({row["start"] for row in notes}),
                    "chord_attacks":len({row["start"] for row in notes if len(row["lanes"])>1}),
                    "source_ids":sorted({
                        component for row in notes
                        for component in str(row.get("source_id","")).split("+") if component
                    }),
                    "notes":notes,
                })
        transitions=[]
        for before,after in zip(stages,stages[1:]):
            transitions.append({
                "from":before["stage"],"to":after["stage"],
                "attack_delta":after["attacks"]-before["attacks"],
                "removed_source_ids":sorted(set(before["source_ids"])-set(after["source_ids"])),
                "added_source_ids":sorted(set(after["source_ids"])-set(before["source_ids"])),
            })
        entries.append({
            "observation":observation,"candidate_evidence":trace_evidence,
            "stage_evidence_status":"available" if snapshots is not None else "unavailable",
            "stages":stages,"transitions":transitions,
        })
    return {
        "schema_version":1,"scope":"post-generation diagnostic evidence; no chart edits or model training",
        "validation":validation,"consumed_sha256":consumed,"entries":entries,
        "limitations":[
            "Counts are diagnostics, not accuracy or correctness labels.",
            "A source ID can survive while its original pitch/part is revoiced.",
            "An absent candidate does not distinguish source separation from transcription failure.",
            "Stages count attacks starting inside half-open source-time intervals; sustained carry-ins are excluded.",
        ],
    }


def compare_review_feedback(path,baseline,candidate):
    """Measure annotated intervals on another draft, never infer listening acceptance."""
    from .regression import _shape_metrics,_snapshots_to_notes,_snapshot_attacks,compare_chart_attacks
    verified=validate_review_feedback(path,baseline)
    baseline,candidate=Path(baseline),Path(candidate)
    payload=json.loads(Path(path).read_text(encoding="utf-8"))
    source=json.loads((candidate/"source"/"source.json").read_text(encoding="utf-8"))
    metadata=json.loads((candidate/"metadata"/"song.json").read_text(encoding="utf-8"))
    if source["sha256"]!=payload["source"]["audio_sha256"]:
        raise ValueError("Candidate original audio identity differs from the annotated baseline")
    if abs(float(metadata["source_seconds"])-payload["source"]["duration_seconds"])>1e-6:
        raise ValueError("Candidate source duration differs from the annotated baseline")
    decoded=fingerprint(baseline/"source"/"decoded.wav")
    if fingerprint(candidate/"source"/"decoded.wav")!=decoded:
        raise ValueError("Candidate decoded source audio differs from the annotated baseline")
    charts={}
    for label,folder in (("baseline",baseline),("candidate",candidate)):
        charts[label]=json.loads((folder/"analysis"/"charts.json").read_text(encoding="utf-8"))
    entries=[]
    for item in payload["entries"]:
        metrics={}
        notes={}
        for label in ("baseline","candidate"):
            instrument,difficulty=item["instrument"],item["difficulty"]
            if instrument not in charts[label] or difficulty not in charts[label][instrument]:
                raise ValueError(f"{label} lacks annotated {instrument}/{difficulty}")
            notes[label]=[
                note for note in charts[label][instrument][difficulty]
                if item["start_seconds"]<=note["start"]<item["end_seconds"]
            ]
            metrics[label]=_shape_metrics(_snapshots_to_notes(notes[label]))
        entries.append({
            "baseline_observation":item,
            "baseline":metrics["baseline"],"candidate":metrics["candidate"],
            "delta":{key:round(metrics["candidate"][key]-value,6)
                     for key,value in metrics["baseline"].items()},
            "attack_comparison":compare_chart_attacks(
                _snapshot_attacks(notes["baseline"]),_snapshot_attacks(notes["candidate"]),tolerance=.08,
            ),
        })
    consumed=[Path(path)]
    for folder in (baseline,candidate):
        consumed.extend(folder/relative for relative in (
            r"source\source.json",r"metadata\song.json",r"analysis\charts.json",r"midi\notes.mid",
        ))
    return {
        "schema_version":1,
        "scope":"post-generation interval diagnostics only; not a new listening verdict or automatic quality gate",
        "baseline_identity":verified,"candidate":str(candidate.resolve()),
        "candidate_midi_sha256":fingerprint(candidate/"midi"/"notes.mid"),
        "shared_decoded_sha256":decoded,
        "interval_scope":"half-open source-time onset intervals; sustained carry-ins excluded",
        "attack_match_tolerance_seconds":.08,"entries":entries,
        "consumed_sha256":{str(p):fingerprint(p) for p in consumed},
        "training_admitted":False,
    }


FEEDBACK_CONTROLS='''
<details id="source-feedback"><summary>Mark a musical problem or a good example</summary>
<p>Mark the start and end while listening, then save an observation.
Times refer to the original song, independent of the selected playback stem.
These notes do not edit the chart or enter model training.
Export JSON before closing; browser storage is only a convenience.</p>
<div class="controls">
<button id="feedback-start">Set start here</button>
<button id="feedback-end">Set end here</button>
<label>Song start <input id="feedback-from" type="number" min="0" step="0.001" value="0"></label>
<label>Song end <input id="feedback-to" type="number" min="0" step="0.001" value="0"></label>
<label>Observation <select id="feedback-category">
<option value="wrong_part">Wrong guitar / musical part</option>
<option value="missing_notes">Missing notes</option>
<option value="extra_notes">Extra notes</option>
<option value="wrong_chord">Wrong chord / single choice</option>
<option value="wrong_pattern">Wrong lane pattern</option>
<option value="timing">Timing problem</option>
<option value="separation_artifact">Separation bleed / distortion</option>
<option value="good_example">Good example: preserve this</option>
</select></label>
<label>Guitar role <select id="feedback-role">
<option value="unspecified">No role preference</option>
<option value="keep_current">Keep the currently featured part</option>
<option value="follow_moving">Follow the moving riff</option>
<option value="follow_repeated">Follow the repeated strums</option>
<option value="uncertain">Unsure which part should lead</option>
</select></label></div>
<p><label>What should be different?
<textarea id="feedback-comment" rows="2" style="width:95%"></textarea></label></p>
<button id="feedback-save">Save observation</button>
<button id="feedback-export">Export feedback JSON</button>
<p id="feedback-status" role="status"></p><ol id="feedback-list"></ol></details>
'''


FEEDBACK_SCRIPT=r'''
<script>
(() => {
    const identity=payload.feedback_source, status=document.getElementById('feedback-status');
    const from=document.getElementById('feedback-from'), to=document.getElementById('feedback-to');
    const list=document.getElementById('feedback-list'), role=document.getElementById('feedback-role');
    const storageKey='rb3charts-source-feedback:'+identity.audio_sha256+':'+identity.midi_sha256;
    let entries=[], storageMessage='';
    function say(text){status.textContent=text;}
    function validate(item){
        return item && Number.isFinite(item.start_seconds) && Number.isFinite(item.end_seconds)
            && item.start_seconds>=0 && item.start_seconds<item.end_seconds
            && item.end_seconds<=identity.duration_seconds
            && Object.keys(data).includes(item.instrument)
            && Object.keys(data[item.instrument]).includes(item.difficulty)
            && payload.feedback_categories.includes(item.category)
            && payload.feedback_roles.includes(item.desired_role)
            && (item.instrument==='guitar'||item.desired_role==='unspecified')
            && typeof item.comment==='string' && typeof item.audio_mode==='string';
    }
    try {
        const saved=localStorage.getItem(storageKey);
        if(saved){
            const parsed=JSON.parse(saved);
            if(!Array.isArray(parsed)||!parsed.every(validate))throw new Error('Invalid saved feedback');
            entries=parsed;
        }
    } catch(error) {
        storageMessage='Browser storage could not be read: '+error.message+'. Export JSON to retain new observations.';
        say(storageMessage);
    }
    const songTime=()=>Math.min(identity.duration_seconds,Math.max(0,chartTime()-lead));
    document.getElementById('feedback-start').onclick=()=>from.value=songTime().toFixed(3);
    document.getElementById('feedback-end').onclick=()=>to.value=songTime().toFixed(3);
    function render(){
        list.replaceChildren();
        entries.forEach((item,index)=>{
            const row=document.createElement('li');
            row.textContent=item.start_seconds.toFixed(3)+'-'+item.end_seconds.toFixed(3)+'s / '
                +item.instrument+' '+item.difficulty+' / '+item.category+' / '+item.desired_role+' / '+item.comment;
            const jump=document.createElement('button');jump.textContent='Jump';
            jump.onclick=()=>audio.currentTime=Math.max(0,item.start_seconds+(stemMode(currentMode)?0:lead));
            const remove=document.createElement('button');remove.textContent='Remove';
            remove.onclick=()=>{entries.splice(index,1);persist();render();};
            row.append(' ',jump,' ',remove);list.append(row);
        });
    }
    function persist(){
        try {
            localStorage.setItem(storageKey,JSON.stringify(entries));
            storageMessage='';
            say(entries.length+' observations saved in this browser; export JSON for a portable copy.');
        } catch(error) {
            storageMessage='Browser storage could not be written: '+error.message+'. Export JSON before closing.';
            say(storageMessage);
        }
    }
    function updateRole(){role.disabled=inst.value!=='guitar';if(role.disabled)role.value='unspecified';}
    inst.addEventListener('change',updateRole);updateRole();
    document.getElementById('feedback-save').onclick=()=>{
        const item={
            start_seconds:from.value.trim()?Number(from.value):NaN,
            end_seconds:to.value.trim()?Number(to.value):NaN,
            instrument:inst.value,difficulty:diff.value,
            category:document.getElementById('feedback-category').value,desired_role:role.value,
            comment:document.getElementById('feedback-comment').value.trim(),audio_mode:currentMode,
        };
        if(!validate(item)){say('Set a nonempty start/end interval within the original song.');return;}
        entries.push(item);persist();render();
        document.getElementById('feedback-comment').value='';
    };
    document.getElementById('feedback-export').onclick=()=>{
        if(!/^[a-f0-9]{64}$/.test(identity.audio_sha256)||!/^[a-f0-9]{64}$/.test(identity.midi_sha256)){
            say('This legacy page lacks verified source/chart identity. Regenerate or replay a complete run before exporting.');
            return;
        }
        const result={
            schema:'rb3charts-source-review-feedback',schema_version:1,
            scope:'post-generation listening feedback only',source:identity,entries,
        };
        const link=document.createElement('a');
        const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)+'\n'],{type:'application/json'}));
        link.href=url;link.download='rb3charts-review-feedback-'+identity.midi_sha256.slice(0,12)+'.json';
        link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
        say('Exported '+entries.length+' observations.'+(storageMessage?' '+storageMessage:''));
    };
    render();
})();
</script>
'''
