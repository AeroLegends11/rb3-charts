import copy
import json

import pytest

from rb3charts.audio import fingerprint
from rb3charts.review_feedback import (
    CATEGORIES, ROLES, FEEDBACK_SCRIPT, SCHEMA, validate_review_feedback,
    diagnose_review_feedback,
    compare_review_feedback,
)


@pytest.fixture
def feedback():
    return {
        "schema":SCHEMA,"schema_version":1,
        "scope":"post-generation listening feedback only",
        "source":{"audio_sha256":"a"*64,"midi_sha256":"b"*64,"duration_seconds":20},
        "entries":[{
            "start_seconds":5.25,"end_seconds":8.5,"instrument":"guitar",
            "difficulty":"expert","category":"wrong_part","desired_role":"follow_moving",
            "comment":"Keep the repeated strums before this, then follow the riff.",
            "audio_mode":"stem:guitar",
        }],
    }


def test_feedback_verifies_exact_run_identity_and_rejects_modified_chart(tmp_path,feedback):
    run=tmp_path/"run"
    for name in ("source","metadata","midi","analysis"):
        (run/name).mkdir(parents=True)
    (run/"source"/"source.json").write_text(json.dumps({"sha256":"a"*64}))
    (run/"metadata"/"song.json").write_text(json.dumps({"source_seconds":20}))
    (run/"midi"/"notes.mid").write_bytes(b"fixture-chart")
    (run/"analysis"/"charts.json").write_text(json.dumps({"guitar":{"expert":[]}}))
    feedback["source"]["midi_sha256"]=fingerprint(run/"midi"/"notes.mid")
    path=tmp_path/"feedback.json"
    path.write_text(json.dumps(feedback))
    result=validate_review_feedback(path,run)
    assert result["run_identity_verified"]
    assert not result["training_admitted"]
    assert result["category_counts"]=={"wrong_part":1}
    (run/"midi"/"notes.mid").write_bytes(b"modified-chart")
    with pytest.raises(ValueError,match="chart identity"):
        validate_review_feedback(path,run)


@pytest.mark.parametrize("changes",[
    {"start_seconds":-1},{"end_seconds":21},{"end_seconds":5.25},
    {"start_seconds":True},{"end_seconds":float("nan")},
    {"instrument":"bass"},{"category":"invent_notes"},{"comment":None},
])
def test_feedback_rejects_ambiguous_or_invalid_intervals(tmp_path,feedback,changes):
    feedback["entries"][0].update(changes)
    path=tmp_path/"feedback.json"
    path.write_text(json.dumps(feedback))
    with pytest.raises(ValueError):
        validate_review_feedback(path)


def test_feedback_rejects_generation_scope_and_unknown_source(tmp_path,feedback):
    path=tmp_path/"feedback.json"
    for key,value in (("scope","training"),("source",{"duration_seconds":20})):
        invalid=copy.deepcopy(feedback)
        invalid[key]=value
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            validate_review_feedback(path)


def test_feedback_diagnosis_exposes_revoicing_and_stage_removal(tmp_path,feedback):
    from rb3charts.events import write_event_trace
    from rb3charts.model import Note,save_json
    from rb3charts.regression import stage_entry
    run=tmp_path/"run"
    for name in ("source","metadata","midi","analysis"):
        (run/name).mkdir(parents=True)
    save_json(run/"source"/"source.json",{"sha256":"a"*64})
    save_json(run/"metadata"/"song.json",{"source_seconds":20})
    (run/"midi"/"notes.mid").write_bytes(b"fixture-chart")
    feedback["source"]["midi_sha256"]=fingerprint(run/"midi"/"notes.mid")
    retained=Note(6,6.1,(1,),pitch=51,source_id="low+riff")
    removed=Note(7,7.1,(2,),pitch=60,source_id="extra")
    save_json(run/"analysis"/"charts.json",{"guitar":{"expert":[retained]}})
    rows=[
        {"source_id":sid,"start":start,"end":start+.1,"pitch":pitch,
         "accepted":True,"confidence":.9}
        for sid,start,pitch in (("low",6,51),("riff",6.02,63),("extra",7,60))
    ]
    save_json(run/"analysis"/"guitar-guitar-events.json",{"events":rows})
    selected=[dict(rows[0],source_id="low+riff"),rows[2]]
    write_event_trace(run/"analysis","guitar",selected,[retained])
    save_json(run/"analysis"/"guitar-stage-snapshots.json",{
        "stages":[stage_entry("after_map",[retained,removed]),
                  stage_entry("after_playability",[retained])],
    })
    path=tmp_path/"feedback.json"
    save_json(path,feedback)
    report=diagnose_review_feedback(path,run)
    evidence=report["entries"][0]
    assert evidence["candidate_evidence"]["candidates"]==3
    assert evidence["candidate_evidence"]["revoiced_candidates"][0]["source_id"]=="riff"
    assert evidence["transitions"][0]["attack_delta"]==-1
    assert evidence["transitions"][0]["removed_source_ids"]==["extra"]
    assert evidence["stages"][1]["source_ids"]==["low","riff"]
    assert len(report["consumed_sha256"])==3


def test_feedback_browser_controls_preserve_source_time_and_export(tmp_path,feedback):
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtQml import QJSEngine
    app=QCoreApplication.instance() or QCoreApplication([])
    engine=QJSEngine()
    setup=r'''
    var elements={}, stored={}, exported='';
    function element(id){
        if(!elements[id])elements[id]={
            value:'',textContent:'',disabled:false,children:[],
            addEventListener:function(){},
            replaceChildren:function(){this.children=[];},
            append:function(){this.children.push(...arguments);},
            click:function(){},
        };
        return elements[id];
    }
    var document={getElementById:element,createElement:()=>element('created'+Math.random())};
    var localStorage={getItem:k=>stored[k]||null,setItem:(k,v)=>stored[k]=v};
    var URL={createObjectURL:blob=>{exported=blob.parts.join('');return 'blob:test';},revokeObjectURL:()=>{}};
    function Blob(parts){this.parts=parts;}
    function setTimeout(fn){fn();}
    var inst=element('inst'),diff=element('diff'),audio={currentTime:7.25},lead=2;
    inst.value='guitar';diff.value='expert';
    var currentMode='song',data={guitar:{expert:[]},bass:{hard:[]}};
    var stemMode=mode=>mode.startsWith('stem:'),chartTime=()=>audio.currentTime+(stemMode(currentMode)?lead:0);
    '''
    setup+="\nvar payload="+json.dumps({
        "feedback_source":feedback["source"],
        "feedback_categories":CATEGORIES,"feedback_roles":ROLES,
    })+";"
    result=engine.evaluate(setup+FEEDBACK_SCRIPT.replace("<script>","").replace("</script>",""))
    assert not result.isError(),result.toString()
    result=engine.evaluate(r'''
        element('feedback-start').onclick();
        currentMode='stem:guitar';audio.currentTime=8.5;
        element('feedback-end').onclick();
        element('feedback-category').value='wrong_part';
        element('feedback-role').value='follow_moving';
        element('feedback-comment').value='Follow the moving riff';
        element('feedback-save').onclick();
        element('feedback-export').onclick();
        exported;
    ''')
    assert not result.isError(),result.toString()
    exported=json.loads(result.toString())
    assert exported["entries"][0]["start_seconds"]==5.25
    assert exported["entries"][0]["end_seconds"]==8.5
    assert exported["entries"][0]["audio_mode"]=="stem:guitar"
    assert exported["entries"][0]["desired_role"]=="follow_moving"
    path=tmp_path/"export.json"
    path.write_text(json.dumps(exported))
    assert validate_review_feedback(path)["entries"]==1
    assert engine.evaluate("element('feedback-comment').value").toString()==""
    assert app is not None


@pytest.mark.parametrize("mismatch",[None,"decoded","duration","instrument"])
def test_feedback_compares_new_chart_without_relabelling_the_old_judgment(tmp_path,feedback,mismatch):
    from rb3charts.model import Note,save_json
    runs=[]
    for label in ("baseline","candidate"):
        run=tmp_path/label
        for name in ("source","metadata","midi","analysis"):
            (run/name).mkdir(parents=True)
        save_json(run/"source"/"source.json",{"sha256":"a"*64})
        save_json(run/"metadata"/"song.json",{"source_seconds":20})
        (run/"source"/"decoded.wav").write_bytes(b"identical-decoded-waveform")
        (run/"midi"/"notes.mid").write_bytes(label.encode())
        notes=[Note(6,6.1,(1,),source_id="first",pitch=60),
               Note(7,7.1,(1,),source_id="second",pitch=60)]
        if label=="candidate":
            notes[1].pitch=64
            notes[1].lanes=(3,)
            notes.extend([Note(6.5,6.6,(0,2),source_id="extra",pitch=48),
                          Note(8.5,8.6,(2,),source_id="outside",pitch=62)])
        save_json(run/"analysis"/"charts.json",{"guitar":{"expert":notes}})
        runs.append(run)
    baseline,candidate=runs
    feedback["source"]["midi_sha256"]=fingerprint(baseline/"midi"/"notes.mid")
    path=tmp_path/"feedback.json"
    save_json(path,feedback)
    original=path.read_bytes()
    if mismatch=="decoded":
        (candidate/"source"/"decoded.wav").write_bytes(b"different-waveform")
    elif mismatch=="duration":
        save_json(candidate/"metadata"/"song.json",{"source_seconds":19})
    elif mismatch=="instrument":
        save_json(candidate/"analysis"/"charts.json",{"bass":{"expert":[]}})
    if mismatch:
        with pytest.raises(ValueError):
            compare_review_feedback(path,baseline,candidate)
        return
    report=compare_review_feedback(path,baseline,candidate)
    row=report["entries"][0]
    assert row["baseline"]["attacks"]==2
    assert row["candidate"]["attacks"]==3
    assert row["delta"]["attacks"]==1
    assert row["baseline_observation"]==feedback["entries"][0]
    assert report["candidate_midi_sha256"]!=feedback["source"]["midi_sha256"]
    assert "not a new listening verdict" in report["scope"]
    assert not report["training_admitted"]
    assert path.read_bytes()==original
