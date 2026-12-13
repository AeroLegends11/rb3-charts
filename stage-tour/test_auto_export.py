from pathlib import Path
import json
import tempfile
import unittest
from auto_export import discover,scan,read_json

class AutoExportTests(unittest.TestCase):
    def song(self,root,name,status="autochart_song_review"):
        p=root/name;p.mkdir(parents=True)
        (p/"result.json").write_text(json.dumps({"title":name,"status":status}))
        (p/"expert-events.json").write_text('{}')
        (p/"source.flac").write_bytes(b'fixture')
        return p

    def test_complete_only_prunes_internal_guitar_and_partial_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=self.song(root,"autochart-song-ready")
            self.song(a/"guitar","nested","fretformer_review")
            b=self.song(root,"autochart-song-incomplete","autochart_song_incomplete")
            partial=self.song(root,"autochart-song-partial");(partial/"result.json").write_text('{')
            calls=[]
            def export(path,dest,open_notes):
                calls.append((path,open_notes));return {"id":path.name,"adaptation":{}}
            result=scan(root,root/"dest",root/"report.json",policy="skip",exporter=export)
            self.assertEqual(calls,[(a,"skip")]);self.assertEqual(result["exported"],1);self.assertEqual(result["pending"],1)
            self.assertEqual(len(list(discover(root))),2)

    def test_restart_deduplicates_and_later_completion_is_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=self.song(root,"autochart-song-a");b=self.song(root,"autochart-song-b","running")
            dest=root/"dest";report=root/"report.json";calls=[]
            def export(path,target,open_notes):
                calls.append(path.name)
                packet=target/"Songs"/path.name;packet.mkdir(parents=True,exist_ok=True);(packet/"song.json").write_text('{}')
                return {"id":path.name,"adaptation":{"skipped_open_source_ids":["open-1"]}}
            scan(root,dest,report,policy="skip",exporter=export)
            scan(root,dest,report,policy="skip",exporter=export)
            self.assertEqual(calls,[a.name])
            (b/"result.json").write_text(json.dumps({"status":"autochart_song_review"}))
            result=scan(root,dest,report,policy="skip",exporter=export)
            self.assertEqual(calls,[a.name,b.name]);self.assertEqual(result["exported"],2);self.assertEqual(result["pending"],0)
            self.assertEqual(result["skipped_open_notes"],2)

    def test_failure_does_not_block_other_songs_and_policy_change_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.song(root,"autochart-song-a");self.song(root,"autochart-song-b")
            def export(path,dest,open_notes):
                if path.name.endswith('a') and open_notes=='reject':raise ValueError("open notes")
                return {"id":path.name,"adaptation":{}}
            result=scan(root,root/"dest",root/"report.json",exporter=export)
            self.assertEqual((result['exported'],result['pending']),(1,1))
            result=scan(root,root/"dest",root/"report.json",policy="skip",exporter=export)
            self.assertEqual((result['exported'],result['pending']),(2,0))

    def test_since_excludes_old_reviews(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.song(root,"autochart-song-old")
            self.assertEqual(list(discover(root,(p/"result.json").stat().st_mtime+1)),[])
