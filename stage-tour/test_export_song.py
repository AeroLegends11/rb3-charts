import json
from pathlib import Path
import tempfile
import unittest
from export_song import prepare, export


class ExportTests(unittest.TestCase):
    def fixture(self, root):
        root.mkdir()
        data = {"timing":{"resolution":192,"offset_seconds":0,"tempos":[{"tick":0,"bpm1000":120000},{"tick":192,"bpm1000":60000}],
                          "time_signatures":[{"tick":0,"numerator":4,"denominator":4}]},
                "events":[{"source_id":"original-1","tick":96,"start":.25,"end":1.5,"lanes":[0,2],
                           "ends_by_lane":{"0":.5,"2":1.5},"force":True,"tap":False,"open":False}]}
        (root/"expert-events.json").write_text(json.dumps(data))
        (root/"result.json").write_text(json.dumps({"title":"Fixture","artist":"Test"}))
        (root/"source.flac").write_bytes(b"audio placeholder for prepare-only tests")
        return root

    def test_zero_display_audio_never_publishes_packet(self):
        import soundfile as sf
        import numpy as np
        from export_song import write_packet
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/"short.wav"
            for frames in (0, 4000):
                sf.write(source,np.zeros(frames),8000)
                with self.assertRaisesRegex(ValueError,"measured duration"):
                    write_packet({"events":[{"end":0}]},source,{"id":"rb3-local-short"},root/"plugin")
                self.assertFalse((root/"plugin/Songs/rb3-local-short").exists())
                self.assertFalse((root/"plugin/active-song.json").exists())

    def test_tempo_boundary_and_independent_sustains(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=self.fixture(Path(tmp)/"run")
            original=(run/"expert-events.json").read_bytes()
            staged,_,payload=prepare(run)
            n=payload["notes"][0]
            self.assertEqual((n["seconds"],n["tick"],n["mask"]),(.25,240,5))
            self.assertEqual(n["sustains"],[{"mask":1,"seconds":.25,"ticks":240},{"mask":4,"seconds":1.25,"ticks":720}])
            self.assertTrue(staged["events"][0]["force"])
            self.assertEqual(original,(run/"expert-events.json").read_bytes())

    def test_rejects_open_without_changing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=self.fixture(Path(tmp)/"run")
            data=json.loads((run/"expert-events.json").read_text())
            data["events"][0].update(lanes=[],open=True,ends_by_lane={})
            (run/"expert-events.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"open notes"):
                prepare(run)

    def test_export_is_reusable_and_failure_keeps_active_song(self):
        import soundfile as sf
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=self.fixture(root/"run"); target=root/"plugin"
            sf.write(run/"source.flac",np.zeros(16000),8000)
            first=export(run,target)
            self.assertEqual(first,export(run,target))
            self.assertEqual(sf.info(first["audio_path"]).frames,16000)
            previous=(target/"active-song.json").read_bytes()
            data=json.loads((run/"expert-events.json").read_text())
            data["events"][0]["start"]=-1
            (run/"expert-events.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):export(run,target)
            self.assertEqual(previous,(target/"active-song.json").read_bytes())

    def test_explicit_open_skip_preserves_source_and_other_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=self.fixture(Path(tmp)/"run")
            path=run/"expert-events.json"
            data=json.loads(path.read_text())
            data["events"].append(dict(source_id="open-2", tick=288, start=1.0, end=1.0, lanes=[], open=True))
            path.write_text(json.dumps(data))
            original=path.read_bytes()
            staged,_,payload=prepare(run, "skip")
            self.assertEqual(len(staged["events"]),2)
            self.assertEqual(len(payload["notes"]),1)
            self.assertEqual(payload["notes"][0]["source_id"],"original-1")
            self.assertEqual(payload["adaptation"]["skipped_open_source_ids"],["open-2"])
            self.assertTrue(payload["id"].endswith("-skip-open"))
            self.assertEqual(path.read_bytes(),original)


    def test_second_export_keeps_first_library_packet(self):
        import soundfile as sf
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); first=self.fixture(root/"first"); second=self.fixture(root/"second")
            for run in (first,second):sf.write(run/"source.flac",np.zeros(16000),8000)
            path=second/"expert-events.json"
            data=json.loads(path.read_text());data["events"][0]["source_id"]="second-song"
            path.write_text(json.dumps(data))
            a=export(first,root/"plugin")
            manifest=root/"plugin/Songs"/a["id"]/"song.json"
            saved=manifest.read_bytes()
            b=export(second,root/"plugin")
            self.assertNotEqual(a["id"],b["id"])
            self.assertEqual(manifest.read_bytes(),saved)
            self.assertEqual(len(list((root/"plugin/Songs").glob("*/song.json"))),2)

    def test_metadata_refresh_reuses_id_audio_and_notes(self):
        import soundfile as sf
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=self.fixture(root/"run");sf.write(run/"source.flac",np.zeros(16000),8000)
            first=export(run,root/"plugin")
            audio=Path(first["audio_path"]).read_bytes()
            metadata={"title":"Edited title","artist":"Artist","album":"Album","year":"2001"}
            (run/"result.json").write_text(json.dumps({**metadata,"song_metadata":metadata}))
            second=export(run,root/"plugin")
            self.assertEqual(first["id"],second["id"])
            self.assertEqual(first["notes"],second["notes"])
            self.assertEqual(Path(second["audio_path"]).read_bytes(),audio)
            self.assertEqual(second["title"],"Edited title")
            self.assertEqual(json.loads((root/"plugin/Songs"/second["id"]/"song.json").read_text())["album"],"Album")

    def test_online_choice_reaches_existing_export_and_preserves_manual_fields(self):
        import soundfile as sf
        import numpy as np
        import online_metadata
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp,patch.object(online_metadata,"STATE",Path(tmp)/"metadata-state"):
            root=Path(tmp);run=self.fixture(root/"run");sf.write(run/"source.flac",np.zeros(16000),8000)
            metadata={"title":"Old title","artist":"Manual artist","album":"","year":"","origins":{"artist":"manual"}}
            (run/"result.json").write_text(json.dumps({**metadata,"song_metadata":metadata}))
            first=export(run,root/"plugin")
            online_metadata.accept(run/"source.flac",dict(title="Matched title",artist="Online artist",album="Matched album",year="2008"))
            second=export(run,root/"plugin")
            self.assertEqual(second['title'],"Matched title")
            self.assertEqual(second['artist'],"Manual artist")
            self.assertEqual(second['album'],"Matched album")
            self.assertEqual((first['id'],first['notes'],first['audio_sha256']),(second['id'],second['notes'],second['audio_sha256']))

if __name__ == "__main__":unittest.main()
