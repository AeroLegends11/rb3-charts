import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import mido
import numpy as np
import soundfile as sf
import import_custom as custom


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.song=self.root/"song"
        self.song.mkdir()

    def midi(self):
        path=self.song/"notes.mid"
        midi=mido.MidiFile(ticks_per_beat=480)
        tempo=mido.MidiTrack()
        tempo.extend([mido.MetaMessage("set_tempo",tempo=500000),
                      mido.MetaMessage("time_signature",numerator=4,denominator=4),
                      mido.MetaMessage("set_tempo",tempo=1000000,time=480)])
        guitar=mido.MidiTrack()
        guitar.extend([mido.MetaMessage("track_name",name="PART GUITAR"),
                       mido.Message("note_on",note=96,velocity=100,time=240),
                       mido.Message("note_off",note=96,time=60),
                       mido.Message("note_on",note=97,velocity=100,time=180),
                       mido.Message("note_on",note=98,velocity=100),
                       mido.Message("note_off",note=98,time=240),
                       mido.Message("note_off",note=97,time=240)])
        midi.tracks.extend([tempo,guitar])
        midi.save(path)
        return path

    def fixture(self):
        self.midi()
        sf.write(self.song/"song.wav",np.full((16000,2),.2),8000)
        (self.song/"song.ini").write_text("[Song]\nname = Authored fixture\nartist = Test\ncharter = Original author\n")
        return self.song

    def test_exact_midi_timing_taps_chord_tails_and_authorship(self):
        parsed=custom.parse_midi(self.midi(),2)
        a,b=parsed["events"]
        self.assertEqual((a["start"],a["end"]),(.25,.25))
        self.assertEqual(a["source_end_seconds_by_lane"],{"0":.3125})
        self.assertEqual(b["lanes"],[1,2])
        self.assertEqual(b["ends_by_lane"],{"1":1.5,"2":1.0})
        self.assertEqual(parsed["midi_sustain_cutoff_ticks"],161)
        self.assertTrue(all(e["evidence_kind"]=="authored_chart_event" for e in parsed["events"]))
        self.assertEqual(custom.parse_midi(self.song/"notes.mid",2,0)["events"][0]["end"],.3125)

    def test_missing_midi_note_off_rejected(self):
        path=self.midi()
        midi=mido.MidiFile(path)
        midi.tracks[1].pop(-2)
        midi.save(path)
        with self.assertRaisesRegex(ValueError,"Unterminated"):
            custom.parse_midi(path,2)

    def test_overlapping_midi_notes_rejected(self):
        path=self.midi()
        midi=mido.MidiFile(path)
        midi.tracks[1].insert(2,mido.Message("note_on",note=96,velocity=100))
        midi.save(path)
        with self.assertRaisesRegex(ValueError,"Overlapping"):
            custom.parse_midi(path,2)

    def test_midi_out_of_audio_including_blips_rejected(self):
        with self.assertRaisesRegex(ValueError,"beyond"):
            custom.parse_midi(self.midi(),1.4)

    def test_meter_changes_preserve_attack_and_sustain_seconds(self):
        path=self.midi()
        before=custom.parse_midi(path,2)
        midi=mido.MidiFile(path)
        midi.tracks[0][1].numerator=3
        midi.tracks[0].append(mido.MetaMessage('time_signature',numerator=7,denominator=8,time=240))
        midi.save(path)
        after=custom.parse_midi(path,2)
        self.assertEqual([(e['tick'],e['start'],e['ends_by_lane'],e['lanes']) for e in before['events']],[(e['tick'],e['start'],e['ends_by_lane'],e['lanes']) for e in after['events']])
        self.assertEqual(after['timing']['time_signatures'],[dict(tick=0,numerator=3,denominator=4),dict(tick=720,numerator=7,denominator=8)])

    def test_sysex_rejected(self):
        path=self.midi()
        midi=mido.MidiFile(path)
        midi.tracks[1].append(mido.Message("sysex",data=[80,83]))
        midi.save(path)
        with self.assertRaisesRegex(ValueError,"SysEx"):
            custom.parse_midi(path,2)

    def test_fine_resolution_preserves_odd_ticks_without_rounding(self):
        self.fixture();path=self.song/'notes.mid';midi=mido.MidiFile(path)
        midi.ticks_per_beat=192;midi.tracks[1][1].time=241;midi.save(path)
        parsed=custom.parse_midi(path,10)
        custom.save(self.root/'authored-events.json',parsed)
        packet=custom.make_payload(parsed,self.song/'song.wav',{}, {},self.root)
        self.assertEqual(packet['resolution'],960)
        for event,note in zip(parsed['events'],packet['notes']):
            self.assertEqual(note['tick'],event['tick']*5)
            self.assertEqual(note['seconds'],event['start'])
        self.assertEqual(packet['notes'][0]['tick'],1205)

    def test_authored_large_meter_preserved_without_note_timing_changes(self):
        path=self.song/'notes.chart'
        text='[Song]\n{\nResolution = 192\n}\n[SyncTrack]\n{\n0 = B 120000\n0 = TS 99\n384 = TS 4\n}\n[ExpertSingle]\n{\n192 = N 0 96\n}\n'
        path.write_text(text)
        parsed=custom.parse_chart(path,2)
        self.assertEqual(parsed['timing']['time_signatures'][0]['numerator'],99)
        self.assertEqual(parsed['events'][0]['start'],.5)
        self.assertEqual(parsed['events'][0]['end'],.75)
        self.assertEqual(path.read_text(),text)

    def test_7z_roundtrip_and_size_limit(self):
        import py7zr
        from unittest.mock import patch
        path=self.root/'fixture.7z'
        with py7zr.SevenZipFile(path,'w') as archive:archive.writestr(b'fixture bytes','Song Name/song.ini')
        custom.safe_un7z(path,self.root/'un7z')
        self.assertEqual((self.root/'un7z/Song Name/song.ini').read_bytes(),b'fixture bytes')
        with patch.object(custom,'MAX_BYTES',2):
            with self.assertRaisesRegex(ValueError,'limits'):custom.safe_un7z(path,self.root/'too-large')

    def test_catalog_identity_rejects_wrong_song_but_allows_title_variants(self):
        with self.assertRaisesRegex(ValueError,'different song'):
            custom.validate_catalog_identity(dict(title='And There Was Silence',artist='Primal Fear'),dict(title='Self-Destruct Personality',artist='Falling In Reverse'))
        custom.validate_catalog_identity(dict(title='Song (Live)',artist='Fixture'),dict(title='Song',artist='Fixture'))

    def test_rar_rejects_traversal_and_links_before_extraction(self):
        import rarfile
        from unittest.mock import MagicMock,patch
        for name,linked in [('../escape',False),('C:/escape',False),('safe',True)]:
            entry=MagicMock(filename=name,file_size=1,file_redir=None)
            entry.is_symlink.return_value=linked;entry.is_file.return_value=True;entry.is_dir.return_value=False
            archive=MagicMock();archive.infolist.return_value=[entry];archive.needs_password.return_value=False;archive.volumelist.return_value=['fixture.rar']
            with patch.object(rarfile,'tool_setup'),patch.object(rarfile,'RarFile') as reader:
                reader.return_value.__enter__.return_value=archive
                with self.assertRaisesRegex(ValueError,'Unsafe'):custom.safe_unrar(self.root/'fixture.rar',self.root/'rar-out')
                archive.open.assert_not_called()

    def test_safe_archive_rejects_traversal_and_duplicates(self):
        for name in ("../outside.wav","C:/outside.wav","..\\outside.wav"):
            archive=self.root/"unsafe.zip"
            with zipfile.ZipFile(archive,"w") as z:z.writestr(name,b"bad")
            with self.assertRaisesRegex(ValueError,"Unsafe"):
                custom.safe_unzip(archive,self.root/"unpack")
            self.assertFalse((self.root/"outside.wav").exists())
        with zipfile.ZipFile(archive,"w") as z:
            z.writestr("song/notes.mid",b"a");z.writestr("song/NOTES.mid",b"b")
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            custom.safe_unzip(archive,self.root/"unpack")

    def test_midi_alone_needs_audio(self):
        self.midi()
        with self.assertRaisesRegex(ValueError,"audio is required"):
            custom.prepare_custom(self.song,self.root/"out",lambda _:None)

    def test_chart_timing_and_offset_gate(self):
        chart=self.song/"notes.chart"
        text='''[Song]
{
  Name = "Fixture"
  Resolution = 192
  Offset = 0
}
[SyncTrack]
{
  0 = B 120000
  0 = TS 4
  192 = B 60000
}
[ExpertSingle]
{
  96 = N 0 192
  96 = N 2 96
}
'''
        chart.write_text(text)
        parsed=custom.parse_chart(chart,2)
        event=parsed["events"][0]
        self.assertEqual(event["start"],.25)
        self.assertEqual(event["ends_by_lane"],{"0":1.0,"2":.5})
        chart.write_text(text.replace("Offset = 0","Offset = 0.1"))
        with self.assertRaisesRegex(ValueError,"offset"):
            custom.parse_chart(chart,2)

    def test_zip_prepare_install_idempotence_and_existing_library(self):
        song=self.fixture()
        archive=self.root/"custom.zip"
        with zipfile.ZipFile(archive,"w") as z:
            for p in song.iterdir():z.write(p,"custom/"+p.name)
        result=custom.prepare_custom(archive,self.root/"out",lambda _:None)
        self.assertEqual(result["charter"],"Original author")
        self.assertEqual(result["events"],2)
        self.assertEqual(result["open_events"],0)
        run=Path(result["folder"])
        target=self.root/"game/BepInEx/plugins/RB3Bridge"
        target.mkdir(parents=True)
        (target/"StageTourBridge.dll").write_bytes(b"fixture")
        old=target/"Songs/old";old.mkdir(parents=True)
        (old/"song.json").write_text("preserve")
        with patch.object(custom,"game_root",return_value=self.root/"game"):
            packet=custom.install_prepared(run)
            second=custom.install_prepared(run)
        self.assertEqual(packet["id"],second["id"])
        self.assertEqual((old/"song.json").read_text(),"preserve")
        self.assertEqual(packet["notes"][0]["sustains"],[])
        self.assertEqual(packet["notes"][1]["sustains"],[
            {"mask":2,"seconds":1.0,"ticks":480},
            {"mask":4,"seconds":.5,"ticks":240}])
        self.assertFalse(packet["adaptation"]["notes_regenerated"])
        self.assertEqual(sf.info(packet["audio_path"]).frames,88200)

    def test_tampered_prepared_input_rejected(self):
        result=custom.prepare_custom(self.fixture(),self.root/"out",lambda _:None)
        run=Path(result["folder"])
        (run/"authored-events.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"changed"):
            custom.install_prepared(run)

    def test_explicit_open_policy(self):
        result=custom.prepare_custom(self.fixture(),self.root/"out",lambda _:None)
        run=Path(result["folder"])
        parsed=custom.read(run/"authored-events.json")
        parsed["events"][0].update(lanes=[],open=True,ends_by_lane={})
        with self.assertRaisesRegex(ValueError,"open notes"):
            custom.make_payload(parsed,run/"source.wav",{}, {},run)
        payload=custom.make_payload(parsed,run/"source.wav",{}, {},run,"skip")
        self.assertEqual(len(payload["notes"]),1)
        self.assertEqual(payload["adaptation"]["skipped_open_source_ids"],[parsed["events"][0]["source_id"]])

    def test_inconsistent_source_tick_and_seconds_rejected(self):
        result=custom.prepare_custom(self.fixture(),self.root/"out",lambda _:None)
        run=Path(result["folder"])
        parsed=custom.read(run/"authored-events.json")
        parsed["timing"]["resolution"]=192
        parsed["events"][0]["tick"]=1
        with self.assertRaisesRegex(ValueError,"tempo map disagree"):
            custom.make_payload(parsed,run/"source.wav",{}, {},run)

    def test_channel_mix_gain_and_sample_alignment(self):
        raw=self.root/"multi.wav"
        data=np.zeros((8000,4))
        data[123,0]=1.2;data[123,1]=.6;data[:,2]=.25;data[:,3]=.25
        sf.write(raw,data,8000,subtype="FLOAT")
        work=self.root/"mix";work.mkdir()
        mix=custom.mix_audio({"kind":"mogg","files":[raw],"pans":[-1,1,-2.5,2.5],
                             "vols":[0,0,0,0],"crowd":[2,3]},work/"audio.wav",work,lambda _:None)
        output,rate=sf.read(work/"audio.wav")
        self.assertEqual(rate,8000)
        self.assertEqual(len(output),8000)
        self.assertEqual(np.argmax(output[:,0]),123)
        self.assertAlmostEqual(output[123,0],.98,places=4)
        self.assertAlmostEqual(output[123,1],.49,places=4)
        self.assertEqual(mix["crowd_channels_omitted"],[2,3])


if __name__=="__main__":
    unittest.main()
