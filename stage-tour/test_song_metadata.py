from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from song_metadata import read_metadata

class MetadataTests(unittest.TestCase):
    def test_tags_date_and_manual_override(self):
        class Audio:
            tags={"title":["Tagged Song"],"artist":["Performer"],"album":["Record"],"date":["2024-05-06"]}
        with patch("mutagen.File",return_value=Audio()):
            result=read_metadata("01. filename.flac",overrides={"artist":"My edited artist"})
        self.assertEqual([result[k] for k in ("title","artist","album","year")],["Tagged Song","My edited artist","Record","2024"])
        self.assertEqual(result["origins"]["artist"],"manual")

    def test_missing_or_bad_tags_do_not_invent_artist_album_year(self):
        with patch("mutagen.File",side_effect=ValueError("bad tags")):
            result=read_metadata("12. Untagged Song.mp3")
        self.assertEqual(result["title"],"Untagged Song")
        self.assertEqual((result["artist"],result["album"],result["year"]),("","",""))

    def test_real_flac_tags_are_read_without_changing_file(self):
        import numpy as np
        import soundfile as sf
        from mutagen.flac import FLAC
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"track.flac";sf.write(path,np.zeros(800),8000)
            tags=FLAC(path);tags.update(title=["Actual Title"],artist=["Actual Artist"],album=["Actual Album"],date=["1999"]);tags.save()
            original=path.read_bytes();result=read_metadata(path)
            self.assertEqual(result["title"],"Actual Title");self.assertEqual(result["year"],"1999")
            self.assertEqual(path.read_bytes(),original)

    def test_batch_hook_uses_each_tracks_tags_and_keeps_manual_overrides(self):
        from dataclasses import dataclass
        from rb3charts import autochart_song
        from song_metadata import install_generation_hook
        @dataclass
        class Options:
            source:Path
            title:str=""
            artist:str=""
            album:str=""
            year:str=""
        with tempfile.TemporaryDirectory() as tmp:
            captured=[]
            def original(options,*args,**kwargs):
                captured.append(options)
                folder=Path(tmp)/str(len(captured));folder.mkdir()
                return {"folder":str(folder)}
            class Audio:
                tags={"title":["Tagged title"],"artist":["Tagged artist"],"album":["Album"],"date":["2005"]}
            with patch.object(autochart_song,"generate_autochart_song",original),patch("mutagen.File",return_value=Audio()):
                install_generation_hook()
                result=autochart_song.generate_autochart_song(Options(Path("01. File.mp3"),title="01. File",artist="Edited artist"))
            self.assertEqual(captured[0].title,"Tagged title")
            self.assertEqual(captured[0].artist,"Edited artist")
            self.assertEqual(result["year"],"2005")
            self.assertTrue((Path(result["folder"])/"result.json").exists())
