from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import online_metadata as online

def response(year="2001",version="",length=200000):
    return {"count":1,"recordings":[{"id":"recording-1","title":"A Song","length":length,"disambiguation":version,
        "artist-credit":[{"artist":{"name":"An Artist"}}],"releases":[{"id":"release-1","title":"An Album","date":year,"status":"Official"}]}]}

class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.local=dict(title="A Song",artist="An Artist",album="An Album",year="2001")
    def test_confident_requires_full_agreement(self):
        rows=online.candidates(response(),self.local,200)
        self.assertIsNotNone(online.confident(rows))
        for data in (response(version="live"),response(length=240000),response(year="2002")):
            self.assertIsNone(online.confident(online.candidates(data,self.local,200)))
        self.assertIsNone(online.confident(online.candidates(response(),{**self.local,"album":""},200)))
    def test_conflicting_editions_are_uncertain(self):
        data=response();data["recordings"][0]["releases"].append({"id":"release-2","title":"An Album","date":"2002","status":"Official"})
        self.assertIsNone(online.confident(online.candidates(data,{**self.local,"year":""},200)))
    def test_saved_choice_follows_audio_copy_and_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(online,"STATE",Path(tmp)/"state"):
            a=Path(tmp)/"a.wav";b=Path(tmp)/"b.wav";a.write_bytes(b'same audio');b.write_bytes(a.read_bytes())
            online.accept(a,self.local,"chosen")
            online.accept(b,{**self.local,"title":"Wrong replacement"},"automatic")
            self.assertEqual(online.selection(b)["values"]["title"],"A Song")
            online.accept(a,self.local,"keep")
            online.accept(b,{**self.local,"title":"Wrong replacement"},"automatic")
            self.assertEqual(online.selection(b)["mode"],"keep")
            self.assertTrue(online.revision())
    def test_manual_fields_take_priority_over_online_selection(self):
        from song_metadata import read_metadata
        with tempfile.TemporaryDirectory() as tmp,patch.object(online,"STATE",Path(tmp)/"state"):
            audio=Path(tmp)/"track.wav";audio.write_bytes(b'fixture')
            online.accept(audio,self.local,"chosen")
            result=read_metadata(audio,overrides={"artist":"Manual artist"})
            self.assertEqual(result["title"],"A Song");self.assertEqual(result["artist"],"Manual artist")
            self.assertEqual(audio.read_bytes(),b'fixture')
    def test_lookup_error_does_not_save_a_match(self):
        class Audio:
            tags={"title":["A Song"],"artist":["An Artist"],"album":["An Album"],"date":["2001"]}
            class info:length=200
        class Client:
            def search(self,query):raise TimeoutError("offline")
        with tempfile.TemporaryDirectory() as tmp,patch.object(online,"STATE",Path(tmp)/"state"),patch("mutagen.File",return_value=Audio()):
            audio=Path(tmp)/"file.wav";audio.write_bytes(b'fixture')
            with self.assertRaises(TimeoutError):online.lookup(audio,Client())
            self.assertIsNone(online.selection(audio))
    def test_lookup_applies_only_confident_match(self):
        class Audio:
            tags={"title":["A Song"],"artist":["An Artist"],"album":["An Album"],"date":["2001"]}
            class info:length=200
        class Client:
            def search(self,query):return response()
        with tempfile.TemporaryDirectory() as tmp,patch.object(online,"STATE",Path(tmp)/"state"),patch("mutagen.File",return_value=Audio()):
            audio=Path(tmp)/"file.wav";audio.write_bytes(b'fixture')
            self.assertEqual(online.lookup(audio,Client())["status"],"Auto-filled")
            self.assertEqual(online.selection(audio)["mode"],"automatic")
    def test_truncated_search_is_never_auto_accepted(self):
        class Audio:
            tags={"title":["A Song"],"artist":["An Artist"],"album":["An Album"],"date":["2001"]}
            class info:length=200
        class Client:
            def search(self,query):return {**response(),"count":100}
        with tempfile.TemporaryDirectory() as tmp,patch.object(online,"STATE",Path(tmp)/"state"),patch("mutagen.File",return_value=Audio()):
            audio=Path(tmp)/"file.wav";audio.write_bytes(b'fixture')
            self.assertEqual(online.lookup(audio,Client())["status"],"Choose a match")
            self.assertIsNone(online.selection(audio))
