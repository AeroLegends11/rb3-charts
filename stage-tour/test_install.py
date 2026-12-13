from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import install_mod
import settings


class InstallTests(unittest.TestCase):
    def test_existing_loader_and_song_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            game = root / "game"; package = root / "package"
            (game / "BepInEx/core").mkdir(parents=True)
            (game / "StageTour.exe").write_bytes(b"fixture")
            core = game / "BepInEx/core/BepInEx.Unity.IL2CPP.dll"
            core.write_bytes(b"existing loader")
            (package / "runtime").mkdir(parents=True)
            for name in ("StageTourBridge.dll", "synthetic.wav"):
                (package / "runtime" / name).write_bytes(b"new fixture")
            dest = game / "BepInEx/plugins/RB3Bridge"
            dest.mkdir(parents=True)
            (dest / "active-song.json").write_text("existing selection")
            (dest / "StageTourBridge.dll").write_bytes(b"old plugin")
            with patch.object(install_mod, "ROOT", package), patch.object(install_mod, "ensure_closed"), patch.object(install_mod.urllib.request, "urlretrieve") as download:
                install_mod.install(game)
                install_mod.install(game)
                download.assert_not_called()
            self.assertEqual(core.read_bytes(), b"existing loader")
            self.assertEqual((dest / "active-song.json").read_text(), "existing selection")
            self.assertEqual(len(list((dest / "backups").iterdir())), 1)

    def test_partial_loader_rejected_without_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            game = Path(tmp)
            (game / "StageTour.exe").write_bytes(b"fixture")
            (game / "winhttp.dll").write_bytes(b"other loader")
            with patch.object(install_mod, "ensure_closed"), self.assertRaisesRegex(RuntimeError, "partial loader"):
                install_mod.install(game)
            self.assertEqual((game / "winhttp.dll").read_bytes(), b"other loader")

    def test_environment_can_relocate_game(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "StageTour.exe").touch()
            with patch.dict("os.environ", {"STAGE_TOUR_ROOT": tmp}):
                self.assertEqual(settings.game_root(), Path(tmp))
