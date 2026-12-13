import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import mido
import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop,QTimer,QProcess
from import_custom_dialog import ImportCustomDialog


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def wait(self,dialog):
        loop=QEventLoop()
        dialog.process.finished.connect(loop.quit)
        timer=QTimer();timer.setSingleShot(True);timer.timeout.connect(loop.quit);timer.start(30000)
        loop.exec()
        dialog.process.finished.disconnect(loop.quit)
        self.assertEqual(dialog.process.state(),QProcess.ProcessState.NotRunning,"worker timeout")

    def test_empty_selection_and_changed_selection(self):
        dialog=ImportCustomDialog()
        dialog.prepare()
        self.assertIn("Choose",dialog.summary.text())
        dialog.prepared={"folder":"prior"}
        dialog.install_button.setEnabled(True)
        dialog.source.setText("different")
        self.assertIsNone(dialog.prepared)
        self.assertFalse(dialog.install_button.isEnabled())
        dialog.close()

    def test_real_background_prepare_then_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);song=root/"song";song.mkdir()
            midi=mido.MidiFile();tempo=mido.MidiTrack()
            tempo.append(mido.MetaMessage("set_tempo",tempo=500000))
            guitar=mido.MidiTrack([mido.MetaMessage("track_name",name="PART GUITAR"),
                                  mido.Message("note_on",note=96,velocity=100,time=480),
                                  mido.Message("note_off",note=96,time=60)])
            midi.tracks.extend([tempo,guitar]);midi.save(song/"notes.mid")
            sf.write(song/"song.wav",np.ones((16000,2))*.1,8000)
            (song/"song.ini").write_text("[song]\nname=Dialog fixture\nartist=Test\n")
            game=root/"game";game.mkdir();(game/"StageTour.exe").write_bytes(b"fixture")
            plugin=game/"BepInEx/plugins/RB3Bridge";plugin.mkdir(parents=True)
            (plugin/"StageTourBridge.dll").write_bytes(b"fixture")
            with patch.dict(os.environ,{"STAGE_TOUR_ROOT":str(game)}):
                dialog=ImportCustomDialog()
                start=dialog.start
                dialog.start=lambda args,op:start(args+["--output",str(root/"prepared")] if op=="prepare" else args,op)
                dialog.source.setText(str(song));dialog.prepare()
                self.assertFalse(dialog.close_button.isEnabled())
                self.wait(dialog)
                self.assertIsNotNone(dialog.prepared,dialog.summary.text())
                self.assertTrue(dialog.install_button.isEnabled())
                self.assertIn("Dialog fixture",dialog.summary.text())
                dialog.install();self.wait(dialog)
                self.assertIn("Added Dialog fixture",dialog.summary.text())
                self.assertEqual(len(list((plugin/"Songs").glob("*/song.json"))),1)
                dialog.close()


if __name__=="__main__":
    unittest.main()
