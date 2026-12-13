"""Exercise real GUI construction and dispatch without starting inference."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_gui_defaults_and_optional_backend_dispatch():
    if importlib.util.find_spec("PySide6") is None:
        pytest.skip("Optional desktop GUI dependency is not installed")
    script = '''
from PySide6.QtWidgets import QApplication
from rb3charts import gui
from pathlib import Path
from tempfile import TemporaryDirectory
app = QApplication([])
gui.Worker.start = lambda self: None
temporary = TemporaryDirectory()
source = Path(temporary.name)/"synthetic.mp3"
source.write_bytes(b"no inference needed")
for selection, expected in ((0, "fretformer"), (1, "generate")):
    window = gui.Window()
    assert window.workflow.currentIndex() == 0
    assert window.guitar_generator.currentIndex() == 1
    assert not window.compile.isChecked()
    window.source.setText(str(source))
    window.workflow.setCurrentIndex(selection)
    window.start()
    assert window.worker is not None
    assert window.worker.mode == expected
    if selection:
        assert window.worker.payload.guitar_generator == "fretformer2"
        assert window.worker.payload.compile is False
        assert window.worker.payload.instruments == ("guitar", "bass", "drums")
    else:
        assert window.worker.payload.seed == 17
        assert window.worker.payload.preset == "standard"
        assert window.worker.payload.instruments == ("guitar", "bass", "drums")
        assert window.instruments["bass"].isEnabled()
        assert window.instruments["drums"].isEnabled()
        assert not window.instruments["guitar"].isEnabled()
    window.close()
window=gui.Window()
window.source.setText(temporary.name)
window.batch.setChecked(True)
window.start()
assert window.worker.mode=='fretformer_album'
assert window.worker.payload.source==Path(temporary.name)
window.album_sources=(source,source)
window.source.setText(str(source))
window.start()
assert window.worker.mode=='fretformer_album'
window.source.textEdited.emit(str(source))
assert not window.album_sources
window.finished({'status':'autochart_album_complete','folder':temporary.name,'review':str(Path(temporary.name)/'review.html'),'completed':1,'failed':0,'incomplete':0,'songs':[{'title':'fixture','status':'autochart_song_review'}]})
assert window.review.isEnabled() and not window.package.isEnabled()
assert window.review.text()=='Open album reviews'
window.close()
'''
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
