"""Launch the existing RB3 Charts app with an optional Stage Tour export action.

Loads the installed app unchanged; all Stage Tour code stays in this companion.
"""
from pathlib import Path
import subprocess
import sys
import time

from settings import rb3_root,settings,CONFIG
from auto_export import atomic_json,report_path,read_json
RB3 = rb3_root()
sys.path.insert(0, str(RB3))
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton,QWidget,QHBoxLayout,QCheckBox,QMessageBox
from PySide6.QtCore import QProcess,QTimer,QCoreApplication,Qt
if QApplication.instance() is None:QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
from rb3charts.gui import Window
from song_metadata import read_metadata,install_generation_hook,FIELDS


class ConnectedWindow(Window):
    def __init__(self):
        install_generation_hook()
        super().__init__()
        self._auto_metadata_values={}
        self.metadata_button=QPushButton("Fill from audio tags")
        self.metadata_form.addRow("",self.metadata_button)
        self.online_metadata_button=QPushButton("Look up folder online…")
        self.metadata_form.addRow("",self.online_metadata_button)
        self.online_metadata_button.clicked.connect(self.lookup_folder_metadata)
        self.metadata_button.clicked.connect(lambda:self.fill_metadata(force=True))
        self.source.textChanged.connect(lambda:QTimer.singleShot(0,self.fill_metadata))
        self.metadata_hint.setText("Audio tags fill song metadata automatically. Folder batches read each song's own tags; typed values override them. Missing tags stay blank.")
        self.setWindowTitle(self.windowTitle() + " · Stage Tour")
        self.stage_tour_button = QPushButton("Send to Stage Tour")
        self.stage_tour_button.setToolTip("Add the selected Original Autochart guitar and audio to your custom-song library. Earlier exports stay available. Restart Stage Tour after export.")
        self.bridge_bar=QWidget();self.bridge_layout=QHBoxLayout(self.bridge_bar)
        layout=self.bridge_layout;layout.setContentsMargins(4,0,4,0)
        self.auto_send=QCheckBox("Auto → Stage Tour")
        self.skip_open=QCheckBox("Skip open notes")
        prefs=settings()
        self.auto_since=prefs.get("auto_export_since",time.time())
        self.auto_send.setChecked(prefs.get("auto_export",True))
        self.skip_open.setChecked(prefs.get("auto_skip_open",False))
        self.folder_button=QPushButton("Send folder")
        self.export_status_button=QPushButton("Export status")
        for widget in (self.auto_send,self.skip_open,self.folder_button,self.stage_tour_button,self.export_status_button):layout.addWidget(widget)
        self.bridge_menu=self.menuBar()
        self.catalog_action=self.bridge_menu.addAction("Find songs…",self.open_catalog)
        self.custom_import_action=self.bridge_menu.addAction("Import custom chart…",self.import_custom_chart)
        self.bridge_menu.setCornerWidget(self.bridge_bar)
        self.stage_tour_button.clicked.connect(self.send_to_stage_tour)
        self.folder_button.clicked.connect(self.send_folder)
        self.export_status_button.clicked.connect(self.show_export_status)
        self.auto_send.toggled.connect(self.save_auto_preferences)
        self.skip_open.toggled.connect(self.save_auto_preferences)
        self.auto_process=QProcess(self)
        self.auto_process.finished.connect(self.auto_finished)
        self.auto_timer=QTimer(self);self.auto_timer.setInterval(15000)
        self.auto_timer.timeout.connect(self.auto_tick);self.auto_timer.start()
        QTimer.singleShot(1500,self.auto_tick)

    def open_catalog(self):
        from catalog_dialog import CatalogDialog
        CatalogDialog(self).exec()

    def import_custom_chart(self):
        from import_custom_dialog import ImportCustomDialog
        dialog=ImportCustomDialog(self)
        dialog.exec()

    def fill_metadata(self,force=False):
        source=Path(self.source.text())
        batch=source.is_dir() or bool(self.album_sources)
        metadata=read_metadata(source) if source.is_file() and not batch else {field:"" for field in FIELDS}
        for field in FIELDS:
            widget=getattr(self,field);current=widget.text()
            if force or not current or current==self._auto_metadata_values.get(field):
                widget.setText(metadata[field]);self._auto_metadata_values[field]=metadata[field]
        self.metadata_hint.setText("Folder batch: each song uses its own tags. Values typed here override that field for every song." if batch else "Filled from audio tags where available. You can edit these values; missing tags stay blank.")

    def lookup_folder_metadata(self):
        from online_metadata import audio_files
        from metadata_dialog import MetadataDialog
        worker=getattr(self,"worker",None)
        if worker and worker.isRunning():
            QMessageBox.information(self,"Generation in progress","Finish or stop generation before applying online metadata, so each batch uses a consistent set of values.");return
        folder=QFileDialog.getExistingDirectory(self,"Choose music folder to look up online",self.source.text() if Path(self.source.text()).is_dir() else str(RB3/"input"))
        if not folder:return
        paths=audio_files(folder)
        if not paths:QMessageBox.information(self,"No audio files","No supported audio files were found in that folder.");return
        self.lookup_busy=True
        try:
            dialog=MetadataDialog(paths,self);dialog.exec()
        finally:self.lookup_busy=False
        self.fill_metadata()

    def save_auto_preferences(self,*args):
        prefs=settings()
        prefs.update(auto_export=self.auto_send.isChecked(),auto_skip_open=self.skip_open.isChecked(),auto_export_since=self.auto_since)
        atomic_json(CONFIG,prefs)

    def auto_tick(self):
        if getattr(self,"lookup_busy",False) or not self.auto_send.isChecked() or self.auto_process.state()!=QProcess.ProcessState.NotRunning:return
        self.save_auto_preferences()
        self.auto_process.start(sys.executable,[str(Path(__file__).with_name("auto_export.py")),"--root",str(RB3/"output"),"--since",str(self.auto_since),"--open-notes","skip" if self.skip_open.isChecked() else "reject"])

    def auto_finished(self,code,*args):
        report=read_json(report_path(RB3/"output")) or {}
        if code==0:
            text=f"Stage Tour auto-export: {report.get('exported',0)} added, {report.get('pending',0)} pending. Restart Stage Tour to refresh its library."
        else:
            detail=bytes(self.auto_process.readAllStandardOutput()).decode(errors="replace").strip()
            text="Stage Tour auto-export: "+(detail or "waiting for the other exporter; will retry")
        self.statusBar().showMessage(text)
        self.auto_send.setToolTip(text+"\nReport: "+str(report_path(RB3/"output")))

    def send_folder(self):
        folder=QFileDialog.getExistingDirectory(self,"Choose an RB3 completed-output folder or album",str(RB3/"output"))
        if folder:
            subprocess.Popen([sys.executable,str(Path(__file__).with_name("auto_export.py")),"--root",folder,"--open-notes","skip" if self.skip_open.isChecked() else "reject","--gui"],creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))

    def show_export_status(self):
        records={}
        for path in sorted(Path(__file__).with_name("auto-export-state").glob("*.json"),key=lambda p:p.stat().st_mtime):
            records.update((read_json(path) or {}).get("songs",{}))
        exported=sum(r.get("status")=="exported" for r in records.values())
        pending=[r for r in records.values() if r.get("status")!="exported"]
        message=f"{exported} completed reviews exported; {len(pending)} pending.\nRestart Stage Tour to refresh the song library."
        if pending:message+="\n\nPending:\n"+"\n".join(r['title']+": "+r.get('reason','Needs review') for r in pending)
        QMessageBox.information(self,"Stage Tour export status",message)

    def send_to_stage_tour(self):
        run = getattr(self, "last_folder", None)
        if not run or not (Path(run) / "expert-events.json").is_file():
            run = QFileDialog.getExistingDirectory(self, "Choose a completed Autochart song folder", str(RB3 / "output"))
        if run:
            subprocess.Popen([sys.executable, str(Path(__file__).with_name("export_song.py")), "--gui", "--run", str(run)],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


if __name__ == "__main__":
    from music_app import main
    raise SystemExit(main(start_generator=True,review=sys.argv[1] if len(sys.argv)>1 and not sys.argv[1].startswith('--') else None))
