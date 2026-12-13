"""Preview and install authored customs using a separate, responsive worker process."""
from pathlib import Path
import json
import sys
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QLineEdit,
                              QPushButton,QFileDialog,QPlainTextEdit,QCheckBox)
from settings import settings


class ImportCustomDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle("Import custom chart to Stage Tour")
        self.resize(780,580)
        self.prepared=None
        self.buffer=""
        self.operation=""
        layout=QVBoxLayout(self)
        intro=QLabel("Import an authored Expert guitar chart with its matching audio.\n"
                     "Supports single-song Rock Band CON/LIVE packages and Clone Hero folders, ZIP, RAR and 7z archives.\n"
                     "Stage Tour playback uses Arcade 5-Lane / Expert.")
        intro.setWordWrap(True);layout.addWidget(intro)
        row=QHBoxLayout();self.source=QLineEdit();self.source.setPlaceholderText("Choose a package, song.ini, notes.mid, notes.chart, or folder")
        row.addWidget(self.source)
        self.file_button=QPushButton("Choose file…");self.folder_button=QPushButton("Choose folder…")
        row.addWidget(self.file_button);row.addWidget(self.folder_button);layout.addLayout(row)
        self.file_button.clicked.connect(self.choose_file);self.folder_button.clicked.connect(self.choose_folder)
        self.source.textChanged.connect(self.source_changed)
        self.prepare_button=QPushButton("Read chart and prepare audio")
        self.prepare_button.clicked.connect(self.prepare);layout.addWidget(self.prepare_button)
        self.summary=QLabel("Original files stay intact. Preparation does not add the song to the game.")
        self.summary.setWordWrap(True);layout.addWidget(self.summary)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);layout.addWidget(self.log)
        self.skip=QCheckBox("Skip open notes that Arcade 5-Lane cannot play")
        self.skip.setChecked(settings().get("auto_skip_open",False));layout.addWidget(self.skip)
        limits=QLabel("Current limits: Expert guitar only; other menu difficulties repeat Expert. "
                     "Arcade uses button hits and generated power phrases. Original parts and markers remain saved.")
        limits.setWordWrap(True);layout.addWidget(limits)
        buttons=QHBoxLayout()
        self.install_button=QPushButton("Add to Stage Tour");self.install_button.setEnabled(False)
        self.install_button.clicked.connect(self.install)
        self.close_button=QPushButton("Close");self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.install_button);buttons.addStretch();buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        self.process=QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.worker_finished)
        self.process.errorOccurred.connect(self.process_error)

    def source_changed(self,*args):
        self.prepared=None
        self.install_button.setEnabled(False)

    def choose_file(self):
        path,_=QFileDialog.getOpenFileName(self,"Choose custom chart/package",str(Path.home()/"Downloads"),"All files (*)")
        if path:self.source.setText(path)

    def choose_folder(self):
        path=QFileDialog.getExistingDirectory(self,"Choose Clone Hero song folder",str(Path.home()/"Downloads"))
        if path:self.source.setText(path)

    def busy(self,value):
        for widget in (self.source,self.file_button,self.folder_button,self.prepare_button,self.skip,self.close_button):
            widget.setEnabled(not value)
        self.install_button.setEnabled(not value and self.prepared is not None)

    def start(self,args,operation):
        self.operation=operation;self.buffer=""
        self.busy(True)
        self.process.start(sys.executable,["-X","utf8",str(Path(__file__).with_name("import_custom.py")),*args])

    def prepare(self):
        if not self.source.text().strip():
            self.summary.setText("Choose a custom chart/package first.");return
        self.prepared=None
        self.summary.setText("Reading authored notes and preparing audio…")
        self.log.clear()
        self.start([self.source.text().strip()],"prepare")

    def install(self):
        if self.prepared:
            self.summary.setText("Verifying prepared files and adding the song…")
            self.start(["--prepared",self.prepared["folder"],"--install","--open-notes","skip" if self.skip.isChecked() else "reject"],"install")

    def read_output(self):
        text=bytes(self.process.readAllStandardOutput()).decode("utf-8",errors="replace")
        self.buffer+=text
        for line in text.splitlines():
            if not line.startswith("RESULT_JSON:"):self.log.appendPlainText(line)

    def worker_finished(self,code,*args):
        self.read_output()
        results=[line[len("RESULT_JSON:"):] for line in self.buffer.splitlines() if line.startswith("RESULT_JSON:")]
        if code==0 and results:
            try:self.prepared=json.loads(results[-1])
            except ValueError:self.prepared=None
            if self.prepared:
                data=self.prepared
                if self.operation=="install":
                    self.summary.setText(f"Added {data['title']} to Stage Tour. Restart the game, then choose [RB3] in Quickplay → Arcade 5-Lane / Expert.")
                else:
                    self.summary.setText(f"{data['title']} — {data['artist']}\nCharter: {data.get('charter') or 'Not supplied'}\n"
                                         f"{data['events']} authored attacks; {data['open_events']} open notes; {data['duration']:.1f} seconds.\n"
                                         f"Audio gain: {data['audio_gain']:.3f}. Saved at: {data['folder']}")
        else:
            errors=[line[len("IMPORT_ERROR:"):] for line in self.buffer.splitlines() if line.startswith("IMPORT_ERROR:")]
            self.summary.setText("Import needs attention: "+(errors[-1] if errors else "The conversion process failed. See details below."))
        self.busy(False)

    def process_error(self,error):
        if error==QProcess.ProcessError.FailedToStart:
            self.summary.setText("The import worker could not start.")
            self.busy(False)

    def closeEvent(self,event):
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            self.summary.setText("Please wait for the current conversion to finish before closing.")
            event.ignore()
        else:event.accept()
