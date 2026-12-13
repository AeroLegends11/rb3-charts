from pathlib import Path
import sys
import traceback
import threading
import json
from datetime import datetime
from PySide6.QtCore import Qt, QThread, Signal, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QFontDatabase, QGuiApplication, QIcon, QPalette
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QBoxLayout, QLabel, QPushButton, QLineEdit, QFileDialog, QFormLayout, QComboBox, QCheckBox, QPlainTextEdit, QProgressBar, QGroupBox, QMessageBox, QScrollArea, QDialog, QDialogButtonBox, QTabWidget, QTextBrowser
from .model import Options
from . import feedback
from . import __version__

ROOT=Path(__file__).resolve().parents[1]

BACKGROUND="#101722"
SURFACE="#192434"
TEXT="#f1f5fb"
MUTED="#bac8dc"
ACCENT="#75e2c0"

STYLE = """
QMainWindow, QDialog, QScrollArea, QWidget#canvas { background: #101722; }
QWidget { color: #f1f5fb; }
QScrollArea { border: none; }
QLabel#heading { font-size: 30pt; font-weight: 700; color: #f1f5fb; }
QLabel#subtitle { font-size: 13pt; color: #bac8dc; }
QLabel#build_info, QLabel#hint { color: #bac8dc; }
QLabel#build_info { font-size: 10pt; }
QLabel#status { font-weight: 600; }
QGroupBox {
    background: #192434; border: 1px solid #3c506a; border-radius: 12px;
    margin-top: 14px; padding: 22px 16px 16px; font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 16px; padding: 0 6px; color: #75e2c0;
}
QLineEdit, QComboBox, QPlainTextEdit, QTextBrowser {
    background: #101b2a; color: #f1f5fb; border: 1px solid #516782;
    border-radius: 8px; padding: 9px 12px; selection-background-color: #75e2c0;
    selection-color: #101722;
}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus { border: 2px solid #75e2c0; }
QComboBox { padding-right: 28px; }
QComboBox QAbstractItemView {
    background: #192434; color: #f1f5fb; border: 1px solid #75e2c0;
    selection-background-color: #304b64; selection-color: #ffffff;
}
QPushButton {
    background: #2b4058; color: #f1f5fb; border: 1px solid #627b98;
    border-radius: 8px; padding: 10px 16px; font-weight: 600;
}
QPushButton:hover { background: #395775; border-color: #75e2c0; }
QPushButton:pressed { background: #1d3047; }
QPushButton:focus { border: 2px solid #75e2c0; }
QPushButton:disabled {
    background: #202d3e; color: #a7b6ca; border-color: #45566e;
}
QPushButton#primary {
    background: #75e2c0; color: #10241e; border-color: #75e2c0;
    font-size: 13pt; padding: 14px;
}
QPushButton#primary:hover { background: #9aeed4; }
QPushButton#primary:pressed { background: #55c9a6; }
QPushButton#primary:disabled { background: #334d49; color: #c2d3cf; }
QPushButton#primary:focus { border: 2px solid #ffffff; }
QCheckBox { spacing: 9px; }
QCheckBox::indicator, QGroupBox::indicator {
    width: 18px; height: 18px; border: 1px solid #8095b0;
    border-radius: 4px; background: #101b2a;
}
QCheckBox::indicator:checked, QGroupBox::indicator:checked {
    background: #75e2c0; border-color: #75e2c0; image: url("__CHECK_ICON__");
}
QCheckBox::indicator:checked:disabled { background: #69887f; }
QCheckBox:focus { color: #75e2c0; }
QProgressBar {
    background: #101b2a; border: 1px solid #516782; border-radius: 5px;
    min-height: 8px; max-height: 8px;
}
QProgressBar::chunk { background: #75e2c0; border-radius: 4px; }
QToolTip { background: #24364c; color: #f1f5fb; border: 1px solid #75e2c0; }
QTabWidget::pane { border: 1px solid #516782; }
QTabBar::tab { background: #192434; color: #bac8dc; padding: 10px 16px; }
QTabBar::tab:selected { background: #2b4058; color: #f1f5fb; }
"""

class Worker(QThread):
    message=Signal(str)
    result=Signal(object)
    failed=Signal(str)
    def __init__(self,payload,mode):
        super().__init__()
        self.payload,self.mode=payload,mode
        self.cancel_event=threading.Event()
    def run(self):
        try:
            if self.mode in ("fretformer","fretformer_album"):
                from .autochart_song import generate_autochart_song,generate_autochart_album
                action=generate_autochart_album if self.mode=="fretformer_album" else generate_autochart_song
                self.result.emit(action(self.payload,self.message.emit,self.cancel_event))
                return
            from .pipeline import generate,batch,package_existing
            action={"generate":generate,"batch":batch,"package":package_existing}[self.mode]
            self.result.emit(action(self.payload,self.message.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.album_sources=()
        # Explicit font registration also supports Qt's headless/offscreen renderer.
        for font in ("segoeui.ttf","segoeuib.ttf"):
            path=Path("C:/Windows/Fonts")/font
            if path.exists():QFontDatabase.addApplicationFont(str(path))
        self.setWindowTitle(f"RB3 Charts • Autochart Guitar + Band • Refreshed UI • v{__version__}")
        icon=ROOT/"assets"/"rb3-chart-maker.ico"
        if icon.exists():self.setWindowIcon(QIcon(str(icon)))
        self.setFont(QFont("Segoe UI",11))
        palette=self.palette()
        for role,color in (
            (QPalette.ColorRole.Window,BACKGROUND),
            (QPalette.ColorRole.WindowText,TEXT),
            (QPalette.ColorRole.Base,BACKGROUND),
            (QPalette.ColorRole.AlternateBase,SURFACE),
            (QPalette.ColorRole.Text,TEXT),
            (QPalette.ColorRole.Button,SURFACE),
            (QPalette.ColorRole.ButtonText,TEXT),
            (QPalette.ColorRole.PlaceholderText,MUTED),
            (QPalette.ColorRole.Highlight,ACCENT),
            (QPalette.ColorRole.HighlightedText,BACKGROUND),
        ):
            palette.setColor(role,QColor(color))
        self.setPalette(palette)
        self.resize(1100,960)
        self.setAcceptDrops(True)
        self.worker=None
        self.last_folder=None
        self.last_result=None
        self.review_path=None
        central=QWidget()
        central.setObjectName("canvas")
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(central)
        self.setCentralWidget(scroll)
        layout=QVBoxLayout(central)
        layout.setContentsMargins(28,24,28,24)
        layout.setSpacing(16)
        header=QVBoxLayout()
        header.setSpacing(4)
        heading=QLabel("RB3 CHARTS")
        heading.setObjectName("heading")
        heading_row=QHBoxLayout()
        heading_row.addWidget(heading,1)
        self.help=QPushButton("Getting started")
        self.help.setToolTip("Open the offline beginner guide and Xbox packaging information.")
        self.help.clicked.connect(self.open_help)
        heading_row.addWidget(self.help)
        header.addLayout(heading_row)
        build_info=QLabel(f"v{__version__} · Launched {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        build_info.setObjectName("build_info")
        subtitle=QLabel(
            "Autochart makes the guitar chart. Listen, try a few songs, "
            "and mark any spots you want to change.")
        subtitle.setWordWrap(True)
        subtitle.setObjectName("subtitle")
        header.addWidget(subtitle)
        header.addWidget(build_info)
        layout.addLayout(header)
        self.setup_panels=QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.setup_panels.setSpacing(16)
        layout.addLayout(self.setup_panels)
        source_group=QGroupBox("01  /  Choose your music")
        source_layout=QVBoxLayout(source_group)
        source_layout.setSpacing(12)
        self.source=QLineEdit()
        self.source.setPlaceholderText("Drop an audio file here, or select a song…")
        row=QHBoxLayout()
        row.addWidget(self.source)
        source_layout.addLayout(row)
        row=QHBoxLayout()
        select=QPushButton("Select song")
        select.clicked.connect(self.select_song)
        row.addWidget(select)
        batch_button=QPushButton("Select folder")
        self.folder_button=batch_button
        batch_button.clicked.connect(self.select_folder)
        row.addWidget(batch_button)
        source_layout.addLayout(row)
        self.batch=QCheckBox("Album queue: one separate chart per audio file (includes subfolders)")
        source_layout.addWidget(self.batch)
        self.queue_label=QLabel("Drop an album folder, or select several songs.")
        self.queue_label.setWordWrap(True)
        source_layout.addWidget(self.queue_label)
        self.source.textEdited.connect(self.clear_album_selection)
        source_hint=QLabel(
            "Choose a music file saved on your computer, such as MP3, WAV or FLAC. "
            "Streaming links are not supported. Your music stays on this computer.")
        source_hint.setWordWrap(True)
        source_hint.setObjectName("hint")
        source_layout.addWidget(source_hint)
        metadata_hint=QLabel(
            "Optional song details for display in the game. Add the title, artist, "
            "album and year for a more polished song listing; they are not required "
            "to generate a chart.")
        metadata_hint.setWordWrap(True)
        self.metadata_hint=metadata_hint
        metadata_hint.setObjectName("hint")
        source_layout.addWidget(metadata_hint)
        fields=QFormLayout()
        self.metadata_form=fields
        fields.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        fields.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        fields.setVerticalSpacing(12)
        fields.setHorizontalSpacing(20)
        self.title=QLineEdit()
        self.artist=QLineEdit()
        self.album=QLineEdit()
        self.year=QLineEdit()
        for label,field in [("Song title",self.title),("Artist",self.artist),("Album",self.album),("Year",self.year)]:
            field.setPlaceholderText(label+" (optional)")
            fields.addRow(label,field)
        source_layout.addLayout(fields)
        self.setup_panels.addWidget(source_group,1)
        instrument_group=QGroupBox("02  /  Chart setup")
        setup_layout=QVBoxLayout(instrument_group)
        setup_layout.setSpacing(12)
        self.workflow=QComboBox()
        self.workflow.addItems(["Autochart Guitar — original choices", "RB3 draft — compatibility adaptations"])
        setup_layout.addWidget(self.workflow)
        setup_hint=QLabel("Autochart makes every Expert guitar choice. Our guitar authoring and cleanup rules are bypassed.")
        setup_hint.setWordWrap(True)
        self.workflow_hint=setup_hint
        setup_hint.setObjectName("hint")
        setup_layout.addWidget(setup_hint)
        self.band_setup=QWidget()
        band_layout=QVBoxLayout(self.band_setup)
        band_layout.setContentsMargins(0,0,0,0)
        setup_layout.addWidget(self.band_setup)
        profile_row=QFormLayout()
        profile_row.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.profile=QComboBox()
        self.profile.addItems(["Auto — detect instruments and musical roles","Band — guitar and bass instruments","Electronic — lead synth on Guitar, low synth/pulses on Bass"])
        profile_row.addRow("Charting style",self.profile)
        self.profile.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.profile.setMinimumContentsLength(24)
        self.profile.setToolTip(self.profile.currentText())
        self.profile.currentTextChanged.connect(self.profile.setToolTip)
        band_layout.addLayout(profile_row)
        instruments=QHBoxLayout()
        self.instruments={}
        for name in ("Guitar","Bass","Drums","Keys"):
            box=QCheckBox(name if name!="Keys" else "Keys (experimental)")
            box.setChecked(name!="Keys")
            self.instruments[name.lower()]=box
            instruments.addWidget(box)
        band_layout.addLayout(instruments)
        difficulties=QLabel("Expert, Hard, Medium and Easy are included for every selected instrument.")
        difficulties.setWordWrap(True)
        difficulties.setObjectName("hint")
        self.difficulties=difficulties
        setup_layout.addWidget(difficulties)
        self.setup_panels.addWidget(instrument_group,1)
        advanced=QGroupBox("Advanced settings (optional)")
        advanced.setCheckable(True)
        advanced.setChecked(False)
        advanced_body=QWidget()
        advanced_layout=QVBoxLayout(advanced)
        advanced_hint=QLabel("Leave these unchanged unless you know you need them.")
        advanced_hint.setWordWrap(True)
        advanced_hint.setObjectName("hint")
        advanced_layout.addWidget(advanced_hint)
        advanced_layout.addWidget(advanced_body)
        form=QFormLayout(advanced_body)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setVerticalSpacing(12)
        advanced.toggled.connect(advanced_body.setVisible)
        advanced_body.setVisible(False)
        self.quality=QComboBox()
        self.quality.addItems(["Precision — two separation models, slower","Balanced — one separation model"])
        self.quality.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.quality.setMinimumContentsLength(24)
        self.quality.setToolTip(self.quality.currentText())
        self.quality.currentTextChanged.connect(self.quality.setToolTip)
        form.addRow("Quality",self.quality)
        self.device=QComboBox()
        self.device.addItems(["Automatic GPU / CPU","NVIDIA GPU","CPU"])
        self.device.setToolTip("Auto chooses an available graphics processor or uses the CPU. CPU analysis can take longer.")
        form.addRow("Compute",self.device)
        self.bpm=QLineEdit()
        self.bpm.setPlaceholderText("Automatic variable tempo; enter BPM only if known")
        self.bpm.setToolTip("BPM means beats per minute. Leave blank for automatic timing.")
        form.addRow("BPM override",self.bpm)
        self.first=QLineEdit("0")
        form.addRow("First beat (seconds; manual BPM)",self.first)
        self.stems=QLineEdit()
        self.stems.setPlaceholderText("Optional folder with aligned guitar.wav, bass.wav, drums.wav")
        self.stems.setToolTip("Stems are separate instrument recordings. They must share the original song's start time and length.")
        form.addRow("Existing stems",self.stems)
        guitar_row=QHBoxLayout()
        self.guitar_audio=QLineEdit()
        self.guitar_audio.setPlaceholderText("Optional full-length aligned Guitar source (single song)")
        guitar_row.addWidget(self.guitar_audio)
        guitar_select=QPushButton("Select")
        guitar_select.clicked.connect(self.select_guitar_audio)
        guitar_row.addWidget(guitar_select)
        form.addRow("Assisted Guitar",guitar_row)
        self.guitar_channel=QComboBox()
        self.guitar_channel.addItems(["Full source (normal mono mix)","Left channel only","Right channel only"])
        self.guitar_channel.setToolTip(
            "Explicit source selection, not automatic lead/rhythm separation. "
            "Uses the supplied Guitar file, or the existing/separated guitar stem."
        )
        form.addRow("Guitar source channel",self.guitar_channel)
        self.guitar_generator=QComboBox()
        self.guitar_generator.addItems(["Legacy project guitar rules", "Autochart with RB3 compatibility adaptations"])
        self.guitar_generator.setToolTip(
            "Uses the Autochart installation, models, seed and sampling settings below. "
            "Generation stops, naming the events, if RB3 cannot represent them without losing decisions."
        )
        form.addRow("Guitar generator",self.guitar_generator)
        self.compile=QCheckBox("Compile immediately (skip the review-first workflow)")
        self.compile.setChecked(False)
        form.addRow(self.compile)
        self.guitar_generator.setCurrentIndex(1)
        from .fretformer import default_installation, default_models
        self.fretformer_install=QLineEdit(str(default_installation()))
        self.fretformer_models=QLineEdit(str(default_models()))
        self.fretformer_baseline=QLineEdit()
        self.fretformer_baseline.setPlaceholderText("Optional existing RB3 draft for A/B comparison")
        form.addRow("Autochart installation",self.fretformer_install)
        form.addRow("Autochart models",self.fretformer_models)
        form.addRow("Compare with draft",self.fretformer_baseline)
        self.fretformer_seed=QLineEdit("17")
        self.fretformer_preset=QComboBox()
        self.fretformer_preset.addItems(["Standard","Tight"])
        sampling=QFormLayout()
        sampling.addRow("Autochart sampling",self.fretformer_preset)
        sampling.addRow("Seed",self.fretformer_seed)
        setup_layout.addLayout(sampling)
        setup_layout.addWidget(advanced)
        note=QLabel("Precision preserves note timing. Trained drum and pitch models still need listening review.\nPro Drums and keys are experimental. Vocals are not available in this version.")
        note.setWordWrap(True)
        self.band_note=note
        note.setObjectName("hint")
        setup_layout.addWidget(note)
        review_group=QGroupBox("03  /  Generate and review")
        review_layout=QVBoxLayout(review_group)
        review_layout.setSpacing(12)
        layout.addWidget(review_group)
        review_hint=QLabel(
            "Generate the original Autochart Expert chart, then listen and review. "
            "Use Report a problem to save the time and details of a spot to correct.")
        review_hint.setWordWrap(True)
        review_hint.setObjectName("hint")
        review_layout.addWidget(review_hint)
        self.generate=QPushButton("Generate visual review")
        self.generate.setObjectName("primary")
        self.generate.clicked.connect(self.start)
        review_layout.addWidget(self.generate)
        self.fretformer_generate=self.generate
        self.fretformer_cancel=QPushButton("Cancel generation")
        self.fretformer_cancel.setEnabled(False)
        self.fretformer_cancel.clicked.connect(self.cancel_fretformer)
        review_layout.addWidget(self.fretformer_cancel)
        self.progress=QProgressBar()
        self.progress.setRange(0,1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        review_layout.addWidget(self.progress)
        self.status=QLabel("Ready · Drop in a song to begin")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        review_layout.addWidget(self.status)
        self.log=QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1500)
        self.log.setPlaceholderText("Analysis progress and review notes will appear here.")
        self.log.setMinimumHeight(100)
        self.log.setMaximumHeight(120)
        review_layout.addWidget(self.log,1)
        row=QHBoxLayout()
        self.review=QPushButton("Listen and review chart")
        self.review.setEnabled(False)
        self.review.clicked.connect(self.open_review)
        self.review.setToolTip("Check timing, repeated riffs, extra notes and missing notes against the music.")
        row.addWidget(self.review)
        self.package=QPushButton("Package reviewed chart for Xbox")
        self.package.setEnabled(False)
        self.package.clicked.connect(self.package_reviewed)
        self.package.setToolTip(
            "Builds an Xbox 360 game package from the existing draft without analyzing "
            "the song again. Does not transfer it to your console.")
        row.addWidget(self.package)
        review_layout.addLayout(row)
        next_steps=QLabel(
            "Listen for notes that match the music, consistent riffs and quiet sections "
            "without extra notes. Packaging reuses this draft; it does not transfer "
            "the song to your console.")
        next_steps.setWordWrap(True)
        next_steps.setObjectName("hint")
        review_layout.addWidget(next_steps)
        row=QHBoxLayout()
        self.open_output=QPushButton("Open output folder")
        self.open_output.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_folder or ROOT/"output"))))
        row.addWidget(self.open_output)
        self.open_saved=QPushButton("Open saved review")
        self.open_saved.clicked.connect(self.open_saved_review)
        row.addWidget(self.open_saved)
        self.share=QPushButton("Export for ChatGPT")
        self.share.clicked.connect(self.export_for_chatgpt)
        self.share.setToolTip("Saves a text file for you to review and share manually. Nothing is uploaded automatically.")
        row.addWidget(self.share)
        self.report=QPushButton("Report a problem")
        self.report.setToolTip(
            "Tell the project what sounded wrong or what was confusing. Reports are saved "
            "on this computer and grouped into an improvement list; nothing is uploaded "
            "unless you choose to open a GitHub issue.")
        self.report.clicked.connect(self.open_feedback)
        row.addWidget(self.report)
        review_layout.addLayout(row)
        layout.addStretch()
        self.setStyleSheet(STYLE.replace("__CHECK_ICON__",(ROOT/"assets"/"check.svg").as_posix()))
        self.workflow.currentIndexChanged.connect(self.update_workflow)
        self.update_workflow()
        for field in (*self.findChildren(QLineEdit),self.log):
            field_palette=field.palette()
            field_palette.setColor(QPalette.ColorRole.PlaceholderText,QColor(MUTED))
            field.setPalette(field_palette)

    def update_workflow(self):
        original=self.workflow.currentIndex()==0
        self.band_setup.setVisible(True)
        self.band_note.setVisible(not original)
        self.folder_button.setVisible(True)
        self.batch.setVisible(True)
        self.batch.setText("Album queue: one separate chart per audio file (includes subfolders)" if original else "Process every audio file directly in the selected folder")
        for field in (self.album,self.year):
            field.setVisible(True)
            self.metadata_form.labelForField(field).setVisible(True)
        self.metadata_hint.setText("Optional metadata. Album queues use filenames as titles; artist, album and year are shared." if original
                                   else "Optional title, artist, album and year for the game listing.")
        self.workflow_hint.setText(
            "Autochart makes the original Expert guitar. Bass, drums and keys use our existing engines in the same song session."
            if original else "Create a multi-instrument RB3 draft. Guitar export may adapt or block Autochart decisions.")
        self.generate.setText("Generate selected parts" if original else "Generate RB3 review draft")
        self.difficulties.setText(
            "Original Autochart Expert guitar, plus all four difficulties for the other selected instruments. Review together before RB3 packaging."
            if original else "Expert, Hard, Medium and Easy. Guitar may require RB3 compatibility changes.")
        for control in (self.compile,self.guitar_audio,self.guitar_channel,self.guitar_generator):
            control.setEnabled(not original)
        if original:
            self.instruments["guitar"].setChecked(True)
        self.instruments["guitar"].setEnabled(not original)
        self.quality.setToolTip("Separation quality for bass, drums and keys; Autochart handles its own Guitar analysis.")
        self.fretformer_baseline.setEnabled(original)

    def open_saved_review(self):
        folder=QFileDialog.getExistingDirectory(self,"Open a completed chart folder",str(ROOT/"output"))
        if folder:
            self.load_saved_review(folder)

    def load_saved_review(self,folder):
        if self.worker and self.worker.isRunning():
            return
        try:
            folder=Path(folder).resolve()
            result=json.loads((folder/"result.json").read_text(encoding="utf-8"))
            path=Path(result["review"]).resolve()
            if not path.is_relative_to(folder) or not path.is_file():
                raise ValueError("The saved review is missing or outside its chart folder.")
            if result["status"] not in ("fretformer_review","fretformer_incomplete_review",
                                        "autochart_song_review","autochart_song_incomplete",
                                        "autochart_album_complete","autochart_album_cancelled",
                                        "draft_ready","compile_failed","compiled_needs_playtest"):
                raise ValueError("Choose a completed review folder.")
            self.finished({**result,"folder":str(folder),"review":str(path)})
            if result.get("title"):
                self.status.setText(self.status.text()+" · "+result["title"])
        except (OSError,ValueError,KeyError,TypeError) as exc:
            QMessageBox.warning(self,"Could not open review",str(exc))

    def resizeEvent(self,event):
        self.setup_panels.setDirection(
            QBoxLayout.Direction.TopToBottom if event.size().width()<1000
            else QBoxLayout.Direction.LeftToRight)
        super().resizeEvent(event)

    def open_help(self):
        guides=[]
        try:
            for title,filename in (
                ("Getting started","GETTING_STARTED.md"),
                ("Playing on Xbox 360","PLAYING_ON_XBOX.md"),
            ):
                guides.append((title,(ROOT/"docs"/filename).read_text(encoding="utf-8")))
        except OSError as exc:
            QMessageBox.warning(self,"Help unavailable",f"Could not open the local guide:\n{exc}")
            return
        dialog=QDialog(self)
        dialog.setWindowTitle("RB3 Charts · Help")
        dialog.resize(720,640)
        layout=QVBoxLayout(dialog)
        tabs=QTabWidget()
        for title,text in guides:
            browser=QTextBrowser()
            browser.setOpenLinks(False)
            browser.setMarkdown(text)
            tabs.addTab(browser,title)
        layout.addWidget(tabs)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()
        dialog.deleteLater()

    def open_feedback(self):
        dialog=FeedbackDialog(self,self.last_folder if self.last_result else None)
        dialog.exec()
        dialog.deleteLater()

    def export_for_chatgpt(self):
        from .sharing import export_chatgpt
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self,"Export for ChatGPT","Wait until generation or packaging finishes.")
            return
        answer=QMessageBox.question(
            self,"Include chart diagnostics?",
            "The export includes project code and development progress. Include a chart run too?\n"
            "Only text diagnostics are included, not audio or MIDI. Nothing is uploaded automatically.")
        run=None
        if answer==QMessageBox.StandardButton.Yes:
            folder=QFileDialog.getExistingDirectory(
                self,"Select one chart run containing result.json",str(self.last_folder or ROOT/"output"))
            if not folder:return
            run=Path(folder)
        name,_=QFileDialog.getSaveFileName(
            self,"Save ChatGPT context",str(ROOT/"rb3-chatgpt-context.txt"),"Text (*.txt)")
        if not name:return
        try:
            export_chatgpt(Path(name),run)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,"Export failed",str(exc))
            return
        QMessageBox.information(
            self,"Export ready",
            "Review the text for private information first; redaction is best-effort.\n"
            "Transfer it to your phone (for example via OneDrive), attach it in ChatGPT, "
            "and use the suggested prompt at the top. Nothing was uploaded.")

    def select_guitar_audio(self):
        name,_=QFileDialog.getOpenFileName(self,"Select aligned Guitar audio",str(ROOT),"Audio (*.wav *.flac *.mp3 *.ogg *.m4a)")
        if name:
            self.guitar_audio.setText(name)

    def clear_album_selection(self):
        self.album_sources=()
        self.queue_label.setText("Drop an album folder, or select several songs.")

    def select_song(self):
        names,_=QFileDialog.getOpenFileNames(self,"Select one song or an album",str(ROOT),"Audio (*.mp3 *.wav *.flac *.ogg *.m4a *.aiff *.aif *.wma)")
        if names:
            self.album_sources=tuple(Path(n) for n in names) if len(names)>1 else ()
            self.source.setText(names[0])
            self.batch.setChecked(len(names)>1)
            self.queue_label.setText(f"{len(names)} selected song(s); each gets a separate review.")
    def select_folder(self):
        name=QFileDialog.getExistingDirectory(self,"Select audio folder",str(ROOT))
        if name:
            self.album_sources=()
            self.source.setText(name)
            self.batch.setChecked(True)
            self.queue_label.setText("All audio files in this folder and its subfolders will be queued separately." if self.workflow.currentIndex()==0 else "Audio files directly in this folder will be processed.")
    def dragEnterEvent(self,event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
    def dropEvent(self,event):
        paths=[Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if not paths:return
        if len(paths)>1 and any(p.is_dir() for p in paths):
            QMessageBox.warning(self,"Album selection","Drop one album folder or multiple audio files.")
            return
        self.album_sources=tuple(paths) if len(paths)>1 else ()
        self.source.setText(str(paths[0]))
        self.batch.setChecked(paths[0].is_dir() or len(paths)>1)
        self.queue_label.setText("Album folder selected" if paths[0].is_dir() else f"{len(paths)} selected song(s)")
        event.acceptProposedAction()
    def start(self):
        if self.workflow.currentIndex()==0:
            self.start_fretformer()
            return
        try:
            if self.album_sources:
                raise ValueError("Multiple selected files are supported in Autochart Guitar mode. For RB3 draft mode, select a folder.")
            if not self.source.text().strip():
                raise ValueError("Select a song first.")
            if self.batch.isChecked() and (self.guitar_audio.text().strip() or self.guitar_channel.currentIndex()):
                raise ValueError("Assisted Guitar is single-song only; turn off folder processing.")
            options=Options(source=Path(self.source.text()),output=ROOT/"output",title=self.title.text(),artist=self.artist.text(),album=self.album.text(),year=self.year.text(),instruments=tuple(i for i,b in self.instruments.items() if b.isChecked()),chart_profile=["auto","band","electronic"][self.profile.currentIndex()],quality="precision" if self.quality.currentIndex()==0 else "balanced",device=["auto","cuda","cpu"][self.device.currentIndex()],bpm=float(self.bpm.text()) if self.bpm.text().strip() else None,first_beat=float(self.first.text()),stems=Path(self.stems.text()) if self.stems.text().strip() else None,compile=self.compile.isChecked())
            options.guitar_audio=Path(self.guitar_audio.text()) if self.guitar_audio.text().strip() else None
            options.guitar_channel=[None,"left","right"][self.guitar_channel.currentIndex()]
            if self.guitar_generator.currentIndex():
                if self.batch.isChecked():
                    raise ValueError("Fretformer 2 Guitar is single-song only; turn off folder processing.")
                options.guitar_generator="fretformer2"
                options.fretformer_autochart=Path(self.fretformer_install.text())
                options.fretformer_models=Path(self.fretformer_models.text())
                options.fretformer_seed=int(self.fretformer_seed.text())
                options.fretformer_preset=["standard","tight"][self.fretformer_preset.currentIndex()]
        except ValueError as exc:
            QMessageBox.warning(self,"Check input",str(exc))
            return
        self.generate.setEnabled(False)
        self.fretformer_generate.setEnabled(False)
        self.review.setEnabled(False)
        self.package.setEnabled(False)
        self.progress.setRange(0,0)
        self.log.clear()
        self.worker=Worker(options,"batch" if self.batch.isChecked() else "generate")
        self.worker.message.connect(self.log.appendPlainText)
        self.worker.result.connect(self.finished)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.reset)
        self.status.setText("Working · Model downloads can take several minutes on first use")
        self.worker.start()
    def start_fretformer(self):
        from .autochart_song import AutochartSongOptions
        try:
            if not self.source.text().strip() or not Path(self.source.text()).exists():
                raise ValueError("Select source audio files or an album folder first.")
            album=self.batch.isChecked() or Path(self.source.text()).is_dir() or bool(self.album_sources)
            options=AutochartSongOptions(
                source=Path(self.source.text()),output=ROOT/"output",
                autochart=Path(self.fretformer_install.text()),models=Path(self.fretformer_models.text()),
                baseline=Path(self.fretformer_baseline.text()) if self.fretformer_baseline.text().strip() else None,
                title=self.title.text(),artist=self.artist.text(),seed=int(self.fretformer_seed.text()),
                preset=self.fretformer_preset.currentText().lower(),
                device=["auto","cuda","cpu"][self.device.currentIndex()],
                instruments=tuple(i for i,b in self.instruments.items() if b.isChecked()),
                quality="precision" if self.quality.currentIndex()==0 else "balanced",
                chart_profile=["auto","band","electronic"][self.profile.currentIndex()],
                stems=Path(self.stems.text()) if self.stems.text().strip() else None,
                bpm=float(self.bpm.text()) if self.bpm.text().strip() else None,
                first_beat=float(self.first.text()),album=self.album.text(),year=self.year.text(),
                sources=self.album_sources,
            )
            if album:
                from .autochart_song import album_sources
                paths=album_sources(options)
                if options.baseline or options.stems or options.bpm is not None or options.first_beat:
                    raise ValueError("For an album, clear single-song baseline, stems and timing overrides.")
                self.queue_label.setText(f"{len(paths)} songs queued; seed {options.seed} for each. Titles use filenames.")
        except ValueError as exc:
            QMessageBox.warning(self,"Check input",str(exc))
            return
        self.generate.setEnabled(False)
        self.fretformer_generate.setEnabled(False)
        self.fretformer_cancel.setEnabled(True)
        self.review.setEnabled(False)
        self.package.setEnabled(False)
        self.progress.setRange(0,0)
        self.log.clear()
        self.status.setText("Generating selected parts · Autochart guitar stays original")
        self.last_result=None
        self.worker=Worker(options,"fretformer_album" if album else "fretformer")
        self.worker.message.connect(self.log.appendPlainText)
        self.worker.result.connect(self.finished)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.reset)
        self.worker.start()

    def cancel_fretformer(self):
        if self.worker and self.worker.mode in ("fretformer","fretformer_album") and self.worker.isRunning():
            self.worker.cancel_event.set()
            self.fretformer_cancel.setEnabled(False)
            self.status.setText("Stopping · Other instrument models may finish their current step first")

    def finished(self,result):
        if isinstance(result,dict) and result.get("status","").startswith("autochart_album_"):
            self.last_folder=Path(result["folder"])
            self.last_result=result
            self.review_path=Path(result["review"])
            self.review.setText("Open album reviews")
            self.review.setEnabled(True)
            self.package.setEnabled(False)
            self.status.setText(f"Album: {result['completed']}/{len(result['songs'])} reviews ready; {result['failed']} failed; {result['incomplete']} incomplete" + (" · Cancelled" if result['status'].endswith('cancelled') else ""))
            for song in result['songs']:
                self.log.appendPlainText(f"{song['title']}: {song['status']}")
            return
        if isinstance(result,list):
            good=sum(r["status"] in ("draft_ready","compiled_needs_playtest") for r in result)
            ratings={key:sum(r.get("assessment",{}).get("status")==key for r in result) for key in ("close_enough","review_closely","needs_work")}
            self.status.setText(f"Batch finished · {good}/{len(result)} ready · {ratings['close_enough']} close · {ratings['review_closely']} review closely · {ratings['needs_work']} need work")
            self.last_folder=ROOT/"output"
            reports=sorted((ROOT/"output").glob("batch_review_*.md"),key=lambda path:path.stat().st_mtime,reverse=True)
            self.review_path=reports[0] if reports else None
            self.review.setText("Open batch review notes")
            self.review.setEnabled(self.review_path is not None)
            for item in result:
                label=item.get("assessment",{}).get("label","Generation failed")
                self.log.appendPlainText(f"{item.get('title',Path(item.get('source','Unknown')).stem)}: {label}")
        else:
            self.last_folder=Path(result["folder"])
            self.last_result=result
            self.review_path=Path(result["review"])
            self.review.setText("Listen and review chart")
            self.status.setText({"compiled_needs_playtest":"Package compiled · Listening review and Xbox playtest needed","draft_ready":"Draft ready · Review timing before compilation","compile_failed":"Charts ready, compilation failed · See log","autochart_song_review":"Selected parts ready · Review together before packaging","autochart_song_incomplete":"Song session incomplete · See missing parts and warnings","fretformer_review":"Autochart Expert ready · Original choices preserved","fretformer_incomplete_review":"Autochart review available with warnings · Check timing and coverage"}[result["status"]])
            self.log.appendPlainText(f"Charting style used: {result.get('chart_profile','unknown')}")
            if result.get("missing_instruments"):
                self.status.setText(self.status.text()+" · Omitted: "+", ".join(result["missing_instruments"]))
            for name,counts in result["counts"].items():
                self.log.appendPlainText(f"{name}: {counts}")
            for warning in result["warnings"]:
                self.log.appendPlainText("Review: "+warning)
            self.review.setEnabled(True)
            self.package.setEnabled(result["status"] in ("draft_ready","compile_failed"))
    def open_review(self):
        if self.review_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.review_path)))
    def package_reviewed(self):
        if not self.last_folder:return
        self.generate.setEnabled(False)
        self.fretformer_generate.setEnabled(False)
        self.package.setEnabled(False)
        self.progress.setRange(0,0)
        self.status.setText("Packaging reviewed chart · Analysis will not run again")
        self.worker=Worker(self.last_folder,"package")
        self.worker.message.connect(self.log.appendPlainText)
        self.worker.result.connect(self.finished)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.reset)
        self.worker.start()
    def failed(self,error):
        self.status.setText("Generation failed · See details below")
        self.log.appendPlainText(error)
    def reset(self):
        self.progress.setRange(0,1)
        self.progress.setValue(1)
        self.generate.setEnabled(True)
        self.fretformer_generate.setEnabled(True)
        self.fretformer_cancel.setEnabled(False)
        if self.last_result:
            self.package.setEnabled(self.last_result.get("status") in ("draft_ready","compile_failed"))
    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self,"Generation in progress","Please leave this window open until generation finishes.")
            event.ignore()
        else:
            event.accept()

class FeedbackSyncWorker(QThread):
    result=Signal(object)
    failed=Signal(str)

    def __init__(self,root,report_id=None,parent=None):
        super().__init__(parent)
        self.root=root
        self.report_id=report_id

    def run(self):
        from . import feedback_remote
        try:
            result=([feedback_remote.submit(self.report_id,root=self.root)]
                    if self.report_id else feedback_remote.sync(root=self.root))
        except (OSError,ValueError) as exc:
            self.failed.emit(str(exc))
        else:
            self.result.emit(result)


class FeedbackDialog(QDialog):
    """Collects one report; storage and summaries live in rb3charts.feedback."""
    def __init__(self,parent=None,run_folder=None,root=ROOT):
        super().__init__(parent)
        self.run_folder=run_folder
        self.root=root
        self.saved_report=None
        self.remote_worker=None
        self.setWindowTitle("RB3 Charts · Report a problem")
        self.resize(640,620)
        layout=QVBoxLayout(self)
        intro=QLabel(
            "Describe one problem per report. Reports are saved on this computer, linked to "
            "the chart you just made, and grouped so problems many people notice are fixed "
            "first. Fixes are tested before they change how charts are made.")
        intro.setWordWrap(True)
        intro.setObjectName("hint")
        layout.addWidget(intro)
        form=QFormLayout()
        self.category=QComboBox()
        for key,label in feedback.CATEGORIES.items():
            self.category.addItem(label,key)
        form.addRow("What kind of problem?",self.category)
        self.instrument=QComboBox()
        for key in feedback.INSTRUMENTS:
            self.instrument.addItem("Any / not sure" if key=="any" else key.title(),key)
        form.addRow("Instrument",self.instrument)
        self.difficulty=QComboBox()
        for key in feedback.DIFFICULTIES:
            self.difficulty.addItem("Any / not sure" if key=="any" else key.title(),key)
        form.addRow("Difficulty",self.difficulty)
        self.severity=QComboBox()
        for key,label in feedback.SEVERITIES.items():
            self.severity.addItem(label,key)
        form.addRow("How serious?",self.severity)
        times=QHBoxLayout()
        self.start=QLineEdit()
        self.start.setPlaceholderText("Start, e.g. 1:23")
        self.end=QLineEdit()
        self.end.setPlaceholderText("End (optional)")
        times.addWidget(self.start)
        times.addWidget(self.end)
        form.addRow("Where in the song?",times)
        self.description=QPlainTextEdit()
        self.description.setPlaceholderText(
            "What happened, and what did you expect? For example: the guitar riff at "
            "the chorus repeats four times in the song but the chart uses different frets each time.")
        self.description.setMinimumHeight(120)
        form.addRow("Details",self.description)
        layout.addLayout(form)
        attached=QLabel(
            f"Linked chart: {Path(run_folder).name}" if run_folder else
            "No chart linked. Make a draft first to attach its settings, or report an app problem.")
        attached.setWordWrap(True)
        attached.setObjectName("hint")
        layout.addWidget(attached)
        self.summary=QLabel()
        self.summary.setWordWrap(True)
        self.summary.setObjectName("hint")
        layout.addWidget(self.summary)
        self.refresh_summary()
        self.auto_submit=QCheckBox("Submit after saving (public; review before sending)")
        layout.addWidget(self.auto_submit)
        remote_hint=QLabel(
            "Direct submission needs GitHub CLI and one-time sign-in: gh auth login. "
            "No shared password is included in the app. You can use the browser instead.")
        remote_hint.setWordWrap(True)
        remote_hint.setObjectName("hint")
        layout.addWidget(remote_hint)
        remote_row=QHBoxLayout()
        self.submit=QPushButton("Submit saved report")
        self.submit.setEnabled(False)
        self.submit.clicked.connect(self.submit_report)
        remote_row.addWidget(self.submit)
        self.sync=QPushButton("Retry queued reports / check status")
        self.sync.clicked.connect(lambda:self.start_remote())
        remote_row.addWidget(self.sync)
        self.inbox=QPushButton("Shared inbox")
        self.inbox.clicked.connect(self.open_inbox)
        remote_row.addWidget(self.inbox)
        layout.addLayout(remote_row)
        self.remote_status=QLabel("Only reports you approve for public sharing will be sent.")
        self.remote_status.setWordWrap(True)
        self.remote_status.setObjectName("hint")
        layout.addWidget(self.remote_status)
        buttons=QDialogButtonBox()
        self.save=buttons.addButton("Save report",QDialogButtonBox.ButtonRole.AcceptRole)
        self.issue=buttons.addButton("Send to project on GitHub",QDialogButtonBox.ButtonRole.ActionRole)
        self.issue.setToolTip("Opens a pre-filled GitHub issue in your browser. You review it before posting.")
        self.issue.setEnabled(False)
        self.queue=buttons.addButton("Open improvement list",QDialogButtonBox.ButtonRole.ActionRole)
        close=buttons.addButton(QDialogButtonBox.StandardButton.Close)
        self.save.clicked.connect(self.save_report)
        self.issue.clicked.connect(self.open_issue)
        self.queue.clicked.connect(self.open_queue)
        close.clicked.connect(self.reject)
        layout.addWidget(buttons)

    def refresh_summary(self):
        summary=feedback.summarize(feedback.load_reports(self.root))
        if not summary["total"]:
            self.summary.setText("No reports saved on this computer yet.")
            return
        top=summary["recurring"][:3]
        text=f"{summary['total']} report(s) saved on this computer."
        if top:
            text+=" Most common: "+"; ".join(
                f"{item['label'].split(' — ')[0]} ({item['instrument']}, {item['count']}×)" for item in top)
        self.summary.setText(text)

    def save_report(self):
        try:
            report=feedback.make_report(
                self.category.currentData(),self.description.toPlainText(),
                instrument=self.instrument.currentData(),difficulty=self.difficulty.currentData(),
                severity=self.severity.currentData(),start=self.start.text(),end=self.end.text(),
                run_folder=self.run_folder)
            feedback.save_report(report,run_folder=self.run_folder,root=self.root)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,"Check the report",str(exc))
            return
        self.saved_report=report
        self.issue.setEnabled(True)
        self.save.setText("Saved ✓")
        self.save.setEnabled(False)
        self.submit.setEnabled(True)
        for field in (self.category,self.instrument,self.difficulty,self.severity,
                      self.start,self.end,self.description):
            field.setEnabled(False)
        self.refresh_summary()
        if self.auto_submit.isChecked():
            self.submit_report()

    def submit_report(self):
        if not self.saved_report:return
        from . import feedback_remote
        preview=QDialog(self)
        preview.setWindowTitle("Review your PUBLIC report")
        preview.resize(700,600)
        layout=QVBoxLayout(preview)
        warning=QLabel(
            "This report will be visible to everyone on GitHub under your GitHub account. "
            "Check for personal information, credentials or private details. "
            "Automatic redaction is best-effort. No audio or MIDI is sent.")
        warning.setWordWrap(True)
        layout.addWidget(warning)
        payload=feedback_remote.public_payload(self.saved_report)
        text=QTextBrowser()
        text.setPlainText(payload["title"]+"\n\n"+payload["body"])
        layout.addWidget(text)
        buttons=QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Approve and submit")
        buttons.accepted.connect(preview.accept)
        buttons.rejected.connect(preview.reject)
        layout.addWidget(buttons)
        approved=preview.exec()==QDialog.DialogCode.Accepted
        preview.deleteLater()
        if not approved:return
        try:
            feedback_remote.authorize(self.saved_report,root=self.root)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,"Could not queue report",str(exc))
            return
        self.start_remote(self.saved_report["id"])

    def start_remote(self,report_id=None):
        if self.remote_worker and self.remote_worker.isRunning():return
        self.submit.setEnabled(False)
        self.sync.setEnabled(False)
        self.remote_status.setText("Connecting to GitHub; your local reports are safe...")
        self.remote_worker=FeedbackSyncWorker(self.root,report_id,self)
        self.remote_worker.result.connect(self.remote_finished)
        self.remote_worker.failed.connect(self.remote_failed)
        self.remote_worker.finished.connect(self.remote_reset)
        self.remote_worker.start()

    def remote_finished(self,deliveries):
        if not deliveries:
            self.remote_status.setText("No approved reports queued. Save and approve a report first.")
            return
        opened=sum(item["issue"]["state"]=="open" for item in deliveries)
        self.remote_status.setText(
            f"Synced {len(deliveries)} report(s): {opened} open, "
            f"{len(deliveries)-opened} closed. Details are in the shared inbox.")

    def remote_failed(self,error):
        self.remote_status.setText("Not synced. Approved reports remain queued for retry.")
        QMessageBox.warning(self,"Report delivery failed",error)

    def remote_reset(self):
        self.submit.setEnabled(self.saved_report is not None)
        self.sync.setEnabled(True)

    def reject(self):
        if self.remote_worker and self.remote_worker.isRunning():
            QMessageBox.information(self,"Sync in progress","Wait for report sync to finish before closing.")
            return
        super().reject()

    def closeEvent(self,event):
        if self.remote_worker and self.remote_worker.isRunning():
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)

    def open_inbox(self):
        from .feedback_remote import INBOX_URL
        QDesktopServices.openUrl(QUrl(INBOX_URL))

    def open_issue(self):
        if not self.saved_report:return
        from .feedback_remote import public_payload,REPOSITORY
        from urllib.parse import urlencode
        payload=public_payload(self.saved_report)
        QGuiApplication.clipboard().setText(payload["body"])
        query=urlencode({**payload,"labels":"user-feedback"})
        url=f"https://github.com/{REPOSITORY}/issues/new?{query}"
        if len(url)>feedback.MAX_URL:
            QMessageBox.information(
                self,"Paste your report",
                "The report is too long for a browser link. Its full text has been copied; "
                "paste it into the new issue and review it before posting.")
            url=f"https://github.com/{REPOSITORY}/issues/new"
        QDesktopServices.openUrl(QUrl(url))

    def open_queue(self):
        try:
            path=feedback.write_improvement_queue(self.root)
        except (OSError,ValueError) as exc:
            QMessageBox.warning(self,"Could not open improvement list",str(exc))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

def launch(review_folder=None):
    app=QApplication.instance() or QApplication(sys.argv)
    window=Window()
    if review_folder is not None:
        window.load_saved_review(review_folder)
    window.show()
    return app.exec()
