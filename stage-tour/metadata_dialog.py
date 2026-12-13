"""Folder lookup UI; network work runs off the GUI thread."""
from pathlib import Path
import threading
from PySide6.QtCore import QThread,Signal,Qt
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QPushButton,QLabel,
    QTableWidget,QTableWidgetItem,QListWidget,QLineEdit,QFormLayout,QMessageBox)
from online_metadata import MusicBrainz,lookup,accept,FIELDS

class LookupWorker(QThread):
    item=Signal(int,object)
    def __init__(self,paths,parent=None):
        super().__init__(parent);self.paths=paths;self.cancel=threading.Event()
    def run(self):
        client=MusicBrainz(self.cancel)
        for index,path in enumerate(self.paths):
            if self.cancel.is_set():break
            try:result=lookup(path,client)
            except InterruptedError:break
            except Exception as exc:result={"rows":[],"local":{},"selected":None,"status":"Lookup error: "+str(exc)}
            self.item.emit(index,result)
            # Back off after service/network failures; never label them no-match.
            if result["status"].startswith("Lookup error") and self.cancel.wait(3):break

class MetadataDialog(QDialog):
    def __init__(self,paths,parent=None):
        super().__init__(parent);self.paths=list(paths);self.results={};self.worker=None;self.closing=False
        self.setWindowTitle("Look up folder metadata - MusicBrainz");self.resize(1060,720)
        layout=QVBoxLayout(self)
        note=QLabel("Search sends title/artist text to MusicBrainz, not audio or full file paths. Confident matches apply automatically.\nChoose uncertain matches below. Saved choices affect this app's generation and exports; music files stay unchanged.")
        note.setWordWrap(True);layout.addWidget(note)
        self.table=QTableWidget(len(paths),2);self.table.setHorizontalHeaderLabels(["File","Status"])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setColumnWidth(0,610);self.table.horizontalHeader().setStretchLastSection(True)
        for i,path in enumerate(paths):
            item=QTableWidgetItem(path.name);item.setToolTip(str(path));self.table.setItem(i,0,item);self.table.setItem(i,1,QTableWidgetItem("Not searched"))
        layout.addWidget(self.table)
        self.current=QLabel("Select a song to review its candidates.");self.current.setWordWrap(True);layout.addWidget(self.current)
        self.options=QListWidget();layout.addWidget(self.options)
        form=QFormLayout();self.fields={}
        for field in FIELDS:
            edit=QLineEdit();self.fields[field]=edit;form.addRow(field.title(),edit)
        layout.addLayout(form)
        buttons=QHBoxLayout();layout.addLayout(buttons)
        self.search=QPushButton("Search folder");self.stop=QPushButton("Stop lookup");self.stop.setEnabled(False)
        self.apply=QPushButton("Use selected / edited values");self.keep=QPushButton("Keep current tags");self.done_button=QPushButton("Done")
        self.next_button=QPushButton("Next uncertain")
        for button in (self.search,self.stop,self.next_button,self.apply,self.keep,self.done_button):buttons.addWidget(button)
        self.progress=QLabel(f"{len(paths)} audio files. Album/year follow the chosen release, not necessarily the original release.");layout.addWidget(self.progress)
        self.table.currentCellChanged.connect(self.show_row);self.options.currentRowChanged.connect(self.show_candidate)
        self.search.clicked.connect(self.start);self.stop.clicked.connect(self.cancel)
        self.apply.clicked.connect(self.apply_choice);self.keep.clicked.connect(self.keep_local);self.done_button.clicked.connect(self.close)
        self.next_button.clicked.connect(self.next_uncertain)
        self.apply.setEnabled(False);self.keep.setEnabled(False)

    def start(self):
        if self.worker and self.worker.isRunning():return
        self.worker=LookupWorker(self.paths,self);self.worker.item.connect(self.received);self.worker.finished.connect(self.worker_finished)
        self.search.setEnabled(False);self.stop.setEnabled(True);self.worker.start()

    def received(self,index,result):
        self.results[index]=result;self.table.item(index,1).setText(result["status"])
        self.update_summary()
        if self.table.currentRow()==index:self.show_row()

    def update_summary(self):
        auto=sum(r['status'] in ('Auto-filled','Saved choice') for r in self.results.values())
        pending=sum(r['status'] not in ('Auto-filled','Saved choice','Kept local') for r in self.results.values())
        self.progress.setText(f"Checked {len(self.results)}/{len(self.paths)} | {auto} applied/saved | {pending} need review")

    def next_uncertain(self):
        pending=sorted(i for i,r in self.results.items() if r['status'] not in ('Auto-filled','Saved choice','Kept local'))
        if pending:self.table.setCurrentCell(next((i for i in pending if i>self.table.currentRow()),pending[0]),0)

    def show_row(self,*args):
        result=self.results.get(self.table.currentRow(),{})
        self.options.blockSignals(True);self.options.clear()
        for row in result.get("rows",[]):
            self.options.addItem(f"{row['title']} - {row['artist']} | {row['album'] or '(no album)'} | {row['year'] or '?'} | {row['length']:.1f}s {row['version']} {row['country']}")
        self.options.blockSignals(False)
        local=result.get("local",{})
        self.current.setText("Current tags: "+" | ".join(f"{f}: {local.get(f,'')}" for f in FIELDS))
        values=result.get("selected") or local
        for field,edit in self.fields.items():edit.setText(values.get(field,""))
        self.apply.setEnabled(bool(result));self.keep.setEnabled(bool(result))

    def show_candidate(self,index):
        rows=self.results.get(self.table.currentRow(),{}).get("rows",[])
        if 0<=index<len(rows):
            for field,edit in self.fields.items():edit.setText(rows[index].get(field,""))

    def apply_choice(self):
        index=self.table.currentRow()
        if index not in self.results:return
        values={field:edit.text().strip() for field,edit in self.fields.items()}
        if not values["title"] or not values["artist"]:
            QMessageBox.warning(self,"Missing values","Enter or choose a title and artist before applying.");return
        if values["year"] and (not values["year"].isdigit() or len(values["year"])!=4):
            QMessageBox.warning(self,"Invalid year","Use a four-digit year or leave it blank.");return
        rows=self.results[index].get("rows",[]);chosen=self.options.currentRow()
        if 0<=chosen<len(rows):values={**rows[chosen],**values}
        try:accept(self.paths[index],values,"chosen")
        except Exception as exc:QMessageBox.warning(self,"Could not save choice",str(exc));return
        self.results[index].update(status="Saved choice",selected=values);self.table.item(index,1).setText("Saved choice")
        self.update_summary()

    def keep_local(self):
        index=self.table.currentRow()
        if index not in self.results:return
        try:accept(self.paths[index],self.results[index].get("local",{}),"keep")
        except Exception as exc:QMessageBox.warning(self,"Could not save choice",str(exc));return
        self.results[index].update(status="Kept local",selected=None);self.table.item(index,1).setText("Kept local")
        self.update_summary()

    def cancel(self):
        if self.worker:self.worker.cancel.set()
        self.progress.setText("Stopping after the current network request; saved results are retained.")

    def worker_finished(self):
        self.search.setEnabled(True);self.stop.setEnabled(False)
        if self.closing:self.close()

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            self.closing=True;self.cancel();event.ignore()
        else:super().closeEvent(event)
