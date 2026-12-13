"""Search, filter, download and install Rhythmverse charts without blocking Qt."""
from pathlib import Path
import sys, webbrowser
from PySide6.QtCore import QThread,Signal,Qt,QTimer,QCoreApplication
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLineEdit,QPushButton,QLabel,QComboBox,
 QCheckBox,QTableWidget,QTableWidgetItem,QAbstractItemView,QHeaderView,QPlainTextEdit)
import catalog

class Worker(QThread):
    progress=Signal(str);result=Signal(object);failed=Signal(str)
    def __init__(self,fn,parent=None):super().__init__(parent);self.fn=fn
    def run(self):
        try:self.result.emit(self.fn(self.progress.emit,self.isInterruptionRequested))
        except Exception as exc:self.failed.emit(str(exc))

class CatalogDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent);self.setWindowTitle('Find songs · Rhythmverse → Stage Tour');self.resize(1150,750)
        self.rows=[];self.shown=[];self.local=[];self.worker=None;self.complete=False
        self.preferences=catalog.read(catalog.STATE/'preferences.json')
        layout=QVBoxLayout(self);layout.addWidget(QLabel('Find an artist, choose songs, then Download & add. Expert guitar · Arcade 5-Lane. Restart Stage Tour after adding songs.'))
        row=QHBoxLayout();self.query=QLineEdit();self.query.setPlaceholderText('Artist or song — e.g. greenday');self.query.setText(self.preferences.get('query',''))
        self.search_button=QPushButton('Search');self.refresh_button=QPushButton('Refresh online');self.library_button=QPushButton('My installed songs')
        for w in (self.query,self.search_button,self.refresh_button,self.library_button):row.addWidget(w)
        layout.addLayout(row);self.search_button.clicked.connect(lambda:self.search(False));self.refresh_button.clicked.connect(lambda:self.search(True));self.query.returnPressed.connect(lambda:self.search(False));self.library_button.clicked.connect(self.show_library)
        account_row=QHBoxLayout();self.account_button=QPushButton('Rhythmverse account…');self.account_status=QLabel('Connect your Rhythmverse account for member downloads.');account_row.addWidget(self.account_button);account_row.addWidget(self.account_status);account_row.addStretch();layout.addLayout(account_row);self.account_button.clicked.connect(self.connect_account)
        filters=QHBoxLayout();self.artist=QComboBox();self.author=QComboBox();self.artist.setMinimumWidth(180);self.author.setMinimumWidth(150)
        filters.addWidget(QLabel('Artist'));filters.addWidget(self.artist);filters.addWidget(QLabel('Charter'));filters.addWidget(self.author)
        self.popular=QCheckBox('Most downloaded version per song');self.popular.setChecked(self.preferences.get('popular',True))
        self.available=QCheckBox('Supported download links');self.available.setChecked(self.preferences.get('available',True))
        self.installed=QCheckBox('Installed only');self.installed.setChecked(False)
        for w in (self.popular,self.available,self.installed):filters.addWidget(w);w.toggled.connect(self.render)
        layout.addLayout(filters);self.artist.currentIndexChanged.connect(self.render);self.author.currentIndexChanged.connect(self.render)
        self.message=QLabel('Search online or open My installed songs. Zero/unknown lengths are hidden.');self.message.setWordWrap(True);layout.addWidget(self.message)
        self.table=QTableWidget(0,9);self.table.setHorizontalHeaderLabels(['Artist','Song','Charter','Length','Downloads','Format','Status','Availability','Difficulty / 7'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows);self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);self.table.setSortingEnabled(True);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table);self.table.itemSelectionChanged.connect(self.selection_changed)
        buttons=QHBoxLayout();self.add_button=QPushButton('Download && add selected');self.source_button=QPushButton('Open source');self.manual_button=QPushButton('Import downloaded file…');self.resume_button=QPushButton('Resume queue');self.resume_button.clicked.connect(lambda:self.begin_queue([]));self.cancel_button=QPushButton('Cancel');self.cancel_button.setEnabled(False)
        self.skip=QCheckBox('Skip unsupported open notes');self.skip.setChecked(self.preferences.get('skip',False))
        for w in (self.add_button,self.source_button,self.manual_button,self.skip,self.resume_button,self.cancel_button):buttons.addWidget(w)
        layout.addLayout(buttons);self.add_button.clicked.connect(self.add_selected);self.source_button.clicked.connect(self.open_source);self.manual_button.clicked.connect(self.manual_import);self.cancel_button.clicked.connect(self.cancel)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumHeight(120);layout.addWidget(self.log)
        self.mode='catalog';self.set_choices();self.selection_changed()
        from rhythmverse_account import AUTH
        if AUTH.exists():self.account_status.setText('Saved Rhythmverse session available. Account button checks sign-in.')

    def connect_account(self):
        try:
            from rhythmverse_account_dialog import AccountDialog
            dialog=AccountDialog(self)
            if dialog.exec()==QDialog.DialogCode.Accepted:self.account_status.setText('Rhythmverse: signed in — downloader session verified')
            else:self.account_status.setText('Account connection not completed.')
        except Exception as exc:self.account_status.setText('Account connection could not open: '+str(exc))

    def prefs(self):
        catalog.save(catalog.STATE/'preferences.json',dict(query=self.query.text(),popular=self.popular.isChecked(),available=self.available.isChecked(),skip=self.skip.isChecked()))

    def start(self,fn,done):
        if self.worker and self.worker.isRunning():return
        self.worker=Worker(fn,self);self.worker.progress.connect(self.message.setText);self.worker.failed.connect(self.failure);self.worker.result.connect(done);self.worker.finished.connect(self.idle)
        for w in (self.search_button,self.refresh_button,self.library_button,self.manual_button,self.account_button,self.add_button,self.query):w.setEnabled(False)
        self.resume_button.setEnabled(False)
        for control in (self.artist,self.author,self.popular,self.available,self.installed):control.setEnabled(False)
        self.cancel_button.setEnabled(True);self.worker.start()

    def idle(self):
        for w in (self.search_button,self.refresh_button,self.library_button,self.manual_button,self.account_button,self.query):w.setEnabled(True)
        self.cancel_button.setEnabled(False);self.selection_changed()
        for control in (self.artist,self.author):control.setEnabled(True)
        for control in (self.popular,self.available,self.installed):control.setEnabled(self.mode=='catalog')

    def failure(self,text):
        if self.account_status.text().startswith('Checking'):self.account_status.setText('Could not check the account. Reopen Rhythmverse account to retry.')
        self.message.setText(text);self.log.appendPlainText(text)
    def cancel(self):
        if self.worker:self.worker.requestInterruption();self.message.setText('Cancelling at the next safe step; a conversion already running will finish preparation first.')

    def search(self,refresh=False):
        query=self.query.text().strip()
        if not query:self.message.setText('Enter an artist or song title.');return
        self.prefs();self.mode='catalog';self.rows=[];self.set_choices();self.table.setRowCount(0);self.message.setText('Searching Rhythmverse…')
        self.start(lambda progress,cancel:(catalog.search(query,progress,cancel,refresh=refresh),catalog.installed_index()),self.search_done)

    def search_done(self,result):
        data,self.local=result;self.rows=data['rows'];self.complete=data['complete'];self.set_choices()
        match=next((i for i in range(1,self.artist.count()) if catalog.key(self.artist.itemText(i))==catalog.key(self.query.text())),0)
        self.artist.setCurrentIndex(match);self.render()

    def set_choices(self):
        for combo,field,label in ((self.artist,'artist','All artists'),(self.author,'author','All charters')):
            old=combo.currentText();combo.blockSignals(True);combo.clear();combo.addItem(label,'')
            for value in sorted({r[field] for r in self.rows},key=catalog.key):combo.addItem(value,value)
            idx=combo.findText(old);combo.setCurrentIndex(max(0,idx));combo.blockSignals(False)

    def show_library(self):
        self.mode='library';self.message.setText('Reading installed library…');self.start(lambda p,c:catalog.installed_index(),self.library_done)

    def library_done(self,local):
        self.local=local;self.complete=True
        self.rows=[dict(r,id=r['id'],downloads=0,format='Installed',url='',page=r['catalog'].get('page',''),guitar=True,reason='',status='Installed') for r in local]
        self.set_choices();self.render()

    def render(self,*args):
        if self.mode=='library':
            rows=[r for r in self.rows if (not self.artist.currentData() or r['artist']==self.artist.currentData()) and (not self.author.currentData() or r['author']==self.author.currentData())]
        else:rows=catalog.select_rows(self.rows,self.artist.currentData() or '',self.author.currentData() or '',self.popular.isChecked(),self.available.isChecked(),self.installed.isChecked(),self.local)
        self.shown=rows;self.table.setSortingEnabled(False);self.table.setRowCount(len(rows))
        for i,r in enumerate(rows):
            duration=int(r['duration']);values=[r['artist'],r['title'],r['author'],f'{duration//60}:{duration%60:02}',r['downloads'] if self.mode=='catalog' else r.get('catalog',{}).get('downloads_at_import','—'),r['format'],r['status'],r.get('reason') or ('Import needs attention — hover for details' if r.get('error') else '') or ('Installed locally' if self.mode=='library' else 'Download candidate; checked on import')]
            values.append(r.get('difficulty_rating',{}).get('label','—'))
            for j,value in enumerate(values):
                item=QTableWidgetItem();item.setData(Qt.ItemDataRole.DisplayRole,value);item.setData(Qt.ItemDataRole.UserRole,r);item.setToolTip(r.get('error') or r.get('reason') or str(value));self.table.setItem(i,j,item)
        self.table.setSortingEnabled(True);self.table.sortItems(0,Qt.SortOrder.AscendingOrder)
        hidden=sum(r['duration']<1 for r in self.rows)
        self.message.setText(f'{len(rows)} shown · {len(self.rows)} loaded versions · {hidden} zero/unknown lengths hidden. '+('All search pages loaded.' if self.complete else 'Partial results: popularity is only among loaded versions.'))
        if self.mode=='library':self.message.setText(f'{len(rows)} installed songs shown · {len(self.rows)} local packets. Filter by Artist or Charter above.')
        for control in (self.popular,self.available,self.installed):control.setEnabled(self.mode=='catalog')
        self.selection_changed()

    def selected(self):return [self.table.item(i.row(),0).data(Qt.ItemDataRole.UserRole) for i in self.table.selectionModel().selectedRows()]
    def selection_changed(self):
        busy=(self.worker is not None and self.worker.isRunning()) or getattr(self,'restart_required',False);selected=self.selected()
        self.add_button.setEnabled(not busy and self.mode=='catalog' and any(not r.get('reason') and r['status']!='Installed' for r in selected))
        self.source_button.setEnabled(bool(selected and selected[0].get('page')))
        self.resume_button.setEnabled(not busy and bool(catalog.read(catalog.STATE/'queue.json').get('pending')))

    def add_selected(self):
        rows=[r for r in self.selected() if not r.get('reason') and r['status']!='Installed'];skip=self.skip.isChecked();self.prefs()
        if not rows:return
        self.begin_queue(rows,skip)

    def begin_queue(self,rows,skip=False):
        if self.worker and self.worker.isRunning():return
        if getattr(self,'restart_required',False):
            self.message.setText('An app update is ready. Close and reopen Stage Tour Music before downloading again.');return
        self.log.clear()
        self.log.appendPlainText('Current download queue. Previous attempts remain in local history.')
        def run(progress,cancel):
            reports,remaining=catalog.run_queue(rows,skip,progress,cancel)
            return reports,catalog.installed_index(),remaining
        self.start(run,self.add_done)

    def add_done(self,result):
        reports,self.local,remaining=result
        for report in reports:self.log.appendPlainText(report)
        self.render()
        succeeded=sum(report.startswith('Installed:') for report in reports)
        failed=sum(report.startswith('Needs attention:') for report in reports)
        summary=f'{succeeded} installed · {failed} need attention.'
        self.message.setText(summary+(f' {remaining} pending. Use Resume queue.' if remaining else ' Queue finished.')+(' Restart Stage Tour for added songs.' if succeeded else '')+(' Select a failed song for its error details.' if failed else ''))

    def open_source(self):
        rows=self.selected()
        if rows:
            url=rows[0].get('page','')
            if url.startswith('https://rhythmverse.co/'):webbrowser.open(url)

    def manual_import(self):
        from import_custom_dialog import ImportCustomDialog
        ImportCustomDialog(self).exec()
        if self.mode=='library':self.show_library()
        else:self.local=catalog.installed_index();self.render()

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():self.message.setText('Cancel or wait for the current operation before closing.');event.ignore()
        else:self.prefs();event.accept()

if __name__=='__main__':
    from music_app import main
    raise SystemExit(main())
