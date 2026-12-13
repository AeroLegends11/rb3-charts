"""One desktop entry point for the Stage Tour music companion."""
from pathlib import Path
import argparse,hashlib,json,os,sys
from PySide6.QtCore import Qt,QCoreApplication,QTimer,QProcess,QLockFile
from PySide6.QtNetwork import QLocalServer,QLocalSocket
from PySide6.QtWidgets import QApplication,QMainWindow,QTabWidget,QWidget,QVBoxLayout,QLabel,QPushButton,QMessageBox

class MusicWindow(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('Stage Tour Music');self.resize(1250,850)
        from catalog_dialog import CatalogDialog
        from import_custom_dialog import ImportCustomDialog
        self.tabs=QTabWidget();self.setCentralWidget(self.tabs)
        self.catalog=CatalogDialog(self);self.catalog.setWindowFlags(Qt.WindowType.Widget);self.tabs.addTab(self.catalog,'Find songs / My library')
        self.importer=ImportCustomDialog(self);self.importer.setWindowFlags(Qt.WindowType.Widget);self.importer.close_button.hide();self.tabs.addTab(self.importer,'Import files')
        self.catalog.manual_button.clicked.disconnect();self.catalog.manual_button.clicked.connect(lambda:self.tabs.setCurrentWidget(self.importer))
        self.generator=None;self.create_page=QWidget();layout=QVBoxLayout(self.create_page)
        title=QLabel('Create a guitar chart from your own audio');title.setStyleSheet('font-size: 22px; font-weight: bold;');layout.addWidget(title)
        description=QLabel('Use this when no authored custom chart is available. The existing RB3 Charts generator and review tools open in this tab.\nGeneration can take much longer than importing an existing chart.');description.setWordWrap(True);layout.addWidget(description)
        button=QPushButton('Open chart generator');button.clicked.connect(self.open_generator);layout.addWidget(button);layout.addStretch();self.tabs.addTab(self.create_page,'Create charts')
        help_page=QWidget();help_layout=QVBoxLayout(help_page)
        guide=QLabel('Find songs: search any artist, filter versions and queue Download & add.\nMy installed songs: view your verified local custom library.\nImport files: use a downloaded Xbox package or complete Clone Hero folder/ZIP.\nRhythmverse account is optional for public downloads; use email/password for member downloads.\n\nCurrent playback: Expert guitar in Arcade 5-Lane. Restart Stage Tour after adding songs.\nUnknown/zero durations are hidden. A catalog listing is not a guarantee of compatibility.\n\nF8 in a game menu opens the installed-song panel and can bring you back to this app.');guide.setWordWrap(True);help_layout.addWidget(guide)
        docs=QPushButton('Open detailed guide');docs.clicked.connect(self.open_guide);help_layout.addWidget(docs);help_layout.addStretch();self.tabs.addTab(help_page,'Help')
        self.statusBar().showMessage('Ready. Public catalog searches do not require signing in.')
        self.source_versions={p:p.stat().st_mtime_ns for p in Path(__file__).parent.glob('*.py')}
        self.update_timer=QTimer(self);self.update_timer.setInterval(3000);self.update_timer.timeout.connect(self.check_for_update);self.update_timer.start()

    def check_for_update(self):
        if any(not p.exists() or p.stat().st_mtime_ns!=stamp for p,stamp in self.source_versions.items()):
            self.catalog.restart_required=True;self.catalog.selection_changed()
            self.statusBar().showMessage('App update ready. Finish the current task, then close and reopen Stage Tour Music before starting another download.')
            self.update_timer.stop()

    def open_guide(self):
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(__file__).with_name('CATALOG.md'))))

    def open_generator(self):
        if self.generator is None:
            try:
                from connect_rb3 import ConnectedWindow
                self.generator=ConnectedWindow();self.generator.setWindowFlags(Qt.WindowType.Widget)
                index=self.tabs.indexOf(self.create_page);self.tabs.removeTab(index);self.tabs.insertTab(index,self.generator,'Create charts')
                self.generator.catalog_action.triggered.disconnect();self.generator.catalog_action.triggered.connect(lambda:self.tabs.setCurrentWidget(self.catalog))
                self.generator.custom_import_action.triggered.disconnect();self.generator.custom_import_action.triggered.connect(lambda:self.tabs.setCurrentWidget(self.importer))
            except Exception as exc:QMessageBox.warning(self,'Generator unavailable',str(exc));return
        self.tabs.setCurrentWidget(self.generator)

    def handle_request(self,data):
        self.showNormal();self.raise_();self.activateWindow()
        modal=QApplication.activeModalWidget()
        if modal is not None:
            modal.raise_();modal.activateWindow();return
        if data.get('generator'):
            self.open_generator()
            if self.generator and data.get('review'):self.generator.load_saved_review(data['review'])
        elif data.get('import'):self.tabs.setCurrentWidget(self.importer)
        else:self.tabs.setCurrentWidget(self.catalog)
        if data.get('query'):
            if self.catalog.worker and self.catalog.worker.isRunning():self.statusBar().showMessage('A catalog task is running; finish or cancel it before a new search.')
            else:self.catalog.query.setText(data['query']);self.catalog.search()
        if data.get('account') and not (self.catalog.worker and self.catalog.worker.isRunning()):QTimer.singleShot(0,self.catalog.connect_account)

    def closeEvent(self,event):
        busy=(self.catalog.worker and self.catalog.worker.isRunning()) or self.importer.process.state()!=QProcess.ProcessState.NotRunning
        if self.generator:
            busy=busy or (self.generator.worker and self.generator.worker.isRunning()) or self.generator.auto_process.state()!=QProcess.ProcessState.NotRunning
        if busy:QMessageBox.information(self,'Work in progress','Finish or cancel the active task before closing Stage Tour Music.');event.ignore();return
        self.catalog.prefs();event.accept()

class InstanceServer:
    def __init__(self,name,window):
        self.window=window;self.server=QLocalServer(window);self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if not self.server.listen(name):
            QLocalServer.removeServer(name)
            if not self.server.listen(name):raise RuntimeError('Could not start the local app connection.')
        self.server.newConnection.connect(self.accept)
    def accept(self):
        while self.server.hasPendingConnections():
            sock=self.server.nextPendingConnection();sock.setProperty('buffer',b'')
            sock.readyRead.connect(lambda s=sock:self.read(s));sock.disconnected.connect(sock.deleteLater)
            if sock.bytesAvailable():self.read(sock)
    def read(self,sock):
        data=sock.property('buffer')+bytes(sock.readAll())
        if len(data)>8192:sock.disconnectFromServer();return
        if b'\n' not in data:sock.setProperty('buffer',data);return
        try:
            request=json.loads(data.split(b'\n',1)[0])
            request=request if isinstance(request,dict) else {}
            sock.write(b'OK\n');sock.flush()
            QTimer.singleShot(0,lambda:self.window.handle_request(request))
        except (ValueError,TypeError):pass
        sock.disconnectFromServer()

def forward(name,request):
    sock=QLocalSocket();sock.connectToServer(name)
    if not sock.waitForConnected(400):return False
    sock.write(json.dumps(request).encode()+b'\n');sock.waitForBytesWritten(1000)
    received=sock.waitForReadyRead(3000) and bytes(sock.readAll()).startswith(b'OK')
    sock.disconnectFromServer();return received

def main(start_generator=False,review=None):
    parser=argparse.ArgumentParser();parser.add_argument('--query',default='');parser.add_argument('--account',action='store_true');parser.add_argument('--generator',action='store_true');parser.add_argument('--import',dest='import_files',action='store_true')
    args,_=parser.parse_known_args()
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app=QApplication.instance() or QApplication(sys.argv)
    request=dict(query=args.query,account=args.account,generator=start_generator or args.generator,review=review,**{'import':args.import_files})
    name='StageTourMusic-'+hashlib.sha256((str(Path(__file__).resolve().parent)+os.environ.get('USERNAME','user')).encode()).hexdigest()[:20]
    if forward(name,request):return 0
    lock_dir=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'StageTourCompanion'
    lock_dir.mkdir(parents=True,exist_ok=True)
    instance_lock=QLockFile(str(lock_dir/(name+'.lock')))
    if not instance_lock.tryLock(2000):
        if not forward(name,request):QMessageBox.information(None,'Stage Tour Music','The app is already starting or busy. Please use its existing window.')
        return 0
    window=MusicWindow();server=InstanceServer(name,window);window.show();QTimer.singleShot(0,lambda:window.handle_request(request));return app.exec()

if __name__=='__main__':raise SystemExit(main())
