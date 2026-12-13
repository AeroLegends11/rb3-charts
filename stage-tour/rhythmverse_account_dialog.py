"""User-operated Rhythmverse sign-in; an off-record embedded browser."""
import time
from PySide6.QtCore import QUrl,QDateTime,QTimer,QThread,Signal
from PySide6.QtNetwork import QNetworkCookie
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton
from PySide6.QtWebEngineCore import QWebEngineProfile,QWebEnginePage,QWebEngineScript
from PySide6.QtWebEngineWidgets import QWebEngineView
import rhythmverse_account as account

# User preference: cancel public-key authentication, leaving password login intact.
PASSKEY_SCRIPT = """
(() => {
  const credentials = navigator.credentials;
  if (!credentials) return;
  for (const method of ['get', 'create']) {
    const original = credentials[method].bind(credentials);
    Object.defineProperty(credentials, method, {value: function(options) {
      if (options && options.publicKey) {
        return Promise.reject(new DOMException('Passkeys are disabled in this app. Choose password sign-in.', 'NotAllowedError'));
      }
      return original(options);
    }});
  }
})();
"""

class SessionCheck(QThread):
    checked=Signal(bool,str)
    def __init__(self,rows,parent):super().__init__(parent);self.rows=rows
    def run(self):
        try:self.result=(account.verify(self.rows),'')
        except Exception as exc:
            account.diagnostic('check_failed',error_type=type(exc).__name__,status=getattr(exc,'code',None))
            self.result=(False,account.verification_error(exc))

def restore_cookie(row):
    c=QNetworkCookie(row['name'].encode(),row['value'].encode())
    # An absent Domain attribute plus an origin is how Qt restores host-only cookies.
    if row['domain'].startswith('.'):c.setDomain(row['domain'])
    c.setPath(row.get('path') or '/');c.setSecure(row.get('secure',False));c.setHttpOnly(row.get('http_only',False))
    if row.get('expires'):c.setExpirationDate(QDateTime.fromSecsSinceEpoch(row['expires']))
    return c

class AccountDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent);self.setWindowTitle('Rhythmverse sign-in — app connection');self.resize(1050,780)
        layout=QVBoxLayout(self);self.message=QLabel('Sign in to Rhythmverse below. Your password stays in the website; the app saves only your Windows-encrypted session.')
        self.message.setWordWrap(True);layout.addWidget(self.message)
        self.address=QLabel('https://rhythmverse.co/cp/login');layout.addWidget(self.address)
        self.profile=QWebEngineProfile(self) # off-record: no browser profile on disk
        self.page=QWebEnginePage(self.profile,self);self.page.newWindowRequested.connect(lambda request:request.openIn(self.page));self.view=QWebEngineView(self);self.view.setPage(self.page);layout.addWidget(self.view)
        script=QWebEngineScript();script.setName('Password sign-in preference');script.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation);script.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld);script.setRunsOnSubFrames(True);script.setSourceCode(PASSKEY_SCRIPT);self.page.scripts().insert(script)
        self.page.webAuthUxRequested.connect(self.cancel_passkey)
        try:saved=account.load()
        except Exception:saved=[];self.message.setText('The old session could not be unlocked. Sign in again below.')
        self.rows={(r['name'],r['domain'],r.get('path') or '/'):r for r in saved};self.cookies=self.profile.cookieStore();self.cookies.cookieAdded.connect(self.cookie_added);self.cookies.cookieRemoved.connect(self.cookie_removed)
        self.page.urlChanged.connect(lambda u:self.address.setText(u.scheme()+'://'+u.host()+u.path()))
        self.page.loadFinished.connect(lambda ok:self.message.setText('Sign in on the website below, then click Use this session. No Windows PIN is required by this app.' if ok else 'The sign-in page could not load. Check your connection and reopen Rhythmverse account.'))
        self.profile.downloadRequested.connect(lambda download:download.cancel())
        self.restoring={(r['name'],r['domain'],r.get('path') or '/') for r in saved}
        self.cookies.loadAllCookies()
        for r in saved:self.cookies.setCookie(restore_cookie(r),QUrl('https://'+r['domain'].lstrip('.')+(r.get('path') or '/')))
        buttons=QHBoxLayout();self.use_button=QPushButton('Use this session');self.use_button.clicked.connect(self.check_session);self.use_button.setEnabled(False)
        self.disconnect_button=QPushButton('Start fresh sign-in');self.disconnect_button.clicked.connect(self.disconnect)
        buttons.addWidget(self.use_button);buttons.addWidget(self.disconnect_button);layout.addLayout(buttons)
        self.check=None;self.loaded=False
        self.restore_deadline=time.monotonic()+5
        self.page.loadFinished.connect(lambda ok:self.use_button.setEnabled(ok))
        self.restore_timer=QTimer(self);self.restore_timer.setSingleShot(True)
        self.restore_timer.timeout.connect(self.wait_for_cookies);self.restore_timer.start(100)
        self.reload_timer=QTimer(self);self.reload_timer.setSingleShot(True)
        self.reload_timer.timeout.connect(lambda:self.view.setUrl(QUrl('https://rhythmverse.co/cp/login')))

    def wait_for_cookies(self):
        if self.restoring and time.monotonic()>self.restore_deadline:
            self.message.setText('The old session could not be restored. Click Start fresh sign-in.');return
        if self.restoring:
            self.restore_timer.start(100);return
        self.loaded=True;self.view.setUrl(QUrl('https://rhythmverse.co/cp/login'))

    def check_session(self):
        if self.check and self.check.isRunning():return
        self.use_button.setEnabled(False);self.disconnect_button.setEnabled(False)
        self.message.setText('Checking that this browser session also works in the downloader…')
        self.snapshot=account.clean_rows(list(self.rows.values()))
        self.check=SessionCheck(self.snapshot,self);self.check.finished.connect(lambda:self.checked_session(*self.check.result));self.check.start()

    def checked_session(self,valid,error):
        self.use_button.setEnabled(True);self.disconnect_button.setEnabled(True)
        if not valid:
            self.message.setText(error or 'Rhythmverse still reports signed out. Finish sign-in below; this window will stay open.');return
        try:account.store(self.snapshot)
        except Exception:self.message.setText('The session works, but it could not be securely saved. Please retry.');return
        self.accept()

    def cancel_passkey(self,request):
        request.cancel()
        self.message.setText('Passkey request cancelled. Use your Rhythmverse username/password, or another sign-in method offered by the site.')

    def cookie_added(self,c):
        domain=c.domain()
        if not account.permitted(domain):return
        row=dict(name=bytes(c.name()).decode('utf-8'),value=bytes(c.value()).decode('utf-8'),domain=domain,path=c.path() or '/',http_only=c.isHttpOnly(),secure=c.isSecure(),expires=None if c.isSessionCookie() else c.expirationDate().toSecsSinceEpoch())
        self.rows[(row['name'],domain,row['path'])]=row
        if hasattr(self,'restoring'):self.restoring.discard((row['name'],domain,row['path']))

    def cookie_removed(self,c):
        key=(bytes(c.name()).decode('utf-8'),c.domain(),c.path() or '/')
        current=self.rows.get(key)
        if current and current['value']==bytes(c.value()).decode('utf-8'):self.rows.pop(key,None)

    def disconnect(self):
        self.cookies.deleteAllCookies();self.rows.clear();self.restoring.clear();account.forget()
        self.message.setText('Starting a clean sign-in. Enter the email and password that work in Chrome.')
        self.restore_timer.stop();self.reload_timer.start(500)

    def done(self,result):
        if self.check and self.check.isRunning():self.message.setText('Please wait for the account check to finish.');return
        self.restore_timer.stop();self.reload_timer.stop();self.view.stop();super().done(result)
