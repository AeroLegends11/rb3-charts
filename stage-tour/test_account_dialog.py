import os,time,unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtCore import QCoreApplication,Qt,QEvent
from PySide6.QtWidgets import QApplication,QDialog
if QApplication.instance() is None:QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
from rhythmverse_account_dialog import AccountDialog,restore_cookie
import rhythmverse_account as account

class AccountDialogTests(unittest.TestCase):
    def setUp(self):
        diagnostics=patch.object(account,'diagnostic');diagnostics.start();self.addCleanup(diagnostics.stop)
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def spin(self,condition,seconds=5):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            self.app.processEvents()
            if condition():return
            time.sleep(.01)
        self.fail('Qt operation did not finish')
    def dispose(self,d):
        d.close();d.page.deleteLater();d.view.deleteLater();d.profile.deleteLater();d.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
    def test_host_cookie_restore_and_success_wait_for_thread_completion(self):
        fixture=dict(name='test_session',value='synthetic-fixture',domain='rhythmverse.co',path='/',expires=None)
        with patch.object(account,'load',return_value=[fixture]),patch.object(account,'store') as save,patch.object(account,'verify',return_value=True),patch.object(AccountDialog,'wait_for_cookies'):
            d=AccountDialog();d.show();self.spin(lambda:not d.restoring)
            self.assertEqual(len(d.rows),1);self.assertEqual(next(iter(d.rows))[1],'rhythmverse.co');save.assert_not_called()
            d.check_session();self.spin(lambda:d.result()==QDialog.DialogCode.Accepted)
            self.assertFalse(d.check.isRunning());save.assert_called_once();self.dispose(d)
    def test_failed_verification_stays_open_and_does_not_save(self):
        with patch.object(account,'load',return_value=[]),patch.object(account,'store') as save,patch.object(account,'verify',return_value=False),patch.object(AccountDialog,'wait_for_cookies'):
            d=AccountDialog();d.show();d.check_session();self.spin(lambda:d.check.isFinished() and d.use_button.isEnabled())
            self.assertTrue(d.isVisible());self.assertIn('signed out',d.message.text());save.assert_not_called();self.dispose(d)
    def test_late_removal_does_not_remove_replacement(self):
        with patch.object(account,'load',return_value=[]),patch.object(AccountDialog,'wait_for_cookies'):
            d=AccountDialog()
            old=restore_cookie(dict(name='test',value='old-fixture',domain='.rhythmverse.co',path='/'))
            new=restore_cookie(dict(name='test',value='new-fixture',domain='.rhythmverse.co',path='/'))
            d.cookie_added(new);d.cookie_removed(old)
            self.assertEqual(len(d.rows),1);self.dispose(d)
    def test_legacy_scope_cleanup(self):
        rows=[dict(name='rhythmverse_session',value='old-fixture',domain='.rhythmverse.co',path='/'),dict(name='rhythmverse_session',value='new-fixture',domain='rhythmverse.co',path='/')]
        self.assertEqual(len(account.clean_rows(rows)),1)
        self.assertEqual(restore_cookie(account.clean_rows(rows)[0]).domain(),'')

if __name__=='__main__':unittest.main()
