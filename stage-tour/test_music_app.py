import os,unittest,tempfile,uuid,time,subprocess,sys
from pathlib import Path
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QCoreApplication,Qt
if QApplication.instance() is None:QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
from music_app import MusicWindow,InstanceServer,forward
import catalog

class MusicAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def test_unified_tabs_and_local_instance_handoff(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(catalog,'STATE',Path(tmp)):
            window=MusicWindow();self.assertEqual(window.tabs.count(),4)
            self.assertIs(window.importer.parentWidget().parentWidget(),window.tabs)
            server=InstanceServer('test-music-'+uuid.uuid4().hex,window)
            with patch.object(window,'handle_request') as handle:
                name=server.server.serverName()
                code="from PySide6.QtCore import QCoreApplication;from music_app import forward;import sys;app=QCoreApplication([]);sys.exit(0 if forward(sys.argv[1],{'query':'Fixture Artist'}) else 1)"
                child=subprocess.Popen([sys.executable,'-c',code,name],cwd=Path(__file__).resolve().parent,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                deadline=time.monotonic()+8
                while time.monotonic()<deadline:
                    self.app.processEvents()
                    if handle.called and child.poll() is not None:break
                    time.sleep(.01)
                out,err=child.communicate(timeout=2);self.assertEqual(child.returncode,0,err.decode())
                handle.assert_called_once_with({'query':'Fixture Artist'})
            server.server.close();window.close()
    def test_import_button_selects_same_window_tab(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(catalog,'STATE',Path(tmp)):
            window=MusicWindow();window.catalog.manual_button.click()
            self.assertIs(window.tabs.currentWidget(),window.importer);window.close()

    def test_update_requires_restart_before_new_download_work(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(catalog,'STATE',Path(tmp)):
            window=MusicWindow();path=next(iter(window.source_versions));window.source_versions[path]-=1
            window.check_for_update();self.assertTrue(window.catalog.restart_required)
            with patch.object(window.catalog,'start') as start:
                window.catalog.begin_queue([{'id':'fixture'}]);start.assert_not_called()
            self.assertIn('reopen',window.catalog.message.text());window.close()

class QueueTests(unittest.TestCase):
    def test_one_failed_download_does_not_stop_other_songs_or_repeat_history(self):
        rows=[{'id':'one','artist':'Fixture','title':'One'},{'id':'two','artist':'Fixture','title':'Two'}]
        with tempfile.TemporaryDirectory() as tmp,patch.object(catalog,'add',side_effect=[ValueError('Missing file'),'packet']):
            reports,remaining=catalog.run_queue(rows,state=tmp)
            self.assertEqual(remaining,0);self.assertEqual(len(reports),2)
            self.assertTrue(reports[0].startswith('Needs attention:'));self.assertTrue(reports[1].startswith('Installed:'))
            self.assertEqual(catalog.run_queue([],state=tmp),([],0))
    def test_cancel_and_resume_retains_pending_items(self):
        rows=[{'id':'one','artist':'Fixture','title':'One'},{'id':'two','artist':'Fixture','title':'Two'}]
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def add(row,*args):calls.append(row['id']);return 'packet'
            with patch.object(catalog,'add',side_effect=add):
                reports,remaining=catalog.run_queue(rows,cancel=lambda:len(calls)==1,state=tmp)
                self.assertEqual(remaining,1);self.assertEqual(calls,['one'])
                reports,remaining=catalog.run_queue([],state=tmp)
                self.assertEqual(remaining,0);self.assertEqual(calls,['one','two'])
    def test_cancelled_active_item_is_not_marked_complete(self):
        rows=[{'id':'one','artist':'Fixture','title':'One'}]
        with tempfile.TemporaryDirectory() as tmp,patch.object(catalog,'add',side_effect=InterruptedError('fixture cancelled')):
            reports,remaining=catalog.run_queue(rows,state=tmp)
            self.assertEqual((reports,remaining),([],1))

if __name__=='__main__':unittest.main()
