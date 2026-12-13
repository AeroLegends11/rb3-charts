import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import catalog

def row(id='a',**kw):
    return dict(dict(id=id,title='Holiday',artist='Green Day',author='A',format='rb3xbox',downloads=10,duration=200,url='https://rhythmverse.co/download/test',page='https://rhythmverse.co/songfile/test',guitar=True,unavailable=False),**kw)

class CatalogTests(unittest.TestCase):
    def test_missing_download_has_actionable_error(self):
        import urllib.error
        with tempfile.TemporaryDirectory() as tmp,patch('catalog.check_url'),patch('urllib.request.build_opener') as opener:
            opener.return_value.open.side_effect=urllib.error.HTTPError('https://rhythmverse.co/download/test',404,'Not Found',{},None)
            with self.assertRaisesRegex(ValueError,'missing or was removed'):catalog.download(row(),state=tmp)

    def test_missing_link_does_not_hide_downloadable_alternative(self):
        rows=[row('missing',downloads=9999,url='https://rhythmverse.co/none'),row('working',downloads=5)]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual([r['id'] for r in catalog.select_rows(rows,state=tmp)],['working'])
        self.assertIn('No download',catalog.support(rows[0]))

    def test_installed_release_does_not_display_an_old_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog.save(catalog.release_path(row(),tmp)/'state.json',{'error':'Old failure'})
            selected=catalog.select_rows([row()],installed=[dict(catalog={'file_id':'a'},artist='Green Day',title='Holiday')],state=tmp)
            self.assertEqual(selected[0]['status'],'Installed');self.assertEqual(selected[0]['error'],'')
    def test_download_url_encodes_spaces_unicode_without_double_encoding(self):
        url='https://rhythmverse.co/download/Bowling for Soup - 1985/%C3%A9?name=caf\u00e9 song&token=a%2Fb+c'
        result=catalog.encode_download_url(url)
        self.assertIn('Bowling%20for%20Soup%20-%201985/%C3%A9',result)
        self.assertIn('name=caf%C3%A9%20song&token=a%2Fb+c',result)
        self.assertEqual(catalog.encode_download_url(result),result)
        with self.assertRaises(ValueError):catalog.encode_download_url('https://rhythmverse.co/a\nb')

    def test_popularity_filters_before_grouping_preserves_versions(self):
        rows=[row('a'),row('b',downloads=50),row('c',downloads=100,url='https://marketplace.xbox.com/item'),row('d',title='Holiday (Live)',downloads=12)]
        with tempfile.TemporaryDirectory() as tmp:
            selected=catalog.select_rows(rows,artist='greenday',state=tmp)
            self.assertEqual({r['id'] for r in selected},{'b','d'})
            self.assertEqual(len(catalog.select_rows(rows,popular=False,state=tmp)),3)
            self.assertEqual(len(rows),4)
    def test_zero_unknown_nan_durations_and_missing_guitar(self):
        rows=[catalog.normalize({'file':{'file_id':str(i),'song_length':n,'gameformat':'rb3xbox'}}) for i,n in enumerate((0,None,'NaN',-5))]
        self.assertEqual(catalog.select_rows(rows,available=False),[])
        self.assertTrue(catalog.support(row(guitar=False)))
    def test_installed_is_release_identity_not_title(self):
        installed=[dict(catalog={'file_id':'a'},artist='Green Day',title='Holiday')]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(catalog.status(row(),installed,tmp),'Installed')
            self.assertEqual(catalog.status(row('b'),installed,tmp),'Other/local version installed')
            self.assertEqual(catalog.status(row('c',title='Other'),installed,tmp),'Not downloaded')
    def test_download_removed_reconciles_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'source.con';p.write_bytes(b'CON test')
            catalog.save(catalog.release_path(row(),tmp)/'state.json',{'download':str(p),'sha256':catalog.digest(p)})
            self.assertEqual(catalog.status(row(),[],tmp),'Downloaded');p.unlink()
            self.assertEqual(catalog.status(row(),[],tmp),'Not downloaded')
    def test_private_redirects_and_invalid_urls_rejected(self):
        for url in ('file:///tmp/x','https://user:password@example.com/x','http://localhost/x'):
            with self.assertRaises(ValueError):catalog.check_url(url)
    def test_search_paginates_deduplicates_caches_and_aliases(self):
        class Reply:
            def __init__(self,page):self.page=page
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,*args):return json.dumps({'status':'success','data':{'records':{'total_filtered':2},'songs':[{'file':{'file_id':self.page,'song_length':10}}]}}).encode()
        with tempfile.TemporaryDirectory() as tmp,patch('urllib.request.urlopen',side_effect=[Reply('a'),Reply('b')]) as call,patch('time.sleep'):
            r=catalog.search('Green Day',state=tmp)
            self.assertTrue(r['complete']);self.assertEqual(len(r['rows']),2);self.assertEqual(call.call_count,2)
            self.assertIn(b'text=Green+Day',call.call_args_list[0].args[0].data)
            self.assertEqual(catalog.search('Green Day',state=tmp),r);self.assertEqual(call.call_count,2)
    def test_cancelled_search_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InterruptedError):catalog.search('test',cancel=lambda:True,state=tmp)
            self.assertFalse(list(Path(tmp).rglob('*.json')))
    def test_download_rejects_html_and_cleans_partial(self):
        class Reply:
            headers={'Content-Type':'text/html'};url='https://rhythmverse.co/download/test'
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,*args):return b'<html>login</html>'
        with tempfile.TemporaryDirectory() as tmp,patch('catalog.check_url'),patch('urllib.request.build_opener') as opener:
            opener.return_value.open.return_value=Reply()
            with self.assertRaisesRegex(ValueError,'web page instead of a chart'):catalog.download(row(),state=tmp)
            self.assertFalse(list(Path(tmp).rglob('*.partial')))
    def test_download_magic_and_cache(self):
        import io
        class Reply(io.BytesIO):
            headers={'Content-Type':'application/octet-stream'}
            url='https://rhythmverse.co/download/test'
        with tempfile.TemporaryDirectory() as tmp,patch('catalog.check_url'),patch('urllib.request.build_opener') as opener:
            opener.return_value.open.return_value=Reply(b'CON fixture')
            p=catalog.download(row(),state=tmp)
            self.assertEqual(p.read_bytes(),b'CON fixture')
            self.assertEqual(catalog.download(row(),state=tmp),p)
            self.assertEqual(opener.return_value.open.call_count,1)
    def test_real_import_pipeline_links_identity_and_does_not_repeat(self):
        import mido,numpy as np,soundfile as sf
        from settings import rb3_root
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);game=root/"game";game.mkdir();(game/"StageTour.exe").touch()
            dest=game/"BepInEx/plugins/RB3Bridge";dest.mkdir(parents=True);(dest/"StageTourBridge.dll").touch()
            source=root/"fixture";source.mkdir()
            midi=mido.MidiFile();track=mido.MidiTrack();midi.tracks.append(track)
            track.append(mido.MetaMessage('track_name',name='PART GUITAR'))
            track.append(mido.Message('note_on',note=96,velocity=100,time=480))
            track.append(mido.Message('note_off',note=96,time=60));midi.save(source/"notes.mid")
            (source/"song.ini").write_text('[song]\nname = Fixture\nartist = Test Band\ncharter = Fixture Author\n')
            sf.write(source/"song.wav",np.ones(16000)*.1,8000)
            r=row('fixture',artist='Test Band',title='Fixture')
            with patch.dict(os.environ,{'STAGE_TOUR_ROOT':str(game)}),patch('catalog.download',return_value=source) as download:
                packet=catalog.add(r,progress=lambda _:None,state=root/"state",output=root/"prepared")
                prepared=Path(catalog.read(catalog.release_path(r,root/"state")/'state.json')['prepared'])
                self.assertEqual(prepared.parent,root/'prepared')
                before=(dest/'Songs'/packet/'song.json').read_bytes()
                self.assertEqual(catalog.status(r,catalog.installed_index(game),root/"state"),'Installed')
                self.assertEqual(catalog.add(r,progress=lambda _:None,state=root/"state"),packet)
                self.assertEqual(download.call_count,1)
                self.assertEqual((dest/'Songs'/packet/'song.json').read_bytes(),before)
                (dest/'Songs'/packet/'audio.wav').write_bytes(b'corrupt')
                self.assertFalse(catalog.installed_index(game))

    def test_generic_artist_aliases_and_update_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog.save(Path(tmp)/'cache/artists.json',{'rows':[row(artist='Foo Fighters')]})
            class Reply:
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def read(self,*args):return b'{"status":"success","data":{"records":{"total_filtered":0},"songs":[]}}'
            with patch('urllib.request.urlopen',return_value=Reply()) as call:
                catalog.search('foofighters',state=tmp)
                self.assertIn(b'text=Foo+Fighters',call.call_args.args[0].data)
            local=[dict(id='p',catalog={'file_id':'a','updated':'old'},artist='Green Day',title='Holiday')]
            self.assertEqual(catalog.status(row(updated='new'),local,tmp),'Update available')

    def test_qt_filtering_keeps_row_identity_after_sort(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from catalog_dialog import CatalogDialog
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp,patch.object(catalog,'STATE',Path(tmp)):
            dialog=CatalogDialog();dialog.rows=[row('a'),row('b',title='American Idiot')];dialog.complete=True;dialog.set_choices();dialog.render()
            self.assertEqual(dialog.table.rowCount(),2)
            dialog.table.selectRow(0)
            self.assertEqual(dialog.selected()[0]['id'],dialog.table.item(0,0).data(256)['id'])
            dialog.close()

class DownloadDiagnosticsTests(unittest.TestCase):
    def test_drive_quota_is_not_reported_as_rhythmverse_login(self):
        message=catalog.download_page_error('https://drive.usercontent.google.com/download','<title>Google Drive - Quota exceeded</title>')
        self.assertIn('quota exceeded',message)
        self.assertIn('Try another version',message)

    def test_external_html_does_not_claim_rhythmverse_authentication(self):
        message=catalog.download_page_error('https://notrhythmverse.co/file','<html>Unavailable</html>')
        self.assertNotIn('open Rhythmverse account',message)

if __name__=='__main__':unittest.main()
