import os,tempfile,unittest,urllib.request
from pathlib import Path
from unittest.mock import patch
import rhythmverse_account as a

class AccountTests(unittest.TestCase):
    def setUp(self):
        diagnostics=patch.object(a,'diagnostic');diagnostics.start();self.addCleanup(diagnostics.stop)
    def test_passkey_preference_cancels_only_public_key_requests(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from PySide6.QtQml import QJSEngine
        from rhythmverse_account_dialog import PASSKEY_SCRIPT
        app=QApplication.instance() or QApplication([]);engine=QJSEngine()
        engine.evaluate("var navigator={credentials:{get:function(){return 'password-ok'},create:function(){return 'create-ok'}}}; var Promise={reject:function(e){return e.name}};function DOMException(message,name){this.name=name;}")
        result=engine.evaluate(PASSKEY_SCRIPT);self.assertFalse(result.isError())
        self.assertEqual(engine.evaluate("navigator.credentials.get({publicKey:{}})").toString(),'NotAllowedError')
        self.assertEqual(engine.evaluate("navigator.credentials.create({publicKey:{}})").toString(),'NotAllowedError')
        self.assertEqual(engine.evaluate("navigator.credentials.get({password:true})").toString(),'password-ok')

    def test_windows_encrypted_roundtrip_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'session.bin'
            a.store([dict(name='session',value='fixture-secret',domain='.rhythmverse.co',path='/',expires=None),dict(name='bad',value='not-ours',domain='google.com')],p)
            self.assertNotIn(b'fixture-secret',p.read_bytes());self.assertNotIn(b'not-ours',p.read_bytes())
            rows=a.load(p);self.assertEqual(len(rows),1);self.assertEqual(rows[0]['value'],'fixture-secret')
    def test_cookies_never_sent_to_external_redirect_or_plain_http(self):
        jar=a.jar([dict(name='session',value='fixture',domain='.rhythmverse.co',path='/',expires=None)])
        for url,allowed in [('https://rhythmverse.co/download/file',True),('https://drive.google.com/file',False),('http://rhythmverse.co/download/file',False),('https://rhythmverse.co.evil.example/',False),('https://evil.rhythmverse.co/',False)]:
            r=urllib.request.Request(url);jar.add_cookie_header(r);self.assertEqual(r.has_header('Cookie'),allowed,url)
    def test_expired_cookie_omitted(self):
        jar=a.jar([dict(name='session',value='fixture',domain='.rhythmverse.co',path='/',expires=1)])
        r=urllib.request.Request('https://rhythmverse.co/');jar.add_cookie_header(r);self.assertFalse(r.has_header('Cookie'))
    def test_verify_does_not_confuse_anonymous_session_with_login(self):
        import io
        for page,want in [(b'<a href="/login">Login</a>',False),(b'<form action="https://rhythmverse.co/logout" method="post">',True)]:
            with patch('urllib.request.build_opener') as opener:
                opener.return_value.open.side_effect=lambda *args,**kwargs:io.BytesIO(page)
                self.assertEqual(a.verify([]),want)

    def test_checks_catalog_account_menu_instead_of_control_panel(self):
        import io
        with patch('urllib.request.build_opener') as opener:
            opener.return_value.open.return_value=io.BytesIO(b'<form action="/cp/logout">')
            self.assertTrue(a.verify([]))
            self.assertEqual(opener.return_value.open.call_args.args[0].full_url,'https://rhythmverse.co/songfiles/game')
            self.assertEqual(opener.return_value.open.call_count,1)

    def test_logout_link_must_belong_to_rhythmverse(self):
        self.assertFalse(a.authenticated_page('https://rhythmverse.co/','<a href="https://example.com/logout">'))
        self.assertFalse(a.authenticated_page('https://rhythmverse.co/cp/login','<a href="/logout">'))
        self.assertTrue(a.authenticated_page('https://rhythmverse.co/','<form action = "/logout">'))

    def test_catalog_failure_preserves_http_status_for_diagnosis(self):
        import io,urllib.error
        with patch('urllib.request.build_opener') as opener:
            opener.return_value.open.side_effect=urllib.error.HTTPError('https://rhythmverse.co/songfiles/game',403,'Forbidden',{},None)
            with self.assertRaises(urllib.error.HTTPError) as result:a.verify([])
            self.assertEqual(result.exception.code,403)

    def test_http_error_reports_status_without_private_url(self):
        import urllib.error
        message=a.verification_error(urllib.error.HTTPError('https://rhythmverse.co/?secret=fixture',403,'fixture-secret',{},None))
        self.assertIn('403',message);self.assertNotIn('fixture',message);self.assertNotIn('secret=',message)

if __name__=='__main__':unittest.main()
