"""Windows-protected, explicitly connected Rhythmverse session. Never logs cookies."""
import base64,ctypes,http.cookiejar,json,os,re,tempfile,time,urllib.request,urllib.parse,urllib.error,socket,ssl
from pathlib import Path
AUTH=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'StageTourCompanion'/'rhythmverse-session.bin'

class Blob(ctypes.Structure):
    _fields_=[('size',ctypes.c_uint32),('data',ctypes.POINTER(ctypes.c_ubyte))]

def crypt(data,decrypt=False):
    if os.name!='nt':raise RuntimeError('Persistent account sessions require Windows protection.')
    buf=(ctypes.c_ubyte*len(data)).from_buffer_copy(data);src=Blob(len(data),buf);out=Blob()
    api=ctypes.WinDLL('crypt32',use_last_error=True)
    fn=api.CryptUnprotectData if decrypt else api.CryptProtectData
    fn.argtypes=[ctypes.POINTER(Blob),ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint32,ctypes.POINTER(Blob)];fn.restype=ctypes.c_int
    if not fn(ctypes.byref(src),None,None,None,None,1,ctypes.byref(out)):raise RuntimeError('Windows could not unlock the saved Rhythmverse session. Sign in again.')
    free=ctypes.WinDLL('kernel32').LocalFree;free.argtypes=[ctypes.c_void_p];free.restype=ctypes.c_void_p
    try:return ctypes.string_at(out.data,out.size)
    finally:free(out.data)

def permitted(domain):return domain.lstrip('.').lower() in ('rhythmverse.co','www.rhythmverse.co')

def clean_rows(rows):
    rows=[r for r in rows if not r.get('expires') or r['expires']>time.time()]
    # Older builds restored host-only cookies as domain cookies. Prefer the
    # site's real host-only authentication cookies over those stale duplicates.
    hosts={(r['name'],r.get('path') or '/') for r in rows if r.get('domain')=='rhythmverse.co' and r['name'] in ('rhythmverse_session','XSRF-TOKEN')}
    return [r for r in rows if not (r.get('domain')=='.rhythmverse.co' and (r['name'],r.get('path') or '/') in hosts)]

def load(path=AUTH):
    if not Path(path).exists():return []
    return clean_rows(json.loads(crypt(Path(path).read_bytes(),True)))

def store(rows,path=AUTH):
    rows=[r for r in clean_rows(rows) if permitted(r.get('domain','')) and (not r.get('expires') or r['expires']>time.time())]
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=crypt(json.dumps(rows).encode())
    fd,name=tempfile.mkstemp(dir=path.parent,prefix='session-',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:f.write(data)
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

class Policy(http.cookiejar.DefaultCookiePolicy):
    def return_ok(self,cookie,request):
        p=urllib.parse.urlsplit(request.full_url)
        return p.scheme=='https' and permitted(p.hostname or '') and permitted(cookie.domain) and super().return_ok(cookie,request)
    def set_ok(self,cookie,request):
        return urllib.parse.urlsplit(request.full_url).scheme=='https' and permitted(cookie.domain) and super().set_ok(cookie,request)

def jar(rows=None):
    result=http.cookiejar.CookieJar(policy=Policy())
    for r in load() if rows is None else clean_rows(rows):
        if not permitted(r['domain']):continue
        domain=r['domain'];expires=r.get('expires')
        result.set_cookie(http.cookiejar.Cookie(0,r['name'],r['value'],None,False,domain,domain.startswith('.'),domain.startswith('.'),r.get('path') or '/',True,True,expires,not bool(expires),None,None,{'HttpOnly':None} if r.get('http_only') else {},False))
    return result

def opener(*handlers):return urllib.request.build_opener(*handlers,urllib.request.HTTPCookieProcessor(jar()))

def diagnostic(event,**fields):
    """Local verification outcomes only: never URLs, headers, cookies or bodies."""
    allowed={k:v for k,v in fields.items() if k in ('endpoint','status','error_type','authenticated')}
    try:
        path=AUTH.with_name('account-check.log');path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'),event=event,**allowed))+'\n')
    except OSError:pass

def verify(rows=None):
    client=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar(rows)))
    failure=None;received=False
    # The public landing page has no account menu, and /cp is not a valid
    # dashboard for every account. The actual catalog renders the account menu.
    for path in ('/songfiles/game',):
        req=urllib.request.Request('https://rhythmverse.co'+path,headers={'User-Agent':'StageTourCompanion/0.3'})
        try:
            with client.open(req,timeout=15) as r:
                final=r.geturl() if hasattr(r,'geturl') else req.full_url
                page=r.read(2*1024*1024).decode('utf-8',errors='replace')
            received=True
            valid=authenticated_page(final,page)
            diagnostic('page_checked',endpoint=path,authenticated=valid)
            if valid:return True
        except (urllib.error.URLError,TimeoutError,OSError) as exc:
            failure=exc
            diagnostic('page_failed',endpoint=path,status=getattr(exc,'code',None),error_type=type(exc).__name__)
    if failure is not None and not received:raise failure
    if failure is not None:raise failure
    return False

def authenticated_page(url,page):
    final=urllib.parse.urlsplit(url)
    if final.scheme!='https' or not permitted(final.hostname or '') or final.path.rstrip('/') in ('/login','/cp/login'):return False
    for target in re.findall(r'(?:href|action)\s*=\s*["\']([^"\']+)["\']',page,re.I):
        link=urllib.parse.urlsplit(urllib.parse.urljoin(url,target))
        if link.scheme=='https' and permitted(link.hostname or '') and link.path.rstrip('/') in ('/logout','/cp/logout'):return True
    return False

def verification_error(exc):
    # Never expose exception URLs, response bodies, headers or cookie values.
    if isinstance(exc,urllib.error.HTTPError):
        return f'Rhythmverse rejected the downloader account check (HTTP {exc.code}). Your browser login may still work. Retry Use this session; signing in again may not resolve a server error.'
    reason=getattr(exc,'reason',exc)
    if isinstance(reason,(TimeoutError,socket.timeout)):return 'The downloader account check timed out. Your browser stays open; retry Use this session.'
    if isinstance(reason,ssl.SSLError):return 'The downloader could not verify the secure connection to Rhythmverse. No session was saved.'
    if isinstance(reason,socket.gaierror):return 'The downloader could not resolve Rhythmverse’s address. Check the connection and retry Use this session.'
    if isinstance(exc,RuntimeError):return 'The account pages did not consistently confirm sign-in. Retry Use this session.'
    return f'The downloader account check failed ({type(exc).__name__}). Your browser session is still open; retry Use this session.'

def forget():
    if AUTH.exists():AUTH.unlink()
