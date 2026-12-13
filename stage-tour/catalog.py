"""Rhythmverse catalog, local release status and bounded download/import pipeline."""
from pathlib import Path
import hashlib, html, json, math, os, re, socket, ipaddress, time, unicodedata, uuid
import urllib.request, urllib.parse
from settings import game_root

ROOT=Path(__file__).resolve().parent
STATE=ROOT/'catalog-state'
API='https://rhythmverse.co/api/all/songfiles/search/live'
MAX_BYTES=2*1024**3

def key(text):
    return ''.join(c for c in unicodedata.normalize('NFKD',str(text)).casefold() if c.isalnum())

def number(value):
    try:
        n=float(value)
        return n if math.isfinite(n) and n>=0 else 0
    except (TypeError,ValueError):return 0

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temp,path)

def read(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {} if default is None else default

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def release_path(row,state=STATE):
    return Path(state)/'releases'/hashlib.sha256(row['id'].encode()).hexdigest()

def normalize(item):
    f=item.get('file') or {};s=item.get('data') or {};author=f.get('author') or {}
    title=f.get('file_title') or s.get('title') or '';artist=f.get('file_artist') or s.get('artist') or ''
    url=urllib.parse.urljoin('https://rhythmverse.co',f.get('download_url') or '') if f.get('download_url') else ''
    guitar=(f.get('difficulties') or {}).get('guitar') or {}
    return dict(id=str(f.get('file_id') or ''),song_id=str(s.get('song_id') or ''),title=title,artist=artist,
                author=f.get('charter') or author.get('name') or 'Unknown charter',format=f.get('gameformat') or '',
                downloads=int(number(f.get('downloads'))),duration=number(f.get('song_length') or s.get('song_length')),
                url=url,page=f.get('file_url_full') or '',updated=(f.get('file_updated') if f.get('file_updated') and not str(f.get('file_updated')).startswith('0000') else f.get('update_date') or f.get('record_updated') or ''),
                guitar=bool(guitar.get('x')) if guitar else number(f.get('diff_guitar'))>0,
                unavailable=bool(f.get('deleted') or f.get('retired') or f.get('hidden')))

def support(row):
    if row.get('unavailable'):return 'Unavailable release'
    if not row.get('guitar'):return 'No Expert guitar listed'
    if row.get('format') not in ('rb3xbox','ch','clonehero','chpc','ps','phase_shift','pspc'):return 'Format needs manual import'
    parsed=urllib.parse.urlsplit(row.get('url',''))
    host=parsed.hostname or ''
    if not host:return 'No download link'
    if host in ('rhythmverse.co','www.rhythmverse.co') and parsed.path.strip('/').casefold() in ('','none','null','undefined'):
        return 'No download file supplied by this listing; choose another version'
    if host=='drive.google.com' and '/folders/' in row.get('url',''):return 'Google Drive folder: manual download required'
    if host.endswith(('xbox.com','playstation.com','steampowered.com')):return 'Store listing, not a custom download'
    if host not in ('rhythmverse.co','www.rhythmverse.co','dl.c3universe.com','www.mediafire.com','mediafire.com','drive.google.com','drive.usercontent.google.com') and not host.endswith(('.mediafire.com','.googleusercontent.com')):
        return 'External host: open source page'
    return ''

def search(query,progress=lambda x:None,cancel=lambda:False,state=STATE,refresh=False):
    query=query.strip()
    if not query:raise ValueError('Enter an artist or song title.')
    # Resolve punctuation/spacing variants for every previously seen artist.
    # Unknown artists still go directly to the provider's general search.
    for cached in (Path(state)/'cache').glob('*.json'):
        match=next((r['artist'] for r in read(cached).get('rows',[]) if key(r.get('artist',''))==key(query)),None)
        if match:query=match;break
    cache=Path(state)/'cache'/(hashlib.sha256(query.casefold().encode()).hexdigest()+'.json')
    prior=read(cache)
    if not refresh and prior and time.time()-prior.get('time',0)<86400:return prior
    rows={};complete=False;total=0
    for page in range(1,51):
        if cancel():raise InterruptedError('Search cancelled.')
        body=urllib.parse.urlencode(dict(text=query,data_type='full',records=100,page=page)).encode()
        req=urllib.request.Request(API,data=body,headers={'User-Agent':'StageTourCompanion/0.3','Accept':'application/json'})
        with urllib.request.urlopen(req,timeout=30) as r:
            raw=r.read(16*1024*1024+1)
        if len(raw)>16*1024*1024:raise ValueError('Catalog response too large.')
        data=json.loads(raw)
        if data.get('status')!='success':raise ValueError('Rhythmverse search failed.')
        data=data['data'];batch=data.get('songs') or [];total=int(number(data.get('records',{}).get('total_filtered')))
        before=len(rows)
        for item in batch:
            row=normalize(item)
            if row['id']:rows[row['id']]=row
        progress(f'Found {len(rows)} of {total} catalog versions…')
        if len(rows)>=total or not batch:complete=True;break
        if len(rows)==before:break
        # Polite sequential requests; cancellation remains responsive.
        for _ in range(10):
            if cancel():raise InterruptedError('Search cancelled.')
            time.sleep(.1)
    result=dict(time=time.time(),query=query,rows=list(rows.values()),total=total,complete=complete)
    save(cache,result);return result

_verified=set()

def installed_index(game=None):
    try:root=Path(game) if game else game_root()
    except ValueError:return []
    found=[]
    for p in (root/'BepInEx/plugins/RB3Bridge/Songs').glob('*/song.json'):
        if p.parent.name.startswith('.'):continue
        r=read(p)
        if number(r.get('duration'))<1 or not r.get('notes') or not (p.parent/'audio.wav').is_file():continue
        # Verify bytes before showing an installation as ready. Cache only while
        # the manifest/audio stat fingerprints are unchanged.
        try:
            audio=p.parent/'audio.wav';stamp=(str(p),p.stat().st_mtime_ns,audio.stat().st_mtime_ns,audio.stat().st_size)
            if stamp not in _verified:
                if digest(audio)!=r.get('audio_sha256'):continue
                import soundfile as sf
                info=sf.info(audio)
                if info.frames/info.samplerate<1:continue
                _verified.add(stamp)
        except (OSError,ValueError,RuntimeError):continue
        found.append(dict(id=r.get('id'),artist=r.get('artist',''),title=r.get('title',''),author=r.get('charter') or 'RB3 Charts local export',
                          duration=r['duration'],difficulty_rating=r.get('difficulty_rating',{}),packet=str(p.parent),catalog=r.get('catalog_source') or {},original_hash=(r.get('import_provenance') or {}).get('original_sha256')))
    return found

def status(row,installed,state=STATE):
    matches=[p for p in installed if p['catalog'].get('file_id')==row['id']]
    if matches:
        return 'Update available' if row.get('updated') and any(p['catalog'].get('updated')!=row['updated'] for p in matches) else 'Installed'
    record=read(release_path(row,state)/'state.json')
    file=Path(record.get('download') or '__missing__')
    if record.get('error'):return 'Downloaded — needs attention' if file.is_file() else 'Needs attention'
    if file.is_file():
        if any(p.get('original_hash')==record.get('sha256') for p in installed):return 'Installed'
        return 'Downloaded'
    if any(key(p['artist'])==key(row['artist']) and key(p['title'])==key(row['title']) for p in installed):return 'Other/local version installed'
    return 'Not downloaded'

def select_rows(rows,artist='',author='',popular=True,available=True,installed_only=False,installed=(),state=STATE):
    result=[]
    for source in rows:
        r=dict(source)
        if r['duration']<1:continue
        if artist and key(r['artist'])!=key(artist):continue
        if author and key(r['author'])!=key(author):continue
        r['reason']=support(r);r['status']=status(r,installed,state)
        r['error']='' if r['status']=='Installed' else read(release_path(r,state)/'state.json').get('error','')
        local=next((p for p in installed if p['catalog'].get('file_id')==r['id']),None)
        if local:r['difficulty_rating']=local.get('difficulty_rating',{})
        if available and r['reason']:continue
        if installed_only and r['status']!='Installed':continue
        result.append(r)
    if popular:
        groups={}
        for r in result:
            group=(key(r['artist']),key(r['title']))
            if group not in groups or (r['downloads'],r['id'])>(groups[group]['downloads'],groups[group]['id']):groups[group]=r
        result=list(groups.values())
    return sorted(result,key=lambda r:(key(r['artist']),key(r['title']),-r['downloads'],r['id']))

class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        newurl=encode_download_url(newurl)
        check_url(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def encode_download_url(url):
    if any(ord(c)<32 or ord(c)==127 for c in url):raise ValueError('Control characters in download URL.')
    p=urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((p.scheme,p.netloc,
        urllib.parse.quote(p.path,safe="/%:@!$&'()*+,;=-._~"),
        urllib.parse.quote(p.query,safe="%/?@!$&'()*+,;=:-._~"),''))

def check_url(url):
    p=urllib.parse.urlsplit(url)
    if p.scheme not in ('http','https') or not p.hostname or p.username or p.password or p.port not in (None,80,443):raise ValueError('Unsupported download URL.')
    for address in socket.getaddrinfo(p.hostname,p.port or (443 if p.scheme=='https' else 80),type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(address[4][0]).is_global:raise ValueError('Download host resolved to a non-public address.')
    return url

def download_page_error(url,page):
    host=(urllib.parse.urlsplit(url).hostname or '').lower()
    if host in {'drive.google.com','drive.usercontent.google.com'}:
        if 'quota exceeded' in page.lower() or 'Too many users have viewed or downloaded' in page:
            return 'Google Drive download quota exceeded for this file. Try another version or retry later. Rhythmverse sign-in will not fix this host limit.'
        return 'Google Drive requires browser confirmation or access to this file. Use Open source, then Import downloaded file. Rhythmverse sign-in does not grant Google Drive access.'
    if host in {'rhythmverse.co','www.rhythmverse.co'}:
        return 'Rhythmverse returned a web page instead of a chart. If this is a member download, open Rhythmverse account and sign in; otherwise check Open source for an unavailable link.'
    return 'The download host returned a web page instead of a chart. Use Open source to check availability, then Import downloaded file.'

def download(row,progress=lambda x:None,cancel=lambda:False,state=STATE):
    reason=support(row)
    if reason:raise ValueError(reason)
    folder=release_path(row,state);folder.mkdir(parents=True,exist_ok=True)
    record=read(folder/'state.json');old=Path(record.get('download') or '__missing__')
    if old.is_file() and record.get('row',{}).get('updated')==row.get('updated') and record.get('row',{}).get('url')==row.get('url') and digest(old)==record.get('sha256'):
        return old
    url=row['url'];host=urllib.parse.urlsplit(url).hostname
    if host=='drive.google.com':
        match=re.search(r'/d/([^/]+)',url);fid=match.group(1) if match else urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get('id',[''])[0]
        if not re.fullmatch(r'[\w-]+',fid):raise ValueError('Google Drive folder links require manual download.')
        url='https://drive.google.com/uc?export=download&id='+fid
    from rhythmverse_account import opener as account_opener
    opener=account_opener(SafeRedirect())
    cache_root=os.environ.get('STAGE_TOUR_ARCHIVE_ROOT')
    archive=Path(cache_root)/folder.name if cache_root else folder
    archive.mkdir(parents=True,exist_ok=True)
    partial=archive/'download.partial'
    try:
        for attempt in range(3):
            if cancel():raise InterruptedError('Download cancelled.')
            url=encode_download_url(url)
            check_url(url)
            req=urllib.request.Request(url,headers={'User-Agent':'StageTourCompanion/0.3'})
            with opener.open(req,timeout=30) as response:
                first=response.read(65536)
                if 'text/html' in response.headers.get('Content-Type','') or first.lstrip().lower().startswith((b'<!doctype html',b'<html')):
                    page=(first+response.read(1024*1024)).decode('utf-8',errors='replace')
                    link=re.search(r'<a\b[^>]*\bid=["\']downloadButton["\'][^>]*\bhref=["\']([^"\']+)',page,re.I) or re.search(r'<a\b[^>]*\bhref=["\']([^"\']+)["\'][^>]*\bid=["\']downloadButton["\']',page,re.I)
                    if link and 'mediafire.com' in (urllib.parse.urlsplit(response.url).hostname or ''):
                        url=html.unescape(link.group(1));continue
                    raise ValueError(download_page_error(response.url,page))
                if int(response.headers.get('Content-Length') or 0)>MAX_BYTES:raise ValueError('Download exceeds 2 GB limit.')
                if first[:4] not in (b'CON ',b'LIVE',b'PIRS',b'PK\x03\x04',b'Rar!',b'7z\xbc\xaf'):raise ValueError('Download is not a supported Xbox package, ZIP, RAR or 7z. Use manual import for other formats.')
                target=archive/('source.zip' if first[:2]==b'PK' else 'source.rar' if first[:4]==b'Rar!' else 'source.7z' if first[:4]==b'7z\xbc\xaf' else 'source.con')
                size=0
                with partial.open('wb') as out:
                    block=first
                    while block:
                        if cancel():raise InterruptedError('Download cancelled.')
                        size+=len(block)
                        if size>MAX_BYTES:raise ValueError('Download exceeds 2 GB limit.')
                        out.write(block);progress(f'Downloading {row["title"]}: {size/1024**2:.1f} MB')
                        block=response.read(1024*1024)
                os.replace(partial,target)
                save(folder/'state.json',dict(row=row,download=str(target),sha256=digest(target)))
                return target
        raise ValueError('Too many download-page redirects.')
    except urllib.error.HTTPError as exc:
        if exc.code in (404,410):raise ValueError('The download file is missing or was removed (HTTP '+str(exc.code)+'). Choose another version or check Open source.') from exc
        if exc.code==429:raise ValueError('The file host is limiting downloads (HTTP 429). Wait before retrying or choose another version.') from exc
        raise
    finally:
        if partial.exists():partial.unlink()

def add(row,skip=False,progress=print,cancel=lambda:False,state=STATE,output=None):
    from auto_export import lock_file
    with lock_file(release_path(row,state)/'import.lock'):
        local=installed_index()
        if status(row,local,state)=='Installed':
            return next(p['id'] for p in local if p['catalog'].get('file_id')==row['id'] or p.get('original_hash')==read(release_path(row,state)/'state.json').get('sha256') and p.get('original_hash'))
        return _add(row,skip,progress,cancel,state,output)

def _add(row,skip=False,progress=print,cancel=lambda:False,state=STATE,output=None):
    from import_custom import prepare_custom,install_prepared
    folder=release_path(row,state);record=read(folder/'state.json')
    try:
        source=download(row,progress,cancel,state)
        if cancel():raise InterruptedError('Import cancelled before conversion.')
        record=read(folder/'state.json');progress('Preparing authored guitar and audio…')
        previous=Path(record.get('prepared') or '__missing__')/'result.json'
        result=read(previous) if previous.is_file() else {}
        if result.get('status')!='authored_chart_ready':
            options={'output':output} if output is not None else {}
            result=prepare_custom(source,log=progress,expected=row,**options)
            record['prepared']=result['folder'];save(folder/'state.json',record)
        if cancel():raise InterruptedError('Import cancelled before installation. Prepared files retained.')
        packet=install_prepared(result['folder'],'skip' if skip else 'reject')
        manifest=game_root()/'BepInEx/plugins/RB3Bridge/Songs'/packet['id']/'song.json'
        packet['catalog_source']=dict(provider='rhythmverse',file_id=row['id'],song_id=row.get('song_id'),updated=row.get('updated'),page=row.get('page'),downloads_at_import=row['downloads'])
        from auto_export import lock_file
        with lock_file(manifest.parent.parent.parent/'auto-export.lock'):
            current=read(manifest)
            current['catalog_source']=packet['catalog_source']
            save(manifest,current)
        record.update(prepared=result['folder'],installed_id=packet['id'],error='');save(folder/'state.json',record)
        return packet['id']
    except Exception as exc:
        record=read(folder/'state.json',record);record.update(row=row,error=str(exc));save(folder/'state.json',record);raise

def run_queue(rows,skip=False,progress=lambda message:None,cancel=lambda:False,state=STATE):
    """Persist each pending item before work; interrupted items remain resumable."""
    from auto_export import lock_file
    path=Path(state)/'queue.json'
    with lock_file(Path(state)/'queue.lock'):
        queue=read(path,{'pending':[],'reports':[]})
        pending=queue.get('pending',[])
        known={item['row']['id'] for item in pending}
        for row in rows:
            if row['id'] not in known:pending.append({'row':row,'skip':skip});known.add(row['id'])
        queue['pending']=pending;save(path,queue)
        reports=[]
        while pending and not cancel():
            item=pending[0];row=item['row']
            progress(f"{len(pending)} remaining: {row['artist']} — {row['title']}")
            try:
                add(row,item['skip'],progress,cancel,state)
                report=f"Installed: {row['artist']} — {row['title']}"
            except InterruptedError:break
            except Exception as exc:report=f"Needs attention: {row['title']}: {exc}"
            reports.append(report);queue.setdefault('reports',[]).append(report)
            pending.pop(0);save(path,queue)
        return reports,len(pending)
