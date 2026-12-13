"""Resumable, sequential local batch for the user's approved library scope."""
from pathlib import Path
from html.parser import HTMLParser
import re, urllib.request, urllib.parse, shutil, time
import catalog as c

ROOT=Path(__file__).resolve().parent
REPORT=ROOT/'artifacts/bulk-library-report.json'
OUTPUT=ROOT/'artifacts/Imports'

class Tables(HTMLParser):
    def __init__(self):
        super().__init__(); self.tables=[]; self.depth=0; self.rows=[]; self.row=[]; self.cell=None; self.skip=0; self.spans=[]
    def handle_starttag(self,t,a):
        if t=='table':
            self.depth+=1
            if self.depth==1:self.rows=[]
        if self.depth!=1:return
        if t=='tr':self.row=[]
        if t in ('td','th'):self.cell=[]
        if t in ('sup','style','script'):self.skip+=1
        if t=='span':
            hidden=any(k=='style' and 'display:none' in v.replace(' ','') for k,v in a)
            self.spans.append(hidden)
            if hidden:self.skip+=1
    def handle_endtag(self,t):
        if self.depth==1:
            if t in ('td','th') and self.cell is not None:self.row.append(''.join(self.cell).strip());self.cell=None;self.skip=0
            if t=='tr' and self.row:self.rows.append(self.row)
            if t=='table':self.tables.append(self.rows)
            if t in ('sup','style','script') and self.skip:self.skip-=1
            if t=='span' and self.spans:
                if self.spans.pop() and self.skip:self.skip-=1
        if t=='table':self.depth-=1
    def handle_data(self,d):
        if self.depth==1 and self.cell is not None and not self.skip:self.cell.append(d)

def setlists():
    cache=ROOT/'artifacts/gh-setlists.json'
    if cache.exists():return c.read(cache)
    games=['Guitar_Hero','Guitar_Hero_II','Guitar_Hero_Encore:_Rocks_the_80s','Guitar_Hero_III:_Legends_of_Rock','Guitar_Hero_World_Tour','Guitar_Hero_5','Guitar_Hero:_Warriors_of_Rock','Guitar_Hero:_Aerosmith','Guitar_Hero:_Metallica','Guitar_Hero:_Van_Halen','Guitar_Hero:_Smash_Hits','the_Guitar_Hero:_On_Tour_series','Band_Hero']
    songs=[]; sources=[]; errors=[]
    for game in games:
        url='https://en.wikipedia.org/wiki/List_of_songs_in_'+game
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'StageTourLibrary/1.0'})
            html=urllib.request.urlopen(request,timeout=30).read().decode('utf-8')
            parser=Tables();parser.feed(html);count=0
            for table in parser.tables:
                header=next((r for r in table if any('artist' in s.lower() for s in r) and any('song' in s.lower() or 'title' in s.lower() for s in r)),None)
                if not header:continue
                ai=next(i for i,s in enumerate(header) if 'artist' in s.lower())
                ti=next(i for i,s in enumerate(header) if 'song' in s.lower() or 'title' in s.lower())
                for row in table[table.index(header)+1:]:
                    if len(row)<=max(ai,ti):continue
                    artist=re.sub(r'\[[^]]*\]','',row[ai]).strip()
                    # Wikipedia sort keys repeat the visible artist with leading
                    # "The" moved to the end; remove that hidden text in parsing.
                    title=re.sub(r'\[[^]]*\]','',row[ti]).strip().strip('"“”')
                    if not artist or not title or artist.lower()=='artist':continue
                    songs.append(dict(artist=artist,title=title,game=game));count+=1
            sources.append(dict(url=url,count=count));print('SETLIST',game,count,flush=True)
        except Exception as e:errors.append(dict(url=url,error=str(e)))
        time.sleep(1)
    result=dict(songs=songs,sources=sources,errors=errors);c.save(cache,result);return result

def main():
    report=c.read(REPORT,dict(groups={},search_errors=[],started=time.time()))
    snapshot=ROOT/'artifacts/bulk-library-before.json'
    if not snapshot.exists():c.save(snapshot,c.installed_index())
    local=c.read(snapshot,[])
    bands={c.key(r['artist']):r['artist'] for r in local}
    targets={}
    for song in setlists()['songs']:
        targets.setdefault(c.key(song['artist']),dict(artist=song['artist'],titles=set()))['titles'].add(c.key(song['title']))
    for k,artist in bands.items():targets[k]=dict(artist=artist,titles=None)
    # Prioritize the existing library, then the Guitar Hero artists.
    order=sorted(targets,key=lambda k:(k not in bands,k!='avengedsevenfold',k))
    installed=c.installed_index()
    have={(c.key(r['artist']),c.key(r['title'])) for r in installed if r.get('original_hash') or r.get('catalog')}
    for artistkey in order:
        target=targets[artistkey];print('SEARCH',target['artist'],flush=True)
        try:result=c.search(target['artist'])
        except Exception as e:
            report['search_errors'].append(dict(artist=target['artist'],error=str(e)));c.save(REPORT,report);continue
        groups={}
        for r in result['rows']:
            if c.key(r['artist'])!=artistkey or c.support(r) or r['duration']<1:continue
            title=c.key(r['title'])
            if target['titles'] is not None and title not in target['titles']:continue
            groups.setdefault(title,[]).append(r)
        for title,rows in sorted(groups.items()):
            ident=artistkey+'/'+title
            if ident in report['groups'] and ident not in report.get('retry_quota',[]):continue
            record=dict(artist=target['artist'],title=rows[0]['title'],attempts=[])
            if (artistkey,title) in have:record['status']='already installed'
            else:
                for r in sorted(rows,key=lambda r:(-r['downloads'],r['id'])):
                    if min(shutil.disk_usage(p).free for p in (ROOT,c.game_root())) < 20*1024**3:
                        report['paused']='Disk reserve reached';c.save(REPORT,report);return
                    print('TRY',r['artist'],r['title'],r['author'],flush=True)
                    try:
                        installed_id=c.add(r,skip=True,output=OUTPUT,progress=lambda s:None)
                        record.update(status='installed',installed_id=installed_id,source=r['page'],author=r['author'])
                        have.add((artistkey,title));print('INSTALLED',r['title'],flush=True);break
                    except Exception as e:
                        record['attempts'].append(dict(id=r['id'],error=str(e)));print('FAILED',str(e),flush=True)
                    time.sleep(1)
                else:record['status']='needs attention'
            if ident in report.get('retry_quota',[]):report['retry_quota'].remove(ident)
            report['groups'][ident]=record;c.save(REPORT,report)
        time.sleep(1)
    report['finished']=time.time();c.save(REPORT,report)
    print('BATCH COMPLETE',flush=True)

if __name__=='__main__':main()
