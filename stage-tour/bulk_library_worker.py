"""Keep the authorized local batch running independently of the chat window."""
from pathlib import Path
from collections import Counter
import argparse, ctypes, ctypes.wintypes as w, json, subprocess, sys, time
import catalog as c

ROOT=Path(__file__).resolve().parent
STATUS=ROOT/'artifacts/Bulk library progress.md'

def progress(running):
    report=c.read(ROOT/'artifacts/bulk-library-report.json')
    groups=list(report.get('groups',{}).values());counts=Counter(g['status'] for g in groups)
    state='Complete' if report.get('finished') else report.get('paused') or ('Running' if running else 'Stopped; see worker log')
    lines=['# Stage Tour music batch','',f'Status: **{state}**','',
           'Scope: Guitar Hero setlists (including listed DLC and related five-lane games), plus artists in the existing library.',
           '',f"New songs installed by the batch: **{counts['installed']}**",
           f"Already installed: {counts['already installed']}",
           f"Songs needing another source: {counts['needs attention']}",

           '', 'Original files are preserved. Unsupported open notes are skipped as requested. Other game-menu difficulties currently repeat Expert.',
           '', 'Restart Stage Tour to load newly installed songs. Download/import validation does not replace a musical playtest.',
           '', '## Added songs','']
    for g in groups:
        if g['status']=='installed':lines.append(f"- {g['artist']} — {g['title']} ({g.get('author','')})")
    lines+=['','## Unresolved songs','']
    for g in groups:
        if g['status']=='needs attention':
            errors='; '.join(dict.fromkeys(a['error'] for a in g.get('attempts',[])))
            lines.append(f"- {g['artist']} — {g['title']}: {errors}")
    for g in report.get('search_errors',[]):lines.append(f"- Catalog search for {g['artist']}: {g['error']}")
    lines+=['','Detailed machine-readable results: bulk-library-report.json. Setlist sources: gh-setlists.json.','']
    tmp=STATUS.with_suffix('.tmp');tmp.write_text('\n'.join(lines),encoding='utf-8');tmp.replace(STATUS)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch-pid',type=int);args=parser.parse_args()
    STATUS.parent.mkdir(parents=True,exist_ok=True)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];kernel.OpenProcess.restype=w.HANDLE
    kernel.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD];kernel.WaitForSingleObject.restype=w.DWORD
    kernel.CloseHandle.argtypes=[w.HANDLE]
    kernel.SetThreadExecutionState.argtypes=[w.DWORD];kernel.SetThreadExecutionState.restype=w.DWORD
    kernel.SetThreadExecutionState(0x80000001)
    try:
        handle=kernel.OpenProcess(0x00100000,False,args.watch_pid) if args.watch_pid else None
        if handle:
            try:
                while True:
                    progress(True)
                    result=kernel.WaitForSingleObject(handle,30000)
                    if result==0:break
                    if result!=258:raise OSError('Cannot monitor original batch process')
            finally:kernel.CloseHandle(handle)
        report=c.read(ROOT/'artifacts/bulk-library-report.json')
        if not report.get('finished') and not report.get('paused'):
            with (ROOT/'artifacts/bulk-library-resume.log').open('a',encoding='utf-8') as log:
                child=subprocess.Popen([sys.executable,'-X','utf8','-u',str(ROOT/'bulk_library.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                while child.poll() is None:progress(True);time.sleep(30)
        progress(False)
    finally:kernel.SetThreadExecutionState(0x80000000)

if __name__=='__main__':main()
