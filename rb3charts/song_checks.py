"""Read-only, audio-backed review triage. Never authors or repairs chart notes.

Mel-cache reader is independent format interoperability with Autochart v1 tables.
The thresholds below are fixed review heuristics, not accuracy probabilities.
"""
import gzip
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

FRAME_SECONDS = 512 / 22050
POLICY = {"minimum_gap_seconds": 4.0, "minimum_transients": 3,
          "active_fraction": .5, "activity_db_below_peak": 35,
          "repeat_cosine": .92, "pattern_difference": .4,
          "window_seconds": 4, "window_step_seconds": 2}


def read_guitar_features(path):
    """Bounded decode of a documented delta-encoded, quantized spectral cache."""
    with gzip.open(path, 'rb') as stream:
        raw = stream.read(128 * 1024 * 1024 + 1)
    if len(raw) > 128 * 1024 * 1024 or len(raw) < 4:
        raise ValueError('Invalid or oversized mel cache')
    length = struct.unpack_from('<I', raw)[0]
    if length > 65536 or length + 4 > len(raw):
        raise ValueError('Invalid mel header')
    header = json.loads(raw[4:4+length])
    if (header.get('format') != 'autochart-mel-tables' or header.get('version') != 1
            or header.get('recipe') != 'transcriber-mel-80'):
        raise ValueError('Unsupported mel cache version/recipe')
    channels, shapes = header['channels'], header['shapes']
    if not np.isfinite(float(header['peak'])) or abs(float(header['peak'])) > 200:
        raise ValueError('Invalid mel range')
    if len(channels) != len(shapes) or len(set(channels)) != len(channels):
        raise ValueError('Invalid mel channels')
    offset = 4 + length + length % 2
    guitar = None
    for name, shape in zip(channels, shapes):
        if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError('Invalid mel dimensions')
        bins, frames = shape
        size = bins * frames * 2
        if offset + size > len(raw):
            raise ValueError('Truncated mel cache')
        if name == 'guitar':
            delta = np.frombuffer(raw, dtype='<u2', count=bins*frames, offset=offset).reshape(bins, frames)
            guitar = ((np.cumsum(delta, axis=1, dtype=np.uint64) % 65536) / 256 + float(header['peak']) - 80).T
        offset += size
    if offset != len(raw) or guitar is None or not np.isfinite(guitar).all():
        raise ValueError('Missing/invalid guitar features')
    return guitar, FRAME_SECONDS


def _signature(events, start, end):
    notes = [e for e in events if start <= e['start'] < end]
    lanes = [float(np.mean(e['lanes'])) if e['lanes'] else -1 for e in notes]
    return notes, np.sign(np.diff(lanes)), [len(e['lanes']) for e in notes]


def analyze(events, features, step, duration):
    """Deterministic triage over source seconds; returns findings, never notes."""
    features = np.asarray(features, dtype=float)
    if (features.ndim != 2 or len(features) < 2 or not np.isfinite(features).all()
            or not np.isfinite(step) or step <= 0 or not np.isfinite(duration) or duration <= 0):
        raise ValueError('Invalid source-time features')
    ordered = sorted(events, key=lambda e:e['start'])
    if any(not np.isfinite(e['start']) or not np.isfinite(e['end']) or e['start'] < 0 or e['end'] < e['start'] for e in ordered):
        raise ValueError('Invalid chart event timing')
    # Energy gates silence; positive spectral change gates steady ringing chords.
    energy = 10*np.log10(np.maximum(np.mean(10**(features/10), axis=1), 1e-12))
    active = energy > max(float(np.max(energy))-POLICY['activity_db_below_peak'], -75)
    flux = np.mean(np.maximum(np.diff(features, axis=0, prepend=features[:1]), 0), axis=1)
    median = float(np.median(flux[active])) if active.any() else 0
    mad = float(np.median(np.abs(flux[active]-median))) if active.any() else 0
    peaks, _ = find_peaks(flux, height=max(.5, median+1.5*mad), distance=max(1, round(.15/step)))
    peaks = peaks[active[peaks]] * step
    findings = []
    starts = sorted(set([0., duration]+[float(e['start']) for e in ordered if e['start'] < duration]))
    for a,b in zip(starts, starts[1:]):
        if b-a < POLICY['minimum_gap_seconds']: continue
        x,y = min(len(active),int((a+.2)/step)), min(len(active),int(b/step))
        fraction = float(np.mean(active[x:y])) if y>x else 0
        transients = peaks[(peaks>a+.2)&(peaks<b-.1)]
        if fraction >= POLICY['active_fraction'] and len(transients)>=POLICY['minimum_transients']:
            findings.append({'kind':'possible_missing_activity','start':a,'end':b,
                'message':'Separated guitar changes during a long interval with no new chart attacks. Check the hold and gap.',
                'transient_count':len(transients),'transient_times':transients.tolist(),
                'active_fraction':fraction,'source_ids':[e.get('source_id') for e in ordered if e['start']<=a<e['end'] or e['start']==a]})
    # Compare time-varying spectral shape, not merely a shared loud chord/timbre.
    windows=[]
    for a in np.arange(0,max(0,duration-4)+.001,2):
        b=a+4; x,y=int(a/step),min(len(features),int(b/step))
        if y-x<8 or np.mean(active[x:y])<.7: continue
        chunk=features[x:y]
        sampled=np.stack([np.interp(np.linspace(0,len(chunk)-1,32),np.arange(len(chunk)),chunk[:,k]) for k in range(chunk.shape[1])],axis=1)
        centered=sampled-sampled.mean(axis=0)
        if np.sqrt(np.mean(centered**2))<2: continue
        v=centered.ravel(); norm=np.linalg.norm(v)
        notes,contour,chords=_signature(ordered,a,b)
        windows.append((float(a),v/norm,notes,contour,chords))
    # Nonoverlapping audio repeats only; one strongest reference per window.
    for j,(a,v,notes,contour,chords) in enumerate(windows):
        best=None
        for ref,u,other,other_contour,other_chords in windows[:j]:
            if a-ref<4 or min(len(notes),len(other))<4: continue
            similarity=float(np.dot(v,u))
            if similarity<POLICY['repeat_cosine']: continue
            density=abs(len(notes)-len(other))/max(len(notes),len(other))
            difference=density
            if len(notes)==len(other):
                # Only compare fingering when attack rhythms actually align.
                timing=max(abs((n['start']-a)-(m['start']-ref)) for n,m in zip(notes,other))
                if timing<=.12:
                    difference=max(difference,float(np.mean(contour!=other_contour)),float(np.mean(np.asarray(chords)!=other_chords)))
            if difference>=POLICY['pattern_difference'] and (best is None or similarity>best['audio_similarity']):
                best={'kind':'possible_pattern_inconsistency','start':a,'end':a+4,'reference_start':ref,'reference_end':ref+4,
                      'audio_similarity':similarity,'pattern_difference':difference,
                      'message':'Similar changing guitar audio has different attack density, contour or chord sizes. A musical variation may be intentional.',
                      'source_ids':[e.get('source_id') for e in notes], 'reference_source_ids':[e.get('source_id') for e in other]}
        if best and not any(f['kind']==best['kind'] and abs(f['start']-a)<4 for f in findings): findings.append(best)
    return sorted(findings,key=lambda f:(f['start'],f['kind']))


def write_song_checks(folder, parsed, duration, source_run=None):
    """Fresh report from cached separated audio; absent evidence is explicit."""
    folder=Path(folder); source_run=Path(source_run or folder)
    report={'schema_version':1,'status':'unavailable','policy':POLICY,'findings':[],
            'source_duration':duration,'events_sha256':hashlib.sha256(json.dumps(parsed['events'],sort_keys=True,allow_nan=False).encode()).hexdigest(),
            'notes_changed':False,'scope':'whole_song','evidence':'Autochart separated-guitar mel cache',
            'limitations':['Heuristic review flags, not confirmed missing notes or musical-quality scores.',
                          'Separation bleed and sustained timbre changes can trigger flags.',
                          'Consistently wrong riffs and repeats outside the fixed-window comparison may not be detected.']}
    try:
        paths=list((source_run/'engine-cache').rglob('mel-tables.bin'))
        if len(paths)!=1: raise ValueError('Expected one separated-guitar feature cache; checks unavailable')
        features,step=read_guitar_features(paths[0])
        if len(features)*step+.1<duration: raise ValueError('Feature cache does not cover the source duration')
        report.update(status='review_flags',feature_sha256=hashlib.sha256(paths[0].read_bytes()).hexdigest(),
                      feature_path=str(paths[0].resolve()),
                      findings=analyze(parsed['events'],features,step,duration))
        if not report['findings']: report['status']='no_flags_not_quality_acceptance'
    except (OSError,EOFError,ValueError,KeyError,TypeError,struct.error,zlib.error) as exc:
        report['reason']=str(exc)
    (folder/'song-checks.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report
