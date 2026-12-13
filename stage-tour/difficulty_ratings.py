"""Display-only guitar ratings. Never changes notes or playback timing."""
from pathlib import Path
import configparser,math

def source_rating(run):
    run=Path(run)
    project=run/'onyx-project/song.yml'
    try:
        if project.is_file():
            import yaml
            data=yaml.safe_load(project.read_text(encoding='utf-8'))
            tier=data.get('parts',{}).get('guitar',{}).get('grybo',{}).get('difficulty',{}).get('tier')
            if type(tier) is int and 1<=tier<=7:return tier,'Rock Band guitar tier'
        ini=run/'original-song/song.ini'
        if ini.is_file():
            parser=configparser.ConfigParser(interpolation=None);parser.read(ini,encoding='utf-8-sig')
            section=next((s for s in parser.sections() if s.casefold()=='song'),None)
            value=int(parser[section].get('diff_guitar','-1')) if section else -1
            if 0<=value<=6:return value+1,'Clone Hero guitar tier'
    except (ValueError,KeyError,TypeError,OSError,configparser.Error):pass
    return None

def calculate(packet):
    notes=packet['notes'];duration=max(1.,float(packet['duration']))
    clamp=lambda x:max(0.,min(1.,float(x)))
    count=len(notes);left=0;peak=0.;peak_at=0.
    for right,n in enumerate(notes):
        while notes[left]['seconds']<n['seconds']-2:left+=1
        rate=(right-left+1)/2
        if rate>peak:peak=rate;peak_at=n['seconds']
    active=max(1.,notes[-1]['seconds']-notes[0]['seconds']) if notes else duration
    density=count/active
    chords=sum(int(n['mask']).bit_count()>1 for n in notes)/max(1,count)
    sustains=sum(bool(n['sustains']) for n in notes)/max(1,count)
    intervals=[b['seconds']-a['seconds'] for a,b in zip(notes,notes[1:]) if b['seconds']>a['seconds']]
    changes=sum(abs(a-b)>max(.025,.25*min(a,b)) for a,b in zip(intervals,intervals[1:]))/max(1,len(intervals)-1)
    categories=dict(density=clamp(density/8),peak=clamp(peak/14),chords=clamp(chords),sustains=clamp(sustains),rhythms=clamp(changes))
    authored=source_rating(packet.get('source_run',''))
    estimate=clamp(.35*categories['density']+.35*categories['peak']+.15*categories['chords']+.1*categories['rhythms']+.05*categories['sustains'])
    tier,basis=authored if authored else (max(1,min(7,math.ceil(estimate*7))),'Chart estimate')
    adapted=bool(packet.get('adaptation',{}).get('skipped_open_source_ids'))
    return dict(version=1,tier=tier,scale=7,rating=tier/7,estimated=not bool(authored),basis=basis,
                label=f'{tier}/7 ('+('est.' if not authored else 'source')+(' · adapted' if adapted else '')+')',
                adapted=adapted,peak_position=peak_at,categories=categories,
                note_density=density,peak_notes_per_second=peak)
