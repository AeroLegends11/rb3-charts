import threading
from dataclasses import replace
from pathlib import Path

import pytest

from rb3charts import autochart_song as song


def album(tmp_path):
    source=tmp_path/'album';source.mkdir()
    for name in ['10 outro.mp3','2 song.mp3','1 intro.mp3','cover.jpg']:(source/name).write_bytes(b'fixture')
    return song.AutochartSongOptions(source=source,output=tmp_path/'output')


def test_queue_is_natural_order_unique_and_excludes_output(tmp_path):
    options=album(tmp_path)
    assert [p.name for p in song.album_sources(options)]==['1 intro.mp3','2 song.mp3','10 outro.mp3']
    paths=song.album_sources(options)
    assert len(song.album_sources(replace(options,sources=(paths[0],paths[0],paths[1]))))==2
    out=options.source/'generated';out.mkdir();(out/'source.mp3').write_bytes(b'x')
    assert len(song.album_sources(replace(options,output=out)))==3


def test_album_continues_failure_and_keeps_each_song_settings(tmp_path,monkeypatch):
    options=album(tmp_path);calls=[]
    def generate(opt,progress,cancel):
        calls.append(opt)
        assert opt.title==opt.source.stem and opt.seed==17 and opt.preset=='standard' and not opt.sources
        if opt.source.name.startswith('2 '):raise RuntimeError('<failed & retained>')
        folder=opt.output/opt.source.stem;folder.mkdir();review=folder/'review.html';review.write_text('test')
        return {'status':'autochart_song_review','folder':str(folder),'review':str(review),'title':opt.title,'song_checks':{'status':'review_flags','flag_count':2}}
    monkeypatch.setattr(song,'generate_autochart_song',generate)
    result=song.generate_autochart_album(options,lambda _:None)
    assert len(calls)==3 and result['completed']==2 and result['failed']==1 and not result['package_ready']
    page=Path(result['review']).read_text(encoding='utf-8')
    assert '&lt;failed &amp; retained&gt;' in page and '1%20intro/review.html' in page
    assert len({r.get('folder') for r in result['songs'] if r.get('review')})==2


def test_cancel_does_not_start_next_song(tmp_path,monkeypatch):
    options=album(tmp_path);cancel=threading.Event();calls=[]
    def generate(opt,progress,event):
        calls.append(opt);event.set();raise song.ff.FretformerCancelled('Stopped')
    monkeypatch.setattr(song,'generate_autochart_song',generate)
    result=song.generate_autochart_album(options,lambda _:None,cancel)
    assert len(calls)==1 and result['status']=='autochart_album_cancelled'
    assert [r['status'] for r in result['songs']]==['cancelled','cancelled_pending','cancelled_pending']


def test_album_rejects_shared_single_song_alignment_and_empty_input(tmp_path):
    options=album(tmp_path)
    with pytest.raises(ValueError,match='automatic timing'):song.generate_autochart_album(replace(options,bpm=120))
    empty=tmp_path/'empty';empty.mkdir()
    with pytest.raises(ValueError,match='No supported'):song.album_sources(replace(options,source=empty))
