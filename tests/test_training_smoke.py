import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rb3charts.model import Note, TempoMap
from rb3charts.chart_tokens import encode_chart
from rb3charts.training.data import check_manifest, crop_tokens
from rb3charts.training.run import main


def _make(tmp_path):
    tempo = TempoMap([i*.5 for i in range(80)])
    rows = []
    for i, split in enumerate(("train", "train", "val")):
        notes = [Note(b*.5+.25, b*.5+.3, (b % 5,)) for b in range(70)]
        np.save(tmp_path/f"{i}.npy", np.array(encode_chart(notes, tempo, "bass", "expert")))
        np.savez(tmp_path/f"{i}.npz", mel=np.random.default_rng(i).normal(size=(72, 2, 8, 4)).astype("float32"))
        rows.append({"features": str(tmp_path/f"{i}.npz"), "tokens": str(tmp_path/f"{i}.npy"), "instrument": "bass",
                     "difficulty": "expert", "split": split, "group": f"artist{i}"})
    manifest = tmp_path/"m.jsonl"
    manifest.write_text("\n".join(__import__("json").dumps(r) for r in rows))
    return manifest, rows


def test_manifest_rejects_group_in_two_splits():
    base = {"features": "f", "tokens": "t", "instrument": "bass", "difficulty": "expert", "group": "a"}
    with pytest.raises(ValueError):
        check_manifest([{**base, "split": "train"}, {**base, "split": "val"}])


def test_crop_keeps_prefix_and_only_window_beats():
    from rb3charts.chart_tokens import BEAT, BOS, EOS
    tokens = [BOS, 4, 8, BEAT, 20, 70, BEAT, 21, 71, BEAT, 22, 72, EOS]
    assert crop_tokens(tokens, 1, 1) == [BOS, 4, 8, BEAT, 21, 71, EOS]


def test_training_runs_resumes_and_checkpoints(tmp_path):
    manifest, _ = _make(tmp_path)
    out = tmp_path/"run"
    args = [str(manifest), str(out), "--device", "cpu", "--d-model", "32", "--batch-size", "2", "--window-beats", "16",
            "--total-steps", "6", "--warmup", "1", "--eval-every", "3", "--eval-batches", "1", "--hours", "0.05"]
    main(args)
    assert (out/"last.pt").is_file() and (out/"best.pt").is_file()
    first = torch.load(out/"last.pt", weights_only=False)["step"]
    main(args[:args.index("--total-steps")]+["--total-steps", "9"]+args[args.index("--total-steps")+2:])
    assert torch.load(out/"last.pt", weights_only=False)["step"] > first


def test_grammar_mask_never_allows_invalid_orders():
    from rb3charts.chart_tokens import BEAT, EOS, NOTE_BASE, POS_BASE, SUS_BASE
    from rb3charts.training.infer import allowed_tokens
    after_beat = allowed_tokens([BEAT], 1, 4)
    assert not after_beat[NOTE_BASE:SUS_BASE].any() and after_beat[POS_BASE]
    after_pos = allowed_tokens([BEAT, POS_BASE+5], 1, 4)
    assert after_pos[NOTE_BASE:SUS_BASE].all() and not after_pos[BEAT]
    finished = allowed_tokens([BEAT, POS_BASE+5, NOTE_BASE], 4, 4)
    assert finished[EOS] and not finished[BEAT]


def test_generate_notes_produces_valid_sorted_notes(tmp_path):
    from rb3charts.training.model import ChartModel
    from rb3charts.training.infer import generate_notes
    torch.manual_seed(0)
    model = ChartModel(2*8*4, d_model=32, max_beats=40, max_tokens=64).eval()
    mel = np.random.default_rng(0).normal(size=(40, 2, 8, 4)).astype("float32")
    tempo = TempoMap([i*.5 for i in range(60)])
    a = generate_notes(model, mel, tempo, "bass", window_beats=16, overlap=2, seed=3)
    b = generate_notes(model, mel, tempo, "bass", window_beats=16, overlap=2, seed=3)
    assert [(n.start, n.lanes) for n in a] == [(n.start, n.lanes) for n in b]
    assert all(0 <= l < 5 for n in a for l in n.lanes)
    assert all(n.end > n.start for n in a)


def test_slakh_build_and_eval_round_trip(tmp_path):
    import mido, soundfile as sf, yaml
    from rb3charts.training.slakh import build_slakh, midi_beats
    from rb3charts.training.data import read_manifest
    from rb3charts.training.eval import evaluate_rows
    from rb3charts.training.model import ChartModel
    sr = 22050
    for split, name in (("train", "Track00001"), ("validation", "Track00002")):
        t = tmp_path/"slakh"/split/name
        (t/"stems").mkdir(parents=True); (t/"MIDI").mkdir()
        y = (np.random.default_rng(1).normal(size=sr*6)*.1).astype("float32")
        for f in (t/"mix.flac", t/"stems"/"S00.flac", t/"stems"/"S01.flac"):
            sf.write(f, y, sr)
        (t/"metadata.yaml").write_text(yaml.safe_dump({"stems": {"S00": {"inst_class": "Bass"}, "S01": {"inst_class": "Drums"}}}))
        midi = mido.MidiFile(ticks_per_beat=480)
        track = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0)])
        for i, pitch in enumerate([40, 43, 45, 47, 45, 43, 40, 38]*2):
            track.append(mido.Message("note_on", note=pitch, velocity=90, time=0 if i == 0 else 240))
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
        midi.tracks.append(track); midi.save(t/"MIDI"/"S00.mid")
    assert midi_beats(tmp_path/"slakh/train/Track00001/MIDI/S00.mid", 6.0)[2] == pytest.approx(1.0)
    rows = build_slakh(tmp_path/"slakh", tmp_path/"out", instruments=("bass",))
    assert {r["split"] for r in rows} == {"train", "val"} and all(r["instrument"] == "bass" for r in rows)
    read_manifest(tmp_path/"out"/"manifest.jsonl")
    model = ChartModel(6*80*32, d_model=32, max_beats=200, max_tokens=64).eval()
    report = evaluate_rows(model, [r for r in rows if r["split"] == "val"], window_beats=8, overlap=1)
    assert report["bass"]["songs"] == 1 and 0 <= report["bass"]["onset_f1"] <= 1
