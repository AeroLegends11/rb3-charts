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
