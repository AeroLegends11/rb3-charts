"""Score a trained checkpoint on held-out rows: ``python -m rb3charts.neural_chart.eval``."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..chart_tokens import decode_chart
from ..compare import compare_to_reference
from ..model import TempoMap
from .data import read_manifest
from .infer import generate_notes, load_model


def evaluate_rows(model, rows, *, tolerance_beats=1/12, seed=0, device="cpu", **sampling):
    """Per-instrument mean metrics of sampled charts against the stored token streams (beat units)."""
    per = defaultdict(list)
    for row in rows:
        mel = np.load(row["features"])["mel"]
        identity = TempoMap([float(i) for i in range(mel.shape[0]+3)])
        truth, _, _ = decode_chart(np.load(row["tokens"]).tolist(), identity)
        sampled = generate_notes(model, mel, identity, row["instrument"], row["difficulty"], seed=seed, device=device, **sampling)
        per[row["instrument"]].append(compare_to_reference(sampled, truth, identity, tolerance_beats))
    keys = ("onset_precision", "onset_recall", "onset_f1", "lane_exact_on_matched", "contour_agreement")
    return {instrument: {"songs": len(items), **{k: float(np.mean([m[k] for m in items])) for k in keys},
                         "density_ratio": (float(np.mean([m["candidate"]["notes_per_second"]/m["reference"]["notes_per_second"]
                             for m in items if m["reference"]["attacks"]])) if any(m["reference"]["attacks"] for m in items) else None),
                         "empty_reference_rows": sum(m["reference"]["attacks"] == 0 for m in items),
                         "chord_share_gap": float(np.mean([m["candidate"]["chord_share"]-m["reference"]["chord_share"] for m in items]))}
            for instrument, items in per.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--temperature", type=float, default=.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=None)
    a = p.parse_args(argv)
    rows = [r for r in read_manifest(a.manifest) if r["split"] == a.split][:a.limit]
    report = evaluate_rows(load_model(a.checkpoint), rows, temperature=a.temperature, seed=a.seed)
    text = json.dumps(report, indent=2)
    print(text)
    if a.output:
        a.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
