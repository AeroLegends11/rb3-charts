# Per-instrument chart model: design and comparison plan

Status: design plus scaffolding only. No model is trained and nothing here
changes generation output.

## Why

Lead guitar currently benefits from a neural chart generator (Autochart's
Fretformer, `dvar0/autochart`). Bass and keys use heuristics. This plan builds
our own equivalent per instrument and measures it against the heuristics
automatically, so quality is compared without repeated listening reviews.

## What we learned from Fretformer (ideas only)

- Single autoregressive encoder-decoder: beat-synchronous log-mel features
  from separated stems in, one chart token stream per difficulty out.
- Beat grid is an input, not predicted; tokens are `BEAT`, tick position within
  the beat, a lane bitmask (chords are one token) and a sustain bucket.
- Conditioning prefix: difficulty plus optional style controls (density,
  chord share, movement, repetition) with classifier-free guidance.
- Seeded temperature/top-p sampling gives Tight/Standard/Wild variety.
- Published weaknesses: omitted notes, long gaps, wrong metrical level,
  truncation on long songs, difficulty only a hint.

## Licensing boundary

Fretformer weights are CC BY-NC-SA 4.0 and the app is AGPL-3.0. Do not use its
weights, outputs as pseudo-labels, vocabularies, prefix tables or code. We reuse
only general design ideas. Training data must follow the repository's authorized
audio/chart pair rules (independent permission, verified sync, hashes,
artist/author-disjoint splits). Get licensing advice before releasing weights.

## Our design

- Tokens: `rb3charts/chart_tokens.py` (48 ticks/beat, five-lane bitmask,
  12 log sustain buckets, instrument and difficulty prefix). Timing converts
  through the shared TempoMap.
- Features: shared-reference log-mel for mix and each Demucs stem at 32
  frames/beat. Bass reads the bass stem plus mix; keys reads the piano and
  other stems plus mix. Keep piano a separate channel.
- Per-instrument models or one model with the instrument token. Bass: fewer
  chords, root-tied lanes, lower pitch range. Keys: higher polyphony; Pro Keys
  needs a different vocabulary and is out of scope for the first pass.
- Determinism: record seed, decode settings and versions; same seed must
  reproduce the same chart.
- Heuristics stay as the fallback and as the safety gate (playability,
  validation) applied to any model output.

## Automatic comparison

`rb3charts/compare.py` scores any number of named systems against a reference
chart: onset precision/recall/F1 at a tolerance, lane agreement and relative
contour agreement on matched attacks, matched timing error, and style
statistics (density, chord share, longest same-lane run). `compare_systems`
ranks them. Reference charts are evaluation targets only, never inputs.

Report per instrument on held-out songs:

1. Current heuristics versus our model versus (optionally) Fretformer on guitar
   as an external yardstick, using the same stems, tempo map and settings.
2. Heuristic metrics are triage; a small playtest set remains the final check.

## Requirements before training

- Authorized, sync-verified audio/chart pairs per instrument (likely thousands
  of songs for a stable model; this is an estimate).
- Cached stems and mel features, split by artist/author.
- GPU time for roughly 6-encoder/10-decoder layer, 512-dim sequence models.
- Evaluation set held out and never used for tuning.

## Next steps

1. Dataset builder: authorized pairs to token streams (uses `chart_tokens.py`).
2. Feature cache: stems to beat-aligned mel.
3. Baseline model and the comparison report CLI.
4. Integrate behind an option, defaulting to existing heuristics.

## Comparing runs now (no training data needed)

```powershell
.\.venv\Scripts\python.exe -m rb3charts.cli compare-runs <baseline_run> <candidate_run>
```

Compares each run's `midi/notes.mid` per instrument (onset F1, lane and contour
agreement, density, chord share, longest same-lane run). The baseline stands in
for the reference, so this measures change, not quality. Use it for before/after
replays of the same song, then listen.

## Sourcing authorized training pairs (checklist)

1. Prefer charts you or collaborators made yourselves, with written permission
   from each chart author to use their chart for training.
2. Audio must be independently permitted for this use (your own recordings,
   licensed or public-domain/open-license music with terms allowing ML training).
   Owning a purchased song or a Rock Band disc does not grant training rights.
3. Ask chart authors and music rights holders in writing; keep the permission
   record next to each pair.
4. Verify chart-to-audio sync per pair; record file hashes.
5. Split by artist and chart author so no author appears in both train and test.
6. Do not scrape community charts or use Fretformer/Autochart output as labels.
7. Start small (a pilot of tens of songs) to validate the pipeline before
   seeking more; confirm terms before sharing any trained weights.
