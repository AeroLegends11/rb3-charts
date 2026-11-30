# Training roadmap: own lead guitar, bass and keys models

Goal: match or beat Autochart/Fretformer quality on lead guitar, bass and keys
with models we own, trained over weeks of unattended compute. Time is not the
constraint; data authorization and evaluation discipline are.

Companion to `docs/PER_INSTRUMENT_MODEL_DESIGN.md` (design, licensing boundary).
Do not use Fretformer weights, outputs, vocabulary or code (CC BY-NC-SA / AGPL).

## What exists now

| Piece | Where | State |
|---|---|---|
| Token grammar (encode/decode, 5 lanes) | `rb3charts/chart_tokens.py` | done, tested |
| Manifest + leakage check + windowed dataset | `rb3charts/training/data.py` | done, tested |
| Encoder-decoder transformer | `rb3charts/training/model.py` | done, smoke-tested on CPU |
| Resumable unattended trainer | `rb3charts/training/run.py`, `Train.ps1` | done, resume tested |
| Run-to-run and reference comparison | `rb3charts/compare.py`, `cli compare-runs` | done |
| Dataset builder (MIDI to tokens, stems to beat mel, permission-gated manifest) | `rb3charts/training/build.py` | done, tested |
| Grammar-constrained sliding-window sampling, seeds | `rb3charts/training/infer.py` | done, tested |
| Opt-in generation: `generate --model bass=<checkpoint>` | `pipeline.py`, `cli.py` | done (fresh generation only; replay unchanged) |
| Stem separation to feature cache driver, GUI option, blind A/B tool | - | to build |

A synthetic check (tiny model, lane-from-feature task) trained to zero held-out loss and regenerated held-out lanes at 100% through the sliding-window sampler, so the loop learns end to end. Nothing here has been trained on real data or run on a GPU. Torch is an
optional dependency (not in `pyproject.toml`); install a CUDA build yourself.

## Phase 0: Decide scope (1 day)

- Keys target: 5-lane Keys first (shares the grammar); Pro Keys later needs a
  25-pitch vocabulary and range-shift tokens.
- Lead guitar first (most data, easiest comparison to Autochart), then bass,
  then keys. One model with an instrument token is the default; train separate
  models only if per-instrument validation loss is worse.

## Phase 1: Authorized data (the long pole: weeks to months)

Follow the checklist in the design doc. Practical routes, best first:
1. Your own charts and collaborators' charts, with written permission to train.
2. Open-license / permitted music with charters who agree to training use.
3. Commission charts for open-license music (also gives the human playtest set).

Targets (estimates, not guarantees): pilot 50-100 songs per instrument to prove
the pipeline; 1,000+ songs per instrument for Fretformer-class quality. Each row
records permission source, hashes, verified sync, artist and chart-author group.

Gate: no training run starts unless `read_manifest` passes (author/artist
disjoint train/val/test) and a human spot-checks 10% of sync.

## Open data you can use without asking anyone

No README in this repo lists a large song set (the only reference material is
21 Harmonix charts, chart-only, evaluation use). Licenses below come from a
research pass from memory and **must be re-verified on each official page**.

| Source | License | Use |
|---|---|---|
| Slakh2100 (zenodo 4599666) | CC BY 4.0 | Best fit: aligned stems and MIDI incl. guitar, bass, piano. Synthesized audio, so a domain gap; Lakh song-copyright is unclear. |
| GuitarSet (zenodo 3371780) | CC BY 4.0 (verify) | Real guitar fine-tuning and validation (3 h). |
| FMA, MTG-Jamendo, Internet Archive | per-track CC | Unlabeled audio; keep only CC0 / BY / BY-SA. Pseudo-label or pretrain. |
| MedleyDB, MoisesDB, MAESTRO, MUSDB18 | NC or research-only | Private evaluation only; avoid if the model may go public. |
| DadaGP, Lakh MIDI, GAPS | unclear | Review before any use. |

There is no open-licensed Clone Hero/YARG/Rock Band chart dataset. Do not scrape
community charts or commercial audio.

**Permanent "farm":** `rb3charts/training/farm.py` gates by license (CC0, BY,
BY-SA only; NC/ND/unknown rejected), skips items already collected, and appends
a ledger (source, license URL, SHA-256) so anything can be traced or removed.
`collect_jamendo` is the first collector (network calls injected; check Jamendo's
API fields and terms before running it on a schedule). Add Internet Archive and
FMA collectors the same way. `rb3charts/training/midi_lanes.py` turns aligned
MIDI (Slakh) into five-lane weak labels deterministically (rule version
`midi-lanes-1`). Treat these as pretraining data: weak, synthetic, and different
from human-authored charts, so fine-tune and judge on human charts and playtests.

## Working order with the tools that now exist

```powershell
# 1. Pretrain on Slakh2100 (download from zenodo.org/records/4599666)
python -c "from rb3charts.training.slakh import build_slakh; build_slakh(r'D:\slakh2100', r'data\slakh', limit=300)"
.\Train.ps1 -Manifest data\slakh\manifest.jsonl -Out runs\pretrain-v1
# 2. Score held-out Slakh tracks (and later human charts)
python -m rb3charts.training.eval data\slakh\manifest.jsonl runs\pretrain-v1\best.pt --split test
# 3. Fine-tune on real/human data (GuitarSet, your own charts) from the pretrained weights
python -m rb3charts.training.run data\real\manifest.jsonl runs\finetune-v1 --init-from runs\pretrain-v1\best.pt --lr 5e-5
# 4. Use it
python -m rb3charts.cli generate song.mp3 --model bass=runs\finetune-v1\best.pt
# 5. Compare against heuristics on the same song
python -m rb3charts.cli compare-runs <heuristic_run> <model_run>
```

Scheduled open-audio collection: `Farm.ps1` (Jamendo, CC0/BY/BY-SA only).
Build Slakh features with `build_slakh`; it keeps Slakh's own splits and writes
the manifest the trainer reads. Re-run `eval` after every change and keep the
JSON reports so regressions show up; change one thing per run (data, size, lr).

## Phase 2: Dataset builder (partly built)

`rb3charts/training/build.py` provides `chart_tokens_from_midi`, `beat_mel` and `add_example`. Still to write: a driver that runs Demucs once per song and loops these over your authorized pairs.

- Chart (MIDI) to token stream per instrument/difficulty with `encode_chart`,
  after converting chart ticks through the song's beat map.
- Audio to Demucs `htdemucs_6s` stems (cached once) to beat-aligned log-mel
  patches `[beats, channels, 80, 32]` with one shared dB reference. Channels:
  mix, drums, bass, guitar, piano, other.
- Store `.npz`/`.npy` files and manifest rows. Record Demucs/beat-tracker
  versions in the manifest.
- Augment (training only): pitch shift under 1 semitone, gain, light EQ, and
  knob dropout once style controls exist. Never split a song across splits.

## Phase 3: Train (farmed over time)

```powershell
pip install torch   # CUDA build for your GPU
.\Train.ps1 -Manifest data\guitar\manifest.jsonl -Out runs\guitar-v1 -HoursPerChunk 8
```

- Resumes from `last.pt` after crashes, sleep, reboots; atomic checkpoints every
  10 minutes; `best.pt` by validation loss; `train-log.jsonl` for every
  100 steps. Create `runs\<name>\DONE` to end the loop.
- Defaults: d_model 384, 4 encoder / 6 decoder layers, 64-beat windows,
  bf16 on CUDA, cosine schedule over `--total-steps`. Scale up (d_model 512,
  6/10 layers) only after the small model overfits less than it underfits.
- Hardware: one 12-24 GB GPU is enough for the small model; a rented GPU
  (hourly cloud) is the "farm time" option. Keep data local or on storage you
  control; do not upload copyrighted audio to services you have no terms with.
- Seeds: `--seed` fixed; record torch/Demucs versions (saved in checkpoints).

## Phase 4: Inference and integration (days to weeks)

- Sliding-window decoding with overlap and seam stitching (avoids Fretformer's
  whole-song truncation); temperature/top-p/seed presets (Tight/Standard/Wild
  as our own values, tuned on validation).
- Pass output through existing gates: `validate.py`, playability limits,
  `reductions` for lower difficulties, `chord legality`.
- Add behind an option (e.g. `--model-path`), default stays heuristics. Keep
  source-audio timing via the shared TempoMap.

## Phase 5: Evaluation gates

For each instrument, on the held-out test split with identical stems/tempo:
1. Onset F1 (50 ms and 20 ms), lane exact, contour agreement, density and chord
   share error, longest same-lane run, via `compare.py`.
2. Compare: current heuristics, our model, and (as an external yardstick on
   guitar only, run locally) Autochart output.
3. Playtest set: at least 10 songs per instrument, blind A/B, scored on feel,
   note coverage and chord fairness.

Ship criteria (proposed): beats heuristics on onset F1 and contour agreement by
a clear margin on test, and wins or ties blind playtests on at least 70% of
songs. Heuristic metrics never replace the playtest.

## Risks

- Data authorization is the schedule driver, and unlicensed data blocks release
  of weights. Get advice before distributing models.
- Chart style varies by author; hold out authors, not just songs.
- Keys data will be scarce; share-weights with guitar and fine-tune.
- Validation loss is not playability; always run the gates in Phase 4.

## Order of work

1. Phase 1 pilot data (you) in parallel with Phase 2 builder (agent).
2. Overfit a 10-song subset to prove the loop learns (loss to near zero).
3. Guitar pilot train, then compare to heuristics and Autochart.
4. Repeat for bass, then keys. Scale data only after the pilot passes.
