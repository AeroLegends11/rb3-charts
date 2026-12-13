# Fretformer 2 integration

Implemented 2026-11-27 on `codex/fretformer-guitar`. This is a working optional
Expert generator and listening preview inside RB3 Charts. It invokes official
Autochart as a subprocess; the Autochart GUI does not need to be running.
Normal generation, dependencies and defaults are unchanged.

## Use it

Open `Launch.cmd`, select one local song, and use the **Fretformer 2** panel.
The existing Compute selection applies. Select Standard or Tight and a fixed
seed. Optionally enter an existing RB3 Charts draft folder for synchronized
comparison. Click **Generate Fretformer Expert preview**, then open the review
with the existing review button. Cancel stops the owned engine process tree
and retains diagnostic output.

Prerequisite: the official Autochart **0.2.1 portable** Windows installation
and its complete Fretformer 2 model installation. Download/install those using
the official app workflow. The adapter verifies the pinned catalog/manifest
and SHA-256/size of all 13 component files before running. It fails on missing
or unsupported assets instead of downloading or switching models. Application
runtime/code hashes are recorded; the catalog check alone does not authenticate
arbitrary replacement executable files.

Current machine defaults:

- Installation: `%USERPROFILE%\Downloads\Autochart-0.2.1-official\portable`
- Models: `%LOCALAPPDATA%\Autochart\Models`

The installation field points to the directory containing `resources`, and the
models field to the parent `Models` directory. Override either in the GUI or:

```powershell
.\.venv\Scripts\python.exe -m rb3charts.cli fretformer "input\song.mp3" `
  --autochart "D:\Apps\Autochart" --models "D:\Autochart\Models" `
  --title "Song" --artist "Artist" --preset standard --seed 17 `
  --device auto --output output
```

Defaults: Expert, seed 17, Standard temperature .95/top-p .98, all musical knobs
Auto, no lead-in, solos enabled, forced solo disabled, 3600-second timeout.
Tight uses temperature .9/top-p .95. Provider selection follows upstream;
requested CUDA does not guarantee CUDA transcription. Engine provenance records
the actual providers. Fixed seed records the sampling decision, but cross-device
bitwise reproducibility is not guaranteed.

Add `--baseline "output\existing-draft"` to generate an A/B review. It must
contain `source/source.json` and `analysis/charts.json` with exactly the same
source hash. Baseline notes are read only after identity checking and are never
supplied to the model. To add/change a comparison without inference:

```powershell
.\.venv\Scripts\python.exe -m rb3charts.cli fretformer-review "output\fretformer2-RUN" `
  --baseline "output\existing-draft" --output output
```

Pass the original generation folder, not a `fretformer-review-*` folder. This
verifies the cached source/chart/report/result hashes and creates a fresh review
directory. It never rewrites a previous review. The default historical baseline
is not necessarily a freshly generated result from today's code.

## What is preserved

Each generation directory contains `job.json`, `provenance.json`, stdout/stderr,
unchanged source audio, isolated upstream cache/output, `expert-events.json`,
`review.html` and `result.json`. Raw `.chart` and upstream reports remain under
`engine-output`. Keep these local; source music, stems and weights are not
repository assets. Failed generation retains `failure.json` and diagnostics
without publishing a successful review result.

The independent chart reader preserves source ticks, resolution, Offset,
piecewise tempo, each lane's sustain end, open notes, force/tap flags and raw
section markers. Timing uses the shared `TempoMap` conversion primitive per
constant-tempo segment, including fractional-quarter anchors, without replacing
the normal project's tempo map. The browser uses original-audio seconds for
both highways. It shows force/tap flags literally; it does not simulate RB3
gameplay or resolve implicit HOPO/strum behavior.

Events have deterministic ancestry IDs tied to source, raw chart and generation
settings. Pitch and calibrated confidence are explicitly unknown. This is
model-authored chart evidence, not independently verified pitch transcription.

Malformed timing, note entries, decode errors, mismatched job/generator/seed,
path escapes, changed source audio and count mismatches fail. Upstream warnings
or truncation yield an explicitly incomplete preview and CLI exit code 2.
Compatibility issues remain visible; they are never silently fixed or removed.

## Current boundary

This mode does not enter `pipeline.generate`, adapt notes into `Note`, derive
lower difficulties, write MIDI or compile. It cannot be packaged by the normal
package action. Some raw results include overlapping sustains, unequal chord
tails, open notes or force/tap semantics the existing RB3 representation cannot
faithfully express. Export requires an explicit, tested compatibility policy.
Every inference currently uses a new isolated cache, so separation/timing may
repeat; hash-verified review replay avoids repeating inference.

No upstream source or weights are vendored, and no setup dependency changed.
The audit records upstream AGPL application terms and CC BY-NC-SA model terms;
training permission/split evidence remains unknown. This backend stays opt-in
research pending admission and multi-song listening evaluation. There is no
claim of automatic musical improvement, human acceptance or Xbox playability.

See [source audit](FRETFORMER_SOURCE_AUDIT.md) and
[remaining work and agent prompt](FRETFORMER_HANDOFF.md).

## Opt-in pipeline backend (guitar_generator=fretformer2)

The default stays `current`. Enable with `--guitar-generator fretformer2` on
`generate`, or the Guitar generator combo in the GUI's advanced settings.
It replaces Guitar only; Bass/Drums/Keys can still use the normal pipeline.
Assisted Guitar input and the experimental voice option are incompatible.
The GUI requires a single song; the CLI batch path currently also accepts this
backend. Use `--no-compile` for experimental review drafts.

Unlike the separate lossless `fretformer` review command described above, this
normal-pipeline path writes adapted MIDI and lower difficulties. Policy
`rb3-guitar-strict-v1` records shortening unequal chord sustains, trimming
overlapping sustains, and giving zero-length attacks a 1 ms transport length.
Open notes, tap/force markers, more than three frets and green-orange triads
block the run before MIDI export. These adaptations are proposed compatibility
choices, not demonstrated musical equivalence or playtest acceptance.
Pitch/confidence remain unknown. Hard/Medium/Easy derive from canonical Expert
with source IDs. Reports are `analysis/guitar-fretformer-*.json`.

Tests: tests/test_fretformer_integration.py (synthetic, mocked engine). No model inference has been run through this path. Owner validation (seed 17, Standard .95/.98, Expert, knobs Auto, no lead-in) and human listening remain required before any admission.
