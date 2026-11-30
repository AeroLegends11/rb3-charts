# Local handoff for Codex (run on the user's Windows machine)

Read `AGENTS.md`, `docs/TRAINING_ROADMAP.md` and `docs/PER_INSTRUMENT_MODEL_DESIGN.md` first.
Branch: `codex/bass-keys-model-groundwork` (check `git status`; do not merge, push or force-push).
Nothing here has been run on real audio or a GPU. Report what actually ran.

## Hard rules
- Use only CC0, CC BY or CC BY-SA audio/data, or pairs the user owns or is authorized to use.
- Never use Fretformer/AutoChart weights, code, vocabulary or outputs (AGPL / CC BY-NC-SA) as training data or labels.
- Never contact anyone or send email. Keep `input/`, `cache/`, `output/`, `data/`, `runs/` local and unstaged.
- Do not edit generated charts to make tests pass. One change per run; record seeds and versions.

## Steps (stop and report at the first failure)
1. Environment: `.\Setup.ps1` (add `-CpuOnly` without an NVIDIA GPU) only if `.venv` is missing or broken.
   Verify: `.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
2. Tests: `.\.venv\Scripts\python.exe -m pytest -q`. Report failures, noting any caused by missing packages.
3. Heuristic check (needs one song the user supplies in `input/`):
   `python -m rb3charts.cli generate input\song.mp3 --no-compile`, then open the review page and
   note bass/keys problems (too busy, wrong lanes, missing notes). Save notes in `.research/`.
4. Slakh pretraining data (user must download Slakh2100 from zenodo.org/records/4599666 first;
   ask the user for the path). Build a small set first:
   `python -c "from rb3charts.training.slakh import build_slakh; build_slakh(r'<slakh>', r'data\slakh', limit=50)"`
5. Smoke train: `.\Train.ps1 -Manifest data\slakh\manifest.jsonl -Out runs\smoke` for about 10 minutes.
   Confirm loss falls and `last.pt` resumes after stopping.
6. Evaluate: `python -m rb3charts.training.eval data\slakh\manifest.jsonl runs\smoke\best.pt --split test`.
   Keep the JSON report as the baseline.
7. If steps 4-6 work, scale to 300 tracks and run for hours. Compare bass/keys against heuristics with
   `compare-runs`. Report separately: inference ran, heuristic metrics, compiler success, human playtest.
8. Optional farming: `Farm.ps1` (Jamendo; needs the user's own API client id in an environment variable).

## Questions to ask the user, not assume
- Path to Slakh2100; GPU model; any owned or authorized audio/chart pairs.
- Where the user's earlier AutoChart/Fretformer integration lives, if anywhere (it is not in this repo).

## Decision: private-use track (user's choice, 2026-11-30)
The user accepts the legal gray area for personal use and will remove anything that draws a complaint.
- Songs/charts the user supplies may train a personal model. Keep that data and its weights under
  `data/private/` and `runs/private-*` (gitignored). Never commit, push or share them.
- Keep a separate open-data-only track (Slakh, Jamendo CC) in `runs/open-*` so a public release stays possible.
- Never use Fretformer/AutoChart outputs as labels, even on the private track.
- Record per-source provenance in each manifest so a source can be removed and the model retrained.

## Lead guitar must not get worse
Lead guitar is the quality baseline. Train guitar alongside bass/keys, but:
1. Never switch guitar to a model by default. Use `--model guitar=...` only for comparison.
2. Run `compare-runs` on the same held-out songs: heuristic guitar vs model guitar.
3. Adopt a guitar model only if it matches or beats the heuristic on onset F1, lane/contour agreement and
   run/density statistics, AND the user prefers it in listening. Otherwise leave guitar on heuristics.
4. Fine-tuning data from real charts is what may improve guitar; Slakh pretraining alone will not.

## Building the 100-song set (private track)
The user supplies the songs; do not download or acquire music. Good candidates are songs the user already owns
(purchased audio, discs, DLC) with a chart they already have or made (Rock Band style `notes.mid`).
Aim for variety: roughly 100 songs, 60+ different artists, mixed genres/tempos, and songs where bass and keys
actually have charted parts. Keys examples are scarce, so prioritise songs with real keys parts.
1. Copy `docs/pairs.example.csv` to `data\private\pairs.csv`; one row per song. `permission` is required text
   (e.g. "Owned copy; private research use only"). `offset_seconds` is optional audio-to-chart shift.
2. Build: `python -m rb3charts.training.library data\private\pairs.csv data\private`
   It separates stems (Demucs), checks chart-to-audio sync and skips songs that fail, splits by artist
   (80/10/10), and appends to `data\private\manifest.jsonl`. Report the skipped list to the user.
3. Pretrain on Slakh first, then fine-tune: `python -m rb3charts.training.run data\private\manifest.jsonl runs\private-v1 --init-from runs\open-pretrain\best.pt --lr 5e-5`
4. Leave it running with `Train.ps1`; it resumes after interruptions. Evaluate each checkpoint with `eval --split test`.
Guitar, bass and keys are all trained from the same songs and judged by the lead-guitar gate above.

## Path B: user downloads ~100 songs with no existing charts (generated pseudo-charts)
User's instruction: they download the songs, Codex generates charts for all of them, then those charts feed the trainer.
1. User puts the audio in `input\` (audio they obtained and may use privately). Do not download music yourself.
2. Generate charts with this repo's own engine only: `python -m rb3charts.cli batch input --no-compile`
   (check `--help` for exact options). Do NOT use any AutoChart/Fretformer output for these labels, even if the
   user's local integration exists; if the guitar chart came from it, exclude guitar from training.
3. Filter: keep only songs/instruments whose `assessment` result passes without listening-review flags.
   Report how many songs were kept per instrument.
4. Add a row per kept song to `data\private\pairs.csv`. `chart` = the run's chart MIDI; `audio` = the audio the
   chart is aligned to (the run may use padded audio; if the sync check fails, set `offset_seconds` or use the
   run's padded WAV). `permission` must say: "Owned/downloaded copy; private research use; PSEUDO-LABEL from rb3charts heuristics".
5. Build and train as in the section above, in a separate folder (`data\private-pseudo`, `runs\pseudo-*`) so
   pseudo-labelled data is never mixed with human charts without the user's say-so.

Honest expectation, tell the user: charts written by our own heuristics teach the model to imitate those heuristics.
That gives consistency and a starting point, not better musical judgment. Real gains need human-made charts
(Path A) or the held-out `compare-runs` and listening checks showing the model beats the heuristic. Keep the
heuristic as the default until it does.
