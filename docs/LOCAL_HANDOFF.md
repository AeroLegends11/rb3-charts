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
