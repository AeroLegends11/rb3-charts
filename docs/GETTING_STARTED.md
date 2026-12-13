# Getting started with RB3 Charts

## Autochart Guitar: the default workflow

Open **Launch.cmd** from the current RB3 Charts folder. The window title includes
**Autochart Guitar · Refreshed UI**. Leave **Autochart Guitar — original choices**
selected, choose a local song, and click **Generate selected parts**.
Select Bass, Drums and optional Keys to generate those alongside Guitar.
Standard and seed 17 are good starting settings. Autochart makes all Expert
fret and sustain decisions; our guitar rules do not modify this result.

When it finishes, click **Listen and review chart**. Use **Report a problem**
to record a time (for example 1:23), the instrument and what needs correcting.
The preview is not a chart editor; corrections can be handled after listening.
Use **Open saved review** to return to an existing chart without generating again.
In a combined review, choose the other instrument and difficulty beside the Guitar highway.
Autochart authors Guitar; the other parts use our existing generators.

### Album queue

In Autochart mode, drop one album folder into the window, click **Select folder**,
or use **Select song** to select several audio files. Folder selection includes
subfolders, such as separate discs. Click **Generate selected parts** once.
Songs run one at a time in filename/track-number order, with the same seed and
settings, and each gets its own chart and review. Titles use the filenames;
artist, album and year can be shared. Clear single-song comparison, supplied
stems and timing overrides before queuing an album.

The **Open album reviews** page lists completed, incomplete and failed songs.
A failed song does not prevent the next one from running. Cancel stops the queue
and keeps completed outputs; a non-guitar model may finish its current step
before stopping. No automatic compilation or Xbox packaging occurs.

### Whole-song checks

New Autochart reviews include **Whole-song checks** above the highways. Expand
it to jump to possible missed guitar activity or compare similar audio passages
with different chart patterns. These are listening flags, not automatic edits.
The checks use cached separated-guitar audio features; no extra model inference
is required. If those features are missing, the review says checks are unavailable.
Silence and steady ringing are protected, but separation bleed and changing
sustains can still produce false alarms. A consistent but musically poor pattern
can pass, so zero flags does not mean a chart is good. Old review pages remain
unchanged; reopen the original run with `fretformer-review` for a fresh scan.

The installed official Autochart engine and models are required. This machine
already has them; their paths appear in Advanced settings. Generation does not
perform model downloads automatically. Your source audio stays local. An
optional existing RB3 draft can be selected for synchronized A/B comparison.

Original Autochart reviews preserve open notes and force/tap markers. They
cannot be packaged directly as RB3 drafts. The raw notes.chart remains in the
output folder. Changing to the separate compatibility workflow can shorten
holds or block unsupported notes, so it is not identical to the original chart.

## Optional RB3 draft workflow

Choose **RB3 draft — compatibility adaptations** to use the multi-instrument
workflow described below. Guitar defaults to Autochart with RB3 adaptation;
other instruments use the existing engine. Review first and leave immediate
compilation unchecked. The following instrument, model-download and packaging
instructions apply to this separate workflow.


RB3 Charts turns a music file into a **draft chart**: the colored notes you play
in Rock Band 3. It is a local Windows tool, not an official Harmonix product.
Automatic charts can contain mistakes and need listening review.

## 1. Choose your music

Once setup is complete, open **Launch.cmd**. Click **Select song** or drop a
music file into the window. Supported files include MP3, WAV, FLAC, OGG, M4A,
AIFF and WMA. Use music you have permission to use. Streaming links are not
supported; the app does not download songs from streaming services.

**Select folder** processes the audio files in a folder. Start with one song
while learning the tool.

Song title, artist, album and year are optional details for the in-game song
listing. Filling them in makes the listing more polished; it does not improve
the generated notes or make the custom an official release.

## 2. Keep the defaults

Leave charting style on **Auto** unless you want a specific interpretation:
**Band** follows guitar and bass instruments; **Electronic** puts lead synth
parts on Guitar and low synth or pulses on Bass.

Guitar, Bass and Drums are selected by default. Each selected instrument gets
Expert, Hard, Medium and Easy. Keys and Pro Drums are experimental; vocals
are not available.

You do not need to open **Advanced settings**. Precision is the default analysis
mode; it uses more separation models and takes longer than Balanced.
Automatic compute uses an available GPU (graphics processor), or the CPU.
CPU analysis can take longer. BPM means beats per minute: leave it blank for
automatic timing. Stems are separate instrument recordings; only supply them
if they share the original song's start time and length.

## 3. Generate a draft

Click **Generate visual review**. The app analyzes the audio and creates notes.
First use downloads analysis models and can take several minutes or longer.
The moving progress bar means the task is running, not a percentage complete.
Keep the window open and watch the progress messages.

Your source music is not uploaded by the generation workflow. Internet access
is needed for setup and model downloads. Generation creates new output files;
it does not edit the original song.

## 4. Listen before packaging

When the draft is ready, click **Listen & review chart**. The preview opens in
your browser and shows a note highway alongside the music. For a batch, this
button opens batch review notes instead.

Check whether attacks match the music, notes are missing or extra, repeated
riffs feel consistent, and quiet sections remain quiet. Look for awkward chords
or notes held after the sound ends. Check the lower difficulties too.

The preview helps you find problems; it is not a chart editor. If you find an
issue, record the instrument and timestamp. Corrections may require different
analysis settings, a chart editor, or help from an experienced charter.
A "draft ready" message or passing automatic checks does not certify accuracy,
fun or console compatibility.

## 5. Create the game package

After review, click **Package reviewed chart for Xbox**. This builds the package
from the existing draft without analyzing the song again. It does **not**
transfer it to your console. Read the **Playing on Xbox 360** help tab before
trying to play it.

**Open output folder** shows the generated files. The per-song folder contains
the preview, review notes, diagnostics and, after successful packaging, the
Xbox package. Keep this folder so you can review or package again.

## If something goes wrong

- **No song selected:** choose a local audio file before generating.
- **Long first run:** model downloads and CPU analysis can take time. Read the
  progress messages; no fixed completion time is guaranteed.
- **Compilation failed:** the draft may still be reviewable. Read the error
  details before retrying; Onyx/Magma packaging tools must be installed.
- **Need help:** note what you clicked and the exact error. **Export for ChatGPT**
  saves project context and optional chart diagnostics to a text file. Review
  it for private information before sharing manually; redaction is best-effort.
  Exporting does not automatically upload anything.
- **Something sounds wrong or is confusing:** click **Report a problem**. Pick
  what kind of problem it is, the instrument, roughly where in the song (for
  example `1:23`), and describe it in your own words. The report is saved on this
  computer with the chart you just made. Check **Submit after saving** to review
  and approve sending it to the project's public inbox. Anyone can read posted
  reports, so remove private details first. Direct delivery needs GitHub CLI
  and one-time sign-in (`gh auth login`). **Send to project on GitHub** is a
  browser alternative. Both options need your own GitHub account.
- **Report did not send:** it stays saved. After reconnecting or signing in,
  click **Retry queued reports / check status**. Only reports you already approved
  for public sharing are retried; local-only reports stay private. **Shared inbox**
  opens all submitted issues so you can follow progress.

Setup on a new computer is a separate step: follow the README's Windows
installation instructions before launching.
