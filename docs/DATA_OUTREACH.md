# Training-data outreach kit

Drafts only; nothing here has been sent. Fill the `[BRACKETS]`, review, and send
from your own account. Keep every reply, because the manifest needs a written
permission reference per song (`add_example(..., permission=...)`).

## Ground rules

- Ask for **two separate permissions** so a "yes" to the first never implies the second:
  - **Tier A (now): private training use.** Chart and audio are used only on our
    machines to train and evaluate a model. Nothing is redistributed.
  - **Tier B (optional, later): public release** of a trained model and/or
    generated charts that may be influenced by the work. No audio or chart files
    are redistributed even then.
- Be upfront that the project may become public. Do not imply it is private forever.
- Offer credit, a way to withdraw (removal from future training runs), and a copy
  of the final policy. Do not promise to undo a model already trained unless
  you can; say that plainly.
- Do not scrape. Do not use Autochart/Fretformer output as labels.
- Ask a lawyer before any public release of weights.

## Who to ask

1. **Chart authors** (community charters): permission for their chart files.
2. **Rights holders for the audio**: artists, indie labels, or music libraries
   that already license music for ML training or offer open licenses (check
   Creative Commons terms: NC and ND variants may block commercial or derivative
   use; confirm each license covers ML training).
3. **Your own and friends' music/charts**: easiest, start here.
4. **Commissions**: pay charters to chart open-license or friendly-artist songs.

## Template 1: chart author

Subject: Request to use your [SONG] chart to train a private chart model

Hi [NAME],

I'm building a tool that generates Rock Band 3 charts from audio, and I'd like
to train a model on authored charts. I'm asking permission to use your chart for
[SONG] by [ARTIST] (your handle: [HANDLE]).

**Tier A (now):** use your chart file only on my own machine to train and
evaluate the model, privately. I won't share, upload or redistribute your chart.

**Tier B (optional):** the project may become public later. If so, I'd like your
permission for a trained model (and charts it generates) that may be influenced
by your work to be released. Your chart itself would never be distributed.
Say yes only to Tier A if you prefer.

I'll credit you in the project documentation if you'd like, keep your reply on
file, and remove your charts from any future training run if you ask. A model
already trained can't be un-trained, so tell me if that matters to you.

Could you reply with: (1) Tier A yes/no, (2) Tier B yes/no, (3) how you'd like
to be credited, and (4) confirmation that you made the chart yourself and have
the right to grant this? Thanks for considering it.

[YOUR NAME] ([LINK/CONTACT])

## Template 2: artist, label or music library (audio)

Subject: Licensing [SONG/CATALOG] for private machine-learning training

Hello [NAME / TEAM],

I'm developing a tool that automatically charts music for rhythm games. I'd like
to license [SONG(S) / A SMALL SET] for use as training and evaluation audio.

**Tier A (now):** private, non-public use of the audio on my own computers to
train and evaluate a model. No redistribution of the audio.

**Tier B (optional):** the project may become public later. I'd like to know
whether a trained model, and charts it generates, may be released publicly. The
audio would not be distributed.

Please tell me: the license or fee for each tier, whether ML training is
permitted, any attribution or reporting you require, whether you can withdraw
the grant and how, and whether the grant covers the stems I'll derive (drums,
bass, guitar, piano, other). I'm happy to sign a short agreement.

Scope: roughly [N] songs, training/evaluation only, [DATE RANGE].

[YOUR NAME] ([CONTACT])

## Template 3: friends / bandmates (short)

Hi [NAME], can I use [SONG] and its chart to train my chart generator? Tier A:
private use only, never shared. Tier B: if the project goes public later, may I
release a trained model made partly from it (never the song or chart)? Please
reply yes/no to each; I'll credit you if you like.

## Permission record (one per song)

Keep alongside the email; copy the reference into `permission`.

| Field | Value |
|---|---|
| Song / artist | |
| Audio rights holder + contact | |
| Chart author (handle) + contact | |
| Tier A granted (date, reply ID) | |
| Tier B granted (date, reply ID) | |
| Credit wording | |
| Withdrawal terms | |
| Audio SHA-256 / chart SHA-256 | filled by `add_example` |
| Group id (artist or author) | |
| Split (train/val/test) | |

Only Tier A is required for training now. Mark Tier B clearly: songs without it
stay out of any model you later publish, so you may need to retrain a public
model on Tier-B songs only.

## Tracker (CSV header)

`song,artist,audio_holder,chart_author,date_sent,tierA,tierB,reply_ref,group,split,status`

## Suggested order

1. Your own and friends' songs/charts (fast, clean rights).
2. 3-5 community charters who already work with open-license music.
3. Open-license catalogs/indie artists that list ML-training terms.
4. Commission charts for the audio you can license.

Target: about 100 songs from at least 10 distinct artists or authors for the pilot.
