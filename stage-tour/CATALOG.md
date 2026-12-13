# Find songs and manage the custom library

Open **Find songs…** in the Stage Tour companion. Search for any artist or song.
The search is not restricted to a band: Green Day, Metallica, Dolly Parton and
Bring Me the Horizon were used as live search checks. Spelling/spacing aliases
are resolved against artists already seen in the local catalog cache; otherwise
use the artist's usual spelling. Select an artist in the Artist dropdown to
keep all that artist's results together. Click table headers to sort; the
Charter dropdown filters chart creators separately from musical artists.

**Most downloaded version per song** remembers your preference. It keeps the
highest-download version of each normalized artist/title after applying your
other filters. Live/remix qualifiers in titles remain distinct. Turn it off to
compare versions. Download counts are Rhythmverse's counts, not quality scores.
Searches load up to 50 pages (5,000 versions); a partial result is explicitly
labelled, and its popularity ranking only applies to loaded results. Searches
are cached for one day; Refresh online fetches current entries.

Select one or more rows, then **Download & add selected**. The background queue
downloads each supported package, preserves original files/credits, converts
Expert guitar and its matching audio, and installs it into the local library.
No AI note generation occurs. Existing songs remain available. Restart Stage
Tour to load additions. Optional open-note skipping remains an explicit choice.
Cancel stops at the next safe point; conversion already running finishes its
preparation before stopping, without installing that cancelled item.

## Know what is on your PC

- **Not downloaded**: no tracked local copy of this release.
- **Downloaded**: its package is local but not installed.
- **Installed**: the exact release is linked to a local packet with verified
  audio bytes and a nonzero measured audio duration.
- **Other/local version installed**: artist/title matches an existing song,
  but it is not proof that this exact Rhythmverse release is installed.
- **Update available**: the catalog's recorded version date differs from the
  installed release. Re-import is explicit; existing packets are retained.
- **Needs attention / Downloaded — needs attention**: download or conversion
  failed. Hover over the row for the saved reason, or read the queue log.

**Installed only** filters catalog results to exact linked releases. **My
installed songs** also lists older/manual imports and generated charts, even
when they have no Rhythmverse release ID. These are your local custom songs;
the game's shipped songs are not included in that companion view.

Zero, subsecond and unknown catalog durations are always hidden. Catalog length
is only a listing hint: conversion measures the audio before installation.
Unknown length is not proof that a chart is broken, and popularity is not a
compatibility guarantee. The existing runtime also rejects zero-display custom
packets. No fake durations or placeholder playable songs are added.

## In Stage Tour

Press **F8 while in a menu** to open the custom library panel. Search installed
songs by artist, title or charter; use **Sort: Artist / Sort: Charter** and the
page buttons. **Find / download more songs** opens the desktop catalog and
passes along your search text. It is a separate desktop window, not a streamed
online library inside the native Quickplay list. Close the panel with F8 or
Close. Use Quickplay's existing Artist filter to choose a song for gameplay.
Newly installed songs require restarting Stage Tour; the panel shows the
library loaded by the current game session. Keyboard/mouse operate this panel.

## Supported sources and current limits

Single-song Xbox CON/LIVE/PIRS and complete Clone Hero/Phase Shift ZIP folders
are handled by the existing importer. Search and metadata come from Rhythmverse;
song files may be on external hosts. Direct Rhythmverse/C3 links and supported
MediaFire/Google Drive file links are attempted. Drive folders, login or host
confirmation pages, store listings, unsupported archives and unavailable files
need **Open source** followed by **Import downloaded file…**, or a different
version. The downloader does not bypass sign-ins, captchas or access controls.
The file type is checked before conversion; executable downloads are rejected.

Current gameplay is Expert guitar / Arcade 5-Lane with the existing technique,
power and timing limitations described in README.md. Song imports are validated
structurally; individual songs still require a human synchronization/playtest.

Catalog preferences, cached metadata and downloaded originals stay in local
`catalog-state/` (excluded from sharing/version control). Search sends your
query to Rhythmverse; audio, library lists and local paths are not uploaded.
Provider IDs/version dates and original hashes are retained for status matching.

## Unified app and resumable queues (December 12)

Launch **Stage Tour Music** to use Find songs / My library, Import files,
Create charts and Help in one window. The older catalog and connected-generator
launchers now route here. Repeated launches bring the existing window forward.
Use **Resume queue** after a cancellation or interruption; completed items are
not repeated. A failed item remains marked Needs attention and can be selected
for retry. Keep the app open during conversion or cancel its queue first.

Google Drive quota errors are separate from Rhythmverse authentication. Choose
another available version or retry later when a host limits a file. See
`AUDIT_2026-12-12.md` for the current validation and remaining limitations.

## Changing time signatures

Authored imports support changing meters, including 6/8 and 2/4. The original
notes, sustains and tempo map are preserved. See `METER_SUPPORT.md` for validation
and the remaining in-game playtest requirement. Restart the companion after an
update, and restart Stage Tour to load added songs and the new runtime.

## Rhythmverse account

Click **Rhythmverse account…** in the catalog, sign in yourself in the embedded
Rhythmverse page, then click **Use this session**. The app checks the site's
account navigation before displaying Signed in. Retry the download afterward.
An existing Chrome sign-in does not automatically connect this app.

The embedded browser is off-record. Only Rhythmverse session cookies are saved,
encrypted with Windows DPAPI for your Windows account, under
`%LOCALAPPDATA%/StageTourCompanion/`. Passwords are not collected or stored by
the companion. Cookies are sent only to HTTPS Rhythmverse requests, including
when downloads redirect to another host. **Forget saved session** disconnects
the app without changing Chrome. Google Drive/MediaFire authentication remains
separate. Actual member-download verification requires your completed sign-in.
