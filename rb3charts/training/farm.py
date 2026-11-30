"""License-gated collection of open audio for continuous, auditable dataset growth.

Only CC0, CC BY and CC BY-SA are accepted by default; NC, ND and unknown
licenses are rejected. Every accepted item is written to an append-only ledger
with source, license URL and hash so any song can be traced or removed later.
Network access is injected (``fetch_json``/``download``) so the logic is testable
offline. Verify each provider's terms of use and API fields before running.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

ALLOWED_DEFAULT = ("cc0", "by", "by-sa")


def parse_cc_license(url_or_code: str | None):
    """Return a normalized code ('cc0', 'by', 'by-sa', 'by-nc', ...) or None if unknown."""
    text = (url_or_code or "").lower().strip()
    if "publicdomain/zero" in text or text in ("cc0", "cc-zero"):
        return "cc0"
    match = re.search(r"creativecommons\.org/licenses/(by(?:-[a-z]{2})*)/", text)
    if match:
        return match.group(1)
    match = re.fullmatch(r"cc[- ]?(by(?:-[a-z]{2})*)(?:[- ]?[0-9.]+)?", text)
    return match.group(1) if match else None


def license_allowed(url_or_code, allowed=ALLOWED_DEFAULT):
    return parse_cc_license(url_or_code) in allowed


def read_ledger(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect_jamendo(client_id, folder, fetch_json, download, *, limit=50, allowed=ALLOWED_DEFAULT, sleep=1.0):
    """Download license-filtered Jamendo tracks not already in the ledger; return added rows.

    Expects Jamendo API v3.0 ``tracks`` JSON with ``license_ccurl``,
    ``audiodownload_allowed`` and ``audiodownload`` (verify against current docs).
    """
    folder = Path(folder)
    (folder/"audio").mkdir(parents=True, exist_ok=True)
    ledger = folder/"ledger.jsonl"
    seen = {row["id"] for row in read_ledger(ledger)}
    payload = fetch_json(f"https://api.jamendo.com/v3.0/tracks/?client_id={client_id}&format=json&limit={limit}"
                         f"&include=licenses&audiodlformat=flac&order=popularity_total")
    added = []
    for track in payload.get("results", []):
        identifier = f"jamendo:{track['id']}"
        if identifier in seen or not track.get("audiodownload_allowed") or not license_allowed(track.get("license_ccurl"), allowed):
            continue
        target = folder/"audio"/f"jamendo-{track['id']}.flac"
        download(track["audiodownload"], target)
        row = {"id": identifier, "source": "jamendo", "title": track.get("name"), "artist": track.get("artist_name"),
               "group": f"jamendo-artist-{track.get('artist_id')}", "license": parse_cc_license(track["license_ccurl"]),
               "license_url": track["license_ccurl"], "file": str(target), "collected": time.strftime("%Y-%m-%d")}
        from .build import sha256
        row["audio_sha256"] = sha256(target)
        with ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row)+"\n")
        added.append(row)
        time.sleep(sleep)
    return added


def main(argv=None):
    """``python -m rb3charts.training.farm jamendo <folder> --client-id ID`` (safe to schedule)."""
    import argparse
    import urllib.request
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("source", choices=["jamendo"])
    p.add_argument("folder", type=Path)
    p.add_argument("--client-id", required=True)
    p.add_argument("--limit", type=int, default=50)
    a = p.parse_args(argv)

    def fetch_json(url):
        with urllib.request.urlopen(url, timeout=60) as response:
            return json.load(response)

    def download(url, path):
        urllib.request.urlretrieve(url, path)

    added = collect_jamendo(a.client_id, a.folder, fetch_json, download, limit=a.limit)
    print(f"Added {len(added)} new CC-licensed tracks to {a.folder}")


if __name__ == "__main__":
    main()
