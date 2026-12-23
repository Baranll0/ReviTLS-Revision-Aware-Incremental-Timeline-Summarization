"""Download the ENTITIES news collection (about 0.5 GB) into data/raw/entities. Existing files are kept.

    python scripts/download_entities.py

Source: the Google Drive folder linked from github.com/complementizer/news-tls (Gholipour Ghalandari and Ifrim, 2020).
Bashar_al-Assad and Michael_Jackson are left out because they overlap with topics of T17 and Crisis.
"""

import html
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FOLDER = "1goBogd8Z38eTss2YHI70wH4KdRKggnUz"
SKIP = {"Bashar_al-Assad", "Michael_Jackson"}
FILES = {"articles.preprocessed.jsonl.gz", "keywords.json", "timelines.jsonl"}
OUT = Path("data/raw/entities")


def fetch(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError


def listing(folder: str) -> list[tuple[str, str]]:
    page = fetch(f"https://drive.google.com/embeddedfolderview?id={folder}").decode("utf-8", "replace")
    return [(html.unescape(name), i) for i, name in re.findall(r'id="entry-([\w-]+)".*?flip-entry-title">([^<]*)<', page, re.S)]


def topic(entry: tuple[str, str]) -> None:
    name, folder = entry
    if not re.fullmatch(r"[\w.\-' ]+", name) or name.startswith("."):
        raise SystemExit(f"Unexpected folder name {name!r}")
    (OUT / name).mkdir(parents=True, exist_ok=True)
    for file, i in listing(folder):
        path = OUT / name / file
        if file not in FILES or path.exists():
            continue
        data = fetch(f"https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t")
        if file.endswith(".gz") != (data[:2] == b"\x1f\x8b") or data[:1] == b"<":
            raise SystemExit(f"Google Drive did not return {name}/{file}. Run the script again later.")
        path.write_bytes(data)


def main() -> None:
    topics = [t for t in listing(FOLDER) if t[0] not in SKIP]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(topic, topics))
    complete = [d for d in OUT.iterdir() if FILES - {"keywords.json"} <= {f.name for f in d.iterdir()}]
    if len(complete) != 45:
        raise SystemExit(f"{len(complete)} of 45 topics are complete. Run the script again.")
    print("ENTITIES: 45 topics in", OUT)


if __name__ == "__main__":
    main()
