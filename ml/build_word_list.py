"""Build frontend/words/english.txt, the page's word list, most frequent word first.

python -m ml.build_word_list

Sources and licenses are in frontend/words/README.md. Both downloads are pinned.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
from urllib.request import urlopen

OUTPUT = Path(__file__).resolve().parent.parent / "frontend/words/english.txt"
WORDS = 30_000
GITHUB = "https://raw.githubusercontent.com"
FREQUENCIES = (
    f"{GITHUB}/wolfgarbe/SymSpell/91fe939e9c1259813ee817e95239629c5badf8ec/SymSpell/frequency_dictionary_en_82_765.txt",
    "c604e1121e398ae7c7fbf777f11e0a0f2fa66eda932cb9fba1321466cf3acd7b",
)
# Only used to leave words out, so the page never offers them. It is not copied into the repository.
UNWANTED = (
    f"{GITHUB}/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/5faf2ba42d7b1c0977169ec3611df25a3c08eb13/en",
    "af851ecef1d5f212caba17339b12ac39cc2fef7d78c74876f67237644fcee8bd",
)


def download(url: str, expected: str) -> str:
    with urlopen(url, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{url} is not the reviewed file")
    return content.decode("utf-8-sig")


def choose(frequencies: str, unwanted: str, limit: int) -> list[str]:
    """Plain words from "word count" lines, most frequent first. Of single letters, only "a" and "i" are words."""
    blocked = set(unwanted.split("\n"))
    counts = {}
    for line in frequencies.splitlines():
        word, count = line.split()
        if re.fullmatch(r"[a-z]{2,20}|[ai]", word) and word not in blocked:
            counts[word] = int(count)
    return sorted(counts, key=lambda word: (-counts[word], word))[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    words = choose(download(*FREQUENCIES), download(*UNWANTED), WORDS)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text("\n".join(words) + "\n")
    print(f"Saved {len(words):,} words to {arguments.output}")


if __name__ == "__main__":
    main()
