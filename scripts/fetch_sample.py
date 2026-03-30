#!/usr/bin/env python3
"""Download the default Wikimedia *Octopus vulgaris* sample clip (~30 s, CC-licensed)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

URL = "https://upload.wikimedia.org/wikipedia/commons/f/f4/Moving_Octopus_Vulgaris_2005-01-14.ogv"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dest = root / "data" / "octopus_sample.ogv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Already present: {dest}")
        return
    print(f"Downloading to {dest} ...")
    urllib.request.urlretrieve(URL, dest)
    print("Done.")


if __name__ == "__main__":
    main()
