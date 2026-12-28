"""Downloads Zenodo record 7233563 and compares every file with its MD5.

    python download.py <data folder>

Files that are already there and complete are left alone.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen

RECORD = "https://zenodo.org/api/records/7233563"


def md5(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with urlopen(RECORD) as answer:
        files = json.load(answer)["files"]
    for entry in files:
        path, expected = folder / Path(entry["key"]).name, entry["checksum"].removeprefix("md5:")
        if not (path.exists() and md5(path) == expected):
            with urlopen(entry["links"]["self"]) as source, path.open("wb") as target:
                shutil.copyfileobj(source, target, 1 << 20)
            if md5(path) != expected:
                raise SystemExit(f"{path.name}: the MD5 differs, run this again")
        print("ok", path.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
