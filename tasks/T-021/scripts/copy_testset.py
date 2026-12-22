"""T-021 E015: copy the chosen test sets' maxilla/mandible meditMesh files and verify hashes.

  python tasks/T-021/scripts/copy_testset.py desktop/build/t021/e015/selection.json data/desktop_test_v1
Refuses to overwrite an existing destination folder.
"""

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCANS = REPO / "data/Scan for Labs Scan data"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    chosen = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))["chosen"]
    dest = REPO / sys.argv[2]
    if dest.exists():
        raise SystemExit(f"{dest} already exists")
    index = {c.name: c for d in SCANS.iterdir() if d.is_dir() for c in d.iterdir()}
    rows = []
    dest.mkdir(parents=True)
    for c in chosen:
        src = index[c["set"]]
        folder = dest / c["folder"]
        folder.mkdir()
        row = dict(c)
        row["source"] = str(src.relative_to(REPO)).replace("\\", "/")
        for jaw in ("upper", "lower"):
            s = src / c[f"{jaw}_file"]
            d = folder / s.name
            shutil.copy2(s, d)
            a, b = sha256(s), sha256(d)
            if a != b:
                raise SystemExit(f"hash mismatch {d}")
            row[f"{jaw}_sha256"], row[f"{jaw}_bytes"] = b, d.stat().st_size
        rows.append(row)
    with (dest / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "sets copied,", sum(r["upper_bytes"] + r["lower_bytes"] for r in rows), "bytes")


if __name__ == "__main__":
    main()
