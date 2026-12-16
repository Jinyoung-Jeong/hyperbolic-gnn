"""Verify the repository manifest (text with LF line endings, binary files byte for byte).

    python scripts/verify_checksums.py            # check
    python scripts/verify_checksums.py --update   # rewrite the manifest for the tracked files
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"


def sha256(path: Path) -> str:
    # Windows Git checkouts can replace LF by CRLF. Never normalize weights, data or media.
    if path.suffix in {".py", ".sh", ".toml", ".md", ".json", ".txt", ".cff", ".csv"} or path.name in {
        ".gitattributes", ".gitignore", "LICENSE"
    }:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update", action="store_true", help="list every file tracked by git (needs git)")
    arguments = parser.parse_args()
    if arguments.update:
        tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                                 capture_output=True).stdout.decode("utf-8").rstrip("\0").split("\0")
        lines = [f"{sha256(ROOT / name)}  {name}\n" for name in sorted(tracked) if name != MANIFEST.name]
        MANIFEST.write_text("".join(lines), encoding="utf-8", newline="\n")
        print(f"Wrote {len(lines)} entries to {MANIFEST.name}")
        return
    checked = 0
    for line in MANIFEST.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = (ROOT / relative.strip()).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f"Missing or invalid manifest entry: {relative}")
        if sha256(path) != expected:
            raise SystemExit(f"Checksum mismatch: {relative}")
        checked += 1
    print(f"PASS: {checked} repository files match their SHA-256 checksums")


if __name__ == "__main__":
    main()
