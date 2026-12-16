"""Verify the release archives and extract their data/ and checkpoints/ folders into the repository.

    python scripts/extract_release_assets.py --archive-dir downloads

Put the four ZIP files of the release and SHA256SUMS.txt in the archive folder first. Every
archive is checked against SHA256SUMS.txt before anything is written; members must lie under
data/ or checkpoints/ of the archive's top folder, links are refused, and an existing file is
accepted only if its bytes are identical.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {"scalar_burgers_data.zip", "scalar_burgers_checkpoints.zip", "shallow_water_data.zip",
            "shallow_water_checkpoints.zip"}


def sha256(stream) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive-dir", type=Path, default=Path("downloads"))
    parser.add_argument("--destination", type=Path, default=ROOT)
    arguments = parser.parse_args()
    destination = arguments.destination.resolve()
    archives = []
    for line in (arguments.archive_dir / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        checksum, name = line.split(maxsplit=1)
        name = name.lstrip("*").strip()
        if name not in ARCHIVES:
            raise ValueError(f"Unexpected archive name: {name}")
        with (arguments.archive_dir / name).open("rb") as handle:
            if sha256(handle) != checksum:
                raise ValueError(f"Checksum mismatch: {name}")
        archives.append(arguments.archive_dir / name)
    missing = ARCHIVES - {path.name for path in archives}
    if missing:
        raise ValueError(f"Missing archives: {sorted(missing)}")
    extracted = 0
    for path in archives:
        with ZipFile(path) as archive:
            planned = []
            for member in archive.infolist():
                if member.is_dir():
                    continue
                parts = PurePosixPath(member.filename).parts
                if len(parts) < 3 or parts[1] not in {"data", "checkpoints"} or ".." in parts:
                    raise ValueError(f"Unexpected archive path: {member.filename}")
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Symbolic links are not accepted")
                target = destination.joinpath(*parts[1:]).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError("Archive path leaves the destination")
                if target.exists():
                    with archive.open(member) as stream, target.open("rb") as existing:
                        if sha256(stream) != sha256(existing):
                            raise FileExistsError(f"Existing file differs: {target.relative_to(destination)}")
                else:
                    planned.append((member, target))
            for member, target in planned:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                extracted += 1
    print(f"PASS: verified {len(archives)} archives; extracted {extracted} new files")


if __name__ == "__main__":
    main()
