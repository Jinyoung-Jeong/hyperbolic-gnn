"""Verify release archives and extract data/ and checkpoints/ safely."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir', type=Path, default=Path('downloads'))
    parser.add_argument('--destination', type=Path, default=ROOT)
    args = parser.parse_args()
    destination = args.destination.resolve()
    archives = []
    for line in (args.archive_dir / 'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        checksum, name = line.split(maxsplit=1)
        name = name.lstrip('*').strip()
        if Path(name).name != name or not name.endswith('.zip'):
            raise ValueError('Unexpected archive name')
        path = args.archive_dir / name
        if digest(path) != checksum:
            raise ValueError(f'Checksum mismatch: {name}')
        archives.append(path)
    if len(archives) != 4:
        raise ValueError('Expected the four published release archives')
    extracted = 0
    for path in archives:
        with ZipFile(path) as archive:
            planned = []
            for member in archive.infolist():
                parts = PurePosixPath(member.filename).parts
                if member.is_dir():
                    continue
                if len(parts) < 3 or parts[1] not in {'data', 'checkpoints'} or '..' in parts:
                    raise ValueError(f'Unexpected archive path: {member.filename}')
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Symbolic links are not accepted')
                target = destination.joinpath(*parts[1:]).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError('Archive path leaves the destination')
                if target.exists():
                    with archive.open(member) as stream:
                        archived = hashlib.file_digest(stream, 'sha256').hexdigest()
                    if digest(target) != archived:
                        raise FileExistsError(f'Existing file differs: {target.relative_to(destination)}')
                else:
                    planned.append((member, target))
            for member, target in planned:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output)
                extracted += 1
    print(f'PASS: verified {len(archives)} archives; extracted {extracted} new files')


if __name__ == '__main__':
    main()
