"""Verify the files listed in the repository SHA-256 manifest."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', action='store_true', help='Refresh hashes for the already listed files after intentional edits.')
    args = parser.parse_args()
    checked = 0
    refreshed = []
    for line in (ROOT / 'MANIFEST.sha256').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = (ROOT / relative.strip()).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f'Missing or invalid manifest entry: {relative}')
        with path.open('rb') as handle:
            actual = hashlib.file_digest(handle, 'sha256').hexdigest()
        if actual != expected and not args.update:
            raise ValueError(f'Checksum mismatch: {relative}')
        refreshed.append(f'{actual}  {relative.strip()}\n')
        checked += 1
    if args.update:
        (ROOT / 'MANIFEST.sha256').write_text(''.join(refreshed), encoding='utf-8')
        print(f'Updated hashes for {checked} listed files; no new files were added')
        return
    print(f'PASS: {checked} repository files match their SHA-256 checksums')


if __name__ == '__main__':
    main()
