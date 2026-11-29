"""Ingest a curated local manifest with explicit provenance and reuse licenses."""
import argparse
import hashlib
import json
from pathlib import Path

from sqlalchemy import select

from app.core import SessionLocal
from app.models import SourceAsset
from app.services.ingestion import ingest_pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--pdf-dir', type=Path, help='Read PDFs by filename from this mounted directory')
    parser.add_argument('--apply', action='store_true', help='Without this flag, validate and preview only')
    parser.add_argument('--skip-missing', action='store_true', help='Process the available PDFs from a partial download')
    parser.add_argument('--limit', type=int, help='Stop after this many new imports')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    entries = json.loads(args.manifest.read_text())['documents']
    prepared = []
    for entry in entries:
        entry_path = Path(entry['path'])
        path = (args.pdf_dir / entry_path.name if args.pdf_dir else args.manifest.resolve().parent / entry_path).resolve()
        if args.skip_missing and not path.is_file():
            continue
        if not path.is_file() or path.suffix.lower() != '.pdf':
            parser.error(f'Expected a local PDF: {path}')
        if not entry.get('source_url') or not entry.get('license'):
            parser.error(f'Provide source_url and an actual reuse license for {path.name}')
        if len(entry.get('title', '')) > 500 or len(entry['license']) > 200 or len(path.name) > 255:
            parser.error(f'Title, filename or license exceeds the stored limit: {path.name}')
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if entry.get('sha256', checksum) != checksum:
            parser.error(f'PDF checksum differs from the pinned manifest: {path.name}')
        prepared.append((entry, path, checksum))
    with SessionLocal() as db:
        imported = 0
        for entry, path, checksum in prepared:
            previous = db.scalar(select(SourceAsset).where(SourceAsset.sha256 == checksum))
            if previous:
                print(f'SKIP {path.name}: already stored as document {previous.document_id}')
                continue
            if not args.apply:
                print(f'WOULD IMPORT {path.name}: {entry["license"]} / {entry["source_url"]}')
                continue
            result = ingest_pdf(path, path.name, db, title=entry.get('title'),
                                source_url=entry['source_url'], license=entry['license'])
            print(json.dumps(result), flush=True)
            imported += 1
            if imported == args.limit:
                break


if __name__ == '__main__':
    main()
