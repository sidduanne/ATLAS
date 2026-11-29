"""Index full caption-guided crops from retained source PDFs."""
import argparse

from sqlalchemy import select

from app.config import data_path
from app.database import SessionLocal
from app.models import Document, Figure, SourceAsset
from app.services.assets import extract_figures, store_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Index discovered crops; otherwise preview counts")
    args = parser.parse_args()
    total = 0
    with SessionLocal() as db:
        ids = db.scalars(select(SourceAsset.document_id).where(SourceAsset.media_type == "application/pdf")
                         .order_by(SourceAsset.document_id)).all()
        for document_id in ids:
            if args.apply:
                db.get(Document, document_id, with_for_update=True)
            source = db.get(SourceAsset, document_id)
            pdf = data_path(source.storage_path)
            if not pdf.is_file():
                print(f"Missing retained PDF for document {document_id}", flush=True)
                db.rollback()
                continue
            present = set(db.execute(select(Figure.page_number, Figure.caption)
                          .where(Figure.document_id == document_id)))
            crops = []
            for page, image, caption in extract_figures(pdf, document_id, captioned_only=True):
                key = (page, caption.replace("\x00", ""))
                if key not in present:
                    crops.append((page, image, caption))
                    present.add(key)
            if crops and args.apply:
                created = []
                try:
                    store_figures(crops, document_id, db, created)
                    db.commit()
                except Exception:
                    db.rollback()
                    for path in created:
                        path.unlink(missing_ok=True)
                    raise
            else:
                db.rollback()
            if crops:
                print(f"{document_id}: {len(crops)}", flush=True)
            total += len(crops)
    print(f"Caption-guided crops {'indexed' if args.apply else 'to index'}: {total}")


if __name__ == "__main__":
    main()
