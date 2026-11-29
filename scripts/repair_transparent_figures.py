"""Rebuild legacy transparent image previews and their CLIP embeddings."""
import argparse
from uuid import uuid4

from PIL import Image
from sqlalchemy import select

from app.config import data_path
from app.database import SessionLocal
from app.models import Figure, SourceAsset
from app.services.clip import embed_images
from app.services.images import figure_preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Save repaired previews and update CLIP vectors")
    args = parser.parse_args()
    repaired = 0
    with SessionLocal() as db:
        sources = db.scalars(select(SourceAsset.document_id).where(SourceAsset.media_type == "image/png")).all()
        for document_id in sources:
            source = db.get(SourceAsset, document_id)
            path = data_path(source.storage_path)
            if not path.is_file():
                print(f"Missing image source for document {document_id}")
                continue
            with Image.open(path) as original:
                if original.convert("RGBA").getchannel("A").getextrema()[0] == 255:
                    continue
                preview = figure_preview(original)
            query = select(Figure).where(Figure.document_id == document_id)
            if args.apply:
                query = query.with_for_update()
            figures = db.scalars(query).all()
            if len(figures) != 1:
                print(f"Expected one figure for document {document_id}, found {len(figures)}")
                db.rollback()
                continue
            figure = figures[0]
            current = data_path(figure.storage_path)
            if current.is_file():
                with Image.open(current) as existing:
                    existing = existing.convert("RGB")
                    if existing.size == preview.size and existing.tobytes() == preview.tobytes():
                        db.rollback()
                        continue
            print(f'{"Repairing" if args.apply else "Would repair"} figure {figure.id}')
            if args.apply:
                relative = f"figures/{document_id}/{uuid4().hex}.png"
                target = data_path(relative)
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    preview.save(target)
                    figure.embedding = embed_images([preview])[0]
                    figure.storage_path = relative
                    db.commit()
                except Exception:
                    db.rollback()
                    target.unlink(missing_ok=True)
                    raise
                # Keep the old file available for requests that already resolved its path.
            repaired += 1
    print(f"Figures {'repaired' if args.apply else 'to repair'}: {repaired}")


if __name__ == "__main__":
    main()
