"""Owned source files and figure extraction; all writes are confined to DATA_DIR."""
import hashlib
import io
import re
import shutil
from uuid import uuid4

import pymupdf
from PIL import Image
from sqlalchemy import select

from app.config import data_path
from app.models import Document, Figure, SourceAsset
from app.services.clip import embed_images

FIGURE_CAPTION = re.compile(r"^Fig(?:ure|\.)\s+\d+\s*[.:]", re.IGNORECASE)


def save_source(path, document_id, media_type, source_url=None, license=None):
    suffix = {"application/pdf": ".pdf", "text/plain": ".txt"}.get(media_type, ".png")
    relative = f"sources/{document_id}/{uuid4().hex}{suffix}"
    target = data_path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(path, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return SourceAsset(document_id=document_id, storage_path=relative, sha256=digest,
                       media_type=media_type, source_url=source_url, license=license)


def captioned_rectangles(page, rectangles):
    """Associate bottom captions with nearby diagram components above them."""
    blocks = [(pymupdf.Rect(*b[:4]), " ".join(b[4].split())) for b in page.get_text("blocks", sort=True)
              if b[6] == 0 and b[4].strip()]
    for index, (caption_box, caption) in enumerate(blocks):
        if not FIGURE_CAPTION.match(caption):
            continue
        band = caption_box + (-24, -230, 24, 0)
        candidates = [r for r in rectangles if r.y1 <= caption_box.y0 + 3 and
                      r.y1 >= caption_box.y0 - 85 and (r & band).get_area() >= r.get_area() * 0.6]
        if not candidates:
            continue
        crop = pymupdf.Rect(candidates[0])
        for component in candidates[1:]:
            crop |= component
        # Include detached diagram labels, while excluding body-text blocks and the caption itself.
        label_band = crop + (-26, -55, 26, 16)
        for box, _ in blocks:
            if box.y1 <= caption_box.y0 and box.height < 22 and label_band.contains(box):
                crop |= box
        if crop.width < 65 or crop.height < 42:
            continue
        end = caption_box.y1
        for box, continuation in blocks[index + 1:]:
            if box.y0 > end + 4:
                break
            if box.y0 >= end - 1 and abs(box.x0 - caption_box.x0) < 8 and not FIGURE_CAPTION.match(continuation):
                caption += " " + continuation
                end = box.y1
        yield (crop + (-5, -5, 5, 5)) & page.rect, caption[:1000]


def extract_figures(pdf_path, document_id, *, captioned_only=False):
    """Extract embedded raster figures plus vector drawing clusters as rendered crops."""
    items = []
    with pymupdf.open(str(pdf_path)) as pdf:
        for page_number, page in enumerate(pdf, 1):
            rectangles, components = [], []
            for image in page.get_image_info():
                rect = pymupdf.Rect(image["bbox"]) & page.rect
                if rect.width >= 20 and rect.height >= 18:
                    components.append(rect)
                if rect.width >= 32 and rect.height >= 32 and rect not in rectangles:
                    rectangles.append(rect)
            # Diagram-heavy scientific PDFs often contain vector drawings, not images.
            if hasattr(page, "cluster_drawings"):
                for rect in page.cluster_drawings():
                    rect = rect & page.rect
                    if rect.width >= 20 and rect.height >= 18:
                        components.append(rect)
                    if rect.width >= 60 and rect.height >= 40 and not any(rect.intersects(r) for r in rectangles):
                        rectangles.append(rect)
            crops = list(captioned_rectangles(page, components))
            if not captioned_only:
                crops.extend((rect, page.get_text("text", clip=rect + (-10, -10, 10, 60)).strip()[:1000])
                             for rect in rectangles
                             if not any((rect & full).get_area() >= rect.get_area() * 0.92 for full, _ in crops))
            for rect, caption in crops:
                pix = page.get_pixmap(clip=rect, matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                image.thumbnail((1600, 1600))
                items.append((page_number, image, caption))
    return items


def store_figures(items, document_id, db, created_paths):
    count = 0
    for start in range(0, len(items), 8):
        batch = items[start:start + 8]
        vectors = embed_images([item[1] for item in batch])
        for (page, image, caption), vector in zip(batch, vectors, strict=True):
            relative = f"figures/{document_id}/{uuid4().hex}.png"
            target = data_path(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            created_paths.append(target)
            image.save(target)
            db.add(Figure(document_id=document_id, page_number=page, caption=caption.replace("\x00", ""),
                          storage_path=relative, embedding=vector))
            count += 1
    return count


def attach_pdf(path, document: Document, db):
    if db.get(SourceAsset, document.id):
        raise ValueError("This document already has a source. Upload it as a new document instead.")
    created = []
    try:
        source = save_source(path, document.id, "application/pdf")
        created.append(data_path(source.storage_path))
        db.add(source)
        count = store_figures(extract_figures(path, document.id), document.id, db, created)
        db.commit()
        return {"document_id": document.id, "figures_created": count}
    except Exception:
        db.rollback()
        for target in created:
            target.unlink(missing_ok=True)
        raise
