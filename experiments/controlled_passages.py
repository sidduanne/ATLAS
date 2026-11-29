"""Construct reproducible, explicitly controlled labels from licensed papers."""
import hashlib
import json
import re

import numpy as np
from sqlalchemy import select

from app.models import Passage, SourceAsset
from app.services.embeddings import embed_texts


def controlled_passages(db, manifest, group_count=36):
    urls = sorted({entry["source_url"] for entry in json.loads(manifest.read_text())["documents"]})
    rows = db.execute(select(SourceAsset.source_url, Passage.id, Passage.page_number,
                             Passage.content, Passage.embedding)
                      .join(Passage, Passage.document_id == SourceAsset.document_id)
                      .where(SourceAsset.source_url.in_(urls), Passage.embedding.is_not(None))
                      .order_by(SourceAsset.source_url, Passage.id))
    by_paper = {}
    for url, passage_id, page, content, vector in rows:
        by_paper.setdefault(url, []).append((passage_id, page, content, vector))

    pairs = []
    seen = set()
    reference_year = re.compile(r"\b(?:19|20)\d{2}\.")
    for url in sorted(by_paper, key=lambda value: hashlib.sha256(value.encode()).hexdigest()):
        passages = by_paper[url]
        intro = next((p for p in passages if p[1] == 2 and len(p[2].split()) >= 110), None)
        references = next((p for p in passages if p[1] and p[1] > 4 and
                           len(reference_year.findall(p[2])) >= 4 and
                           ("Proceedings of" in p[2] or "preprint arXiv" in p[2])), None)
        if intro and references:
            signatures = {" ".join(p[2].lower().split()) for p in (intro, references)}
            if signatures & seen:
                continue
            seen.update(signatures)
            pairs.append((url, intro, references))
        if len(pairs) == group_count:
            break
    if len(pairs) < group_count:
        raise ValueError(f"Need {group_count} imported papers with usable body and reference passages; found {len(pairs)}")

    # Retain a quarter of the words with no extra marker that a model could trivially learn.
    corruptions = [" ".join(body[2].split()[::4]) for _, body, _ in pairs]
    corrupted_embeddings = embed_texts(corruptions)
    features, labels, ids, groups, provenance = [], [], [], [], []
    for group, ((url, body, refs), corrupt_vector) in enumerate(zip(pairs, corrupted_embeddings, strict=True)):
        examples = [
            ("relevant", body, body[3]),
            ("duplicate", body, body[3]),
            ("malformed", body, corrupt_vector),
            ("irrelevant", refs, refs[3]),
        ]
        for label, passage, vector in examples:
            item_id = f"{passage[0]}:{label}"
            features.append(vector)
            labels.append(label)
            ids.append(item_id)
            groups.append(group)
            provenance.append({"item_id": item_id, "source_url": url, "page": passage[1],
                               "label": label, "base_passage_id": passage[0]})
    return np.array(features), np.array(labels), ids, np.array(groups), provenance
