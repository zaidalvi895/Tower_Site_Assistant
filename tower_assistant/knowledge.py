"""Load the three reference TXT files and chunk them.

Each file has a short header (title, revision) followed by sections that start
with a line of the form ``EM-02 | NS-200 A-17: elevated cabinet temperature``.
We split on those section headers first (so a chunk never straddles two
sections), then split long sections with LangChain's
RecursiveCharacterTextSplitter. Every chunk keeps:

* ``section_id``  - stable identifier from the source (EM-02, TG-06, SOP-05 ...)
* ``source``      - relative source path (knowledge_base/equipment_manual.txt)
* ``chunk_id``    - our own unique ID: ``<section_id>#c<n>``
* ``revision``    - document revision from the header
* ``models`` / ``codes`` - identifiers mentioned in the section (for filtering)

A short contextual header ("[EM-02] NS-200 A-17: elevated cabinet temperature")
is prepended to every chunk so that sub-chunks keep their topic.
"""
from __future__ import annotations

import re
from functools import lru_cache

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .ids import find_codes, find_models

SECTION_HEADER_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2})\s*\|\s*(.+)$")
REVISION_RE = re.compile(r"Revision\s+([\d.]+)\s*\|\s*([\d-]+)")


def _parse_file(prefix: str, path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    doc_title = lines[1].strip() if len(lines) > 1 else path.stem
    rev = REVISION_RE.search(text)
    revision = f"{rev.group(1)} ({rev.group(2)})" if rev else "unknown"

    sections: list[dict] = []
    current = None
    for line in lines:
        m = SECTION_HEADER_RE.match(line.strip())
        if m:
            current = {"section_id": m.group(1), "title": m.group(2).strip(), "body": []}
            sections.append(current)
        elif current is not None and line.strip():
            current["body"].append(line.strip())
    rel = path.relative_to(config.PROJECT_ROOT).as_posix()
    for s in sections:
        s["body"] = " ".join(s["body"])
        s["source"] = rel
        s["doc_title"] = doc_title
        s["revision"] = revision
        s["doc_prefix"] = prefix
    return sections


@lru_cache(maxsize=1)
def load_sections() -> tuple[dict, ...]:
    out: list[dict] = []
    for prefix, path in config.KB_FILES.items():
        out.extend(_parse_file(prefix, path))
    return tuple(out)


@lru_cache(maxsize=4)
def load_chunks(chunk_size: int = config.CHUNK_SIZE,
                chunk_overlap: int = config.CHUNK_OVERLAP) -> tuple[Document, ...]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[". ", "; ", ", ", " "],
        keep_separator="end",
    )
    docs: list[Document] = []
    seen_ids: set[str] = set()
    for s in load_sections():
        header = f"[{s['section_id']}] {s['title']}"
        section_text = f"{s['title']}. {s['body']}"
        models = find_models(section_text)
        codes = find_codes(section_text)
        # The section title names the model/code the section is *about*
        # (e.g. "NS-200 A-17: ..."). Body mentions can be cross-references
        # ("Do not use the NS-200 temperature guidance").
        primary_models = find_models(s["title"])
        primary_codes = find_codes(s["title"])
        pieces = splitter.split_text(s["body"])
        for i, piece in enumerate(pieces, start=1):
            chunk_id = f"{s['section_id']}#c{i}"
            assert chunk_id not in seen_ids, chunk_id
            seen_ids.add(chunk_id)
            docs.append(
                Document(
                    page_content=f"{header}\n{piece.strip()}",
                    metadata={
                        "chunk_id": chunk_id,
                        "section_id": s["section_id"],
                        "section_title": s["title"],
                        "source": s["source"],
                        "doc_title": s["doc_title"],
                        "doc_prefix": s["doc_prefix"],
                        "revision": s["revision"],
                        "models": models,
                        "codes": codes,
                        "primary_models": primary_models,
                        "primary_codes": primary_codes,
                        "chunk_index": i,
                        "n_chunks_in_section": len(pieces),
                    },
                )
            )
    return tuple(docs)


def section_lookup() -> dict[str, dict]:
    return {s["section_id"]: s for s in load_sections()}
