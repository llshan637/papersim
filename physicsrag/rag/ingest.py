"""Document ingestion: PDF parsing, wiki text cleaning, and physics-aware chunking."""

import hashlib
import os
import re
import subprocess
from typing import List, Dict, Optional

from physicsrag.rag.config import DOCS_DIR, PARSED_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def parse_pdf_pypdf(pdf_path: str) -> str:
    """Extract text from a PDF using pypdf."""
    from pypdf import PdfReader
    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def parse_pdf_marker(pdf_path: str, output_dir: str) -> str:
    """Extract text from a PDF using marker_single CLI (better for scanned PDFs)."""
    marker_bin = "/opt/miniconda3/bin/marker_single"
    if not os.path.exists(marker_bin):
        marker_bin = "marker_single"

    subprocess.run(
        [marker_bin, pdf_path, "--output_dir", output_dir],
        capture_output=True,
        timeout=300,
    )

    # marker outputs to a subdirectory named after the file
    basename = os.path.splitext(os.path.basename(pdf_path))[0]
    md_path = os.path.join(output_dir, basename, f"{basename}.md")
    if not os.path.exists(md_path):
        # Try alternative path patterns
        for root, dirs, files in os.walk(output_dir):
            for f in files:
                if f.endswith(".md"):
                    md_path = os.path.join(root, f)
                    break

    if os.path.exists(md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            return f.read()
    return ""


def parse_pdf(pdf_path: str) -> str:
    """Parse a PDF, trying pypdf first, falling back to marker for scanned docs."""
    text = parse_pdf_pypdf(pdf_path)

    # Heuristic: if pypdf output is garbled (very short relative to file size,
    # or high ratio of non-printable characters), try marker
    file_size = os.path.getsize(pdf_path)
    if len(text) < file_size * 0.01 or _garbled_ratio(text) > 0.1:
        basename = os.path.splitext(os.path.basename(pdf_path))[0]
        parsed_md = os.path.join(PARSED_DIR, f"{basename}.md")

        # Check if we already have a cached marker parse
        if os.path.exists(parsed_md):
            with open(parsed_md, "r", encoding="utf-8") as f:
                return f.read()

        marker_text = parse_pdf_marker(pdf_path, PARSED_DIR)
        if marker_text:
            with open(parsed_md, "w", encoding="utf-8") as f:
                f.write(marker_text)
            return marker_text

    # Cache the pypdf result too
    basename = os.path.splitext(os.path.basename(pdf_path))[0]
    parsed_md = os.path.join(PARSED_DIR, f"{basename}.md")
    if not os.path.exists(parsed_md):
        with open(parsed_md, "w", encoding="utf-8") as f:
            f.write(text)

    return text


def _garbled_ratio(text: str) -> float:
    """Fraction of characters that are non-printable/non-ASCII."""
    if not text:
        return 1.0
    non_printable = sum(1 for c in text if ord(c) > 127 or (ord(c) < 32 and c not in '\n\r\t'))
    return non_printable / len(text)


def clean_wiki_text(text: str) -> str:
    """Clean Wikipedia text: convert displaystyle LaTeX, normalize headers."""
    # Replace {\displaystyle EXPR} blocks (possibly multi-line) with $EXPR$
    text = re.sub(
        r'\{\\displaystyle\s+([^}]+)\}',
        r'$\1$',
        text,
    )

    # Remove lines that are just whitespace + single short math fragments
    # (leftover MathML artifacts)
    text = re.sub(r'\n\s{4,}[A-Za-z_]\s*\n', '\n', text)

    # Normalize Wikipedia-style == headers == to markdown # headers
    def _header_repl(m):
        level = len(m.group(1)) - 1  # == is h2, === is h3, etc.
        level = max(1, min(level, 6))
        return '#' * level + ' ' + m.group(2).strip()

    text = re.sub(
        r'^(={2,})\s*(.*?)\s*\1\s*$',
        _header_repl,
        text,
        flags=re.MULTILINE,
    )

    # Collapse multiple blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def chunk_document(
    text: str,
    source: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict]:
    """Split document text into chunks with metadata.

    Respects section boundaries, paragraph breaks, and equation blocks.
    Each chunk is prefixed with source and section info.
    """
    chunks = []
    current_section = "Introduction"

    # Split into sections first
    sections = _split_into_sections(text)

    for section_title, section_text in sections:
        if section_title:
            current_section = section_title

        paragraphs = section_text.split('\n\n')
        current_chunk_parts = []
        current_chunk_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_len = len(para)

            # If this single paragraph exceeds chunk_size, split it further
            if para_len > chunk_size:
                # Flush current chunk first
                if current_chunk_parts:
                    chunk_text = _make_chunk(current_chunk_parts, source, current_section)
                    chunks.append(_chunk_dict(chunk_text, source, current_section))
                    # Keep overlap from end of current chunk
                    overlap_text = '\n\n'.join(current_chunk_parts)[-overlap:]
                    current_chunk_parts = [overlap_text] if overlap_text else []
                    current_chunk_len = len(overlap_text) if overlap_text else 0

                # Split large paragraph by sentences
                for sub_chunk in _split_large_text(para, chunk_size):
                    chunk_text = _make_chunk([sub_chunk], source, current_section)
                    chunks.append(_chunk_dict(chunk_text, source, current_section))
                current_chunk_parts = []
                current_chunk_len = 0
                continue

            # Would adding this paragraph exceed the limit?
            if current_chunk_len + para_len + 2 > chunk_size and current_chunk_parts:
                chunk_text = _make_chunk(current_chunk_parts, source, current_section)
                chunks.append(_chunk_dict(chunk_text, source, current_section))

                # Keep overlap
                full_text = '\n\n'.join(current_chunk_parts)
                overlap_text = full_text[-overlap:] if len(full_text) > overlap else full_text
                current_chunk_parts = [overlap_text]
                current_chunk_len = len(overlap_text)

            current_chunk_parts.append(para)
            current_chunk_len += para_len + 2

        # Flush remaining
        if current_chunk_parts:
            chunk_text = _make_chunk(current_chunk_parts, source, current_section)
            chunks.append(_chunk_dict(chunk_text, source, current_section))

    return chunks


def _split_into_sections(text: str) -> List[tuple]:
    """Split text into (section_title, section_body) pairs."""
    # Match markdown headers or wiki-style headers
    header_pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)

    sections = []
    last_end = 0
    last_title = None

    for match in header_pattern.finditer(text):
        # Everything before this header belongs to the previous section
        if match.start() > last_end:
            body = text[last_end:match.start()].strip()
            if body:
                sections.append((last_title, body))

        last_title = match.group(2).strip()
        last_end = match.end()

    # Remaining text
    if last_end < len(text):
        body = text[last_end:].strip()
        if body:
            sections.append((last_title, body))

    # If no headers found, return whole text as one section
    if not sections:
        sections = [(None, text)]

    return sections


def _make_chunk(parts: List[str], source: str, section: str) -> str:
    """Assemble chunk text with source/section prefix."""
    prefix = f"[Source: {source} | Section: {section}]\n"
    return prefix + '\n\n'.join(parts)


def _chunk_dict(text: str, source: str, section: str) -> Dict:
    """Create a chunk dictionary with metadata."""
    chunk_id = hashlib.md5(text.encode()).hexdigest()[:12]
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {
            "source": source,
            "section": section,
        },
    }


def _split_large_text(text: str, max_size: int) -> List[str]:
    """Split text that exceeds max_size by sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    parts = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 > max_size and current:
            parts.append(current.strip())
            current = sentence
        else:
            current = current + " " + sentence if current else sentence

    if current.strip():
        parts.append(current.strip())

    return parts if parts else [text]


def ingest_all(docs_dir: str = DOCS_DIR) -> List[Dict]:
    """Ingest all documents from the docs directory.

    Returns a list of chunk dictionaries ready for embedding.
    """
    all_chunks = []

    for filename in sorted(os.listdir(docs_dir)):
        filepath = os.path.join(docs_dir, filename)

        if filename.endswith('.pdf'):
            print(f"  Parsing PDF: {filename}...")
            text = parse_pdf(filepath)
            if not text.strip():
                print(f"    WARNING: No text extracted from {filename}")
                continue

        elif filename.endswith('.txt'):
            print(f"  Reading text: {filename}...")
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
            if 'wiki_' in filename:
                text = clean_wiki_text(text)

        else:
            continue

        chunks = chunk_document(text, source=filename)
        print(f"    → {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"\nTotal: {len(all_chunks)} chunks from {docs_dir}")
    return all_chunks
