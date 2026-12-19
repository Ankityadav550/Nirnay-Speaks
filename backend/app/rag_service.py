from __future__ import annotations

import hashlib
import html as html_lib
import json
import os
import re
import threading
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import faiss
import pymupdf as fitz
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    KNOWLEDGE_CORPUS_DIR,
    MAX_RAG_TOP_K,
    RAG_INDEX_DIR,
)

SUPPORTED_INGEST_EXTENSIONS = {".pdf", ".txt", ".md", ".html", ".htm"}

EVIDENCE_DISCLAIMER = (
    "Stage 6 retrieves relevant medical reference passages for evidence traceability only. "
    "Relevance scores measure semantic or lexical text similarity—not clinical accuracy, diagnostic probability, or medical advice."
)

BOILERPLATE_PATTERNS = [
    re.compile(r"^To use the sharing features on this page, please enable JavaScript\.?$", re.I),
    re.compile(r"^Return to top$", re.I),
    re.compile(r"^Skip to main content$", re.I),
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def effective_retrieval_mode(requested_mode: str) -> str:
    """
    Resolve retrieval mode safely for the runtime environment.
    - Honors explicit RAG_RETRIEVAL_MODE env var ("vector", "keyword", or "hybrid").
    - On Render (RENDER=true) when unset, defaults vector/hybrid requests to "keyword"
      (TF-IDF) to prevent 512 MB free-tier OOM kills from loading PyTorch/BGE models.
    - Everywhere else (local dev, Docker Compose, tests), preserves requested_mode.
    """
    override = os.getenv("RAG_RETRIEVAL_MODE", "").strip().lower()
    if override in {"vector", "keyword", "hybrid"}:
        return override
    if os.getenv("RENDER", "").strip().lower() == "true" and requested_mode in {"vector", "hybrid"}:
        return "keyword"
    return requested_mode


def _clean_line(line: str) -> str:
    cleaned = re.sub(r"\s+", " ", line).strip()
    for pat in BOILERPLATE_PATTERNS:
        if pat.match(cleaned):
            return ""
    return cleaned


class _StructuredHtmlExtractor(HTMLParser):
    """Extracts clean section-headed blocks from authoritative HTML articles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._skip_tags = {"script", "style", "noscript", "nav", "footer", "aside", "svg", "form", "button"}
        self._block_tags = {"h1", "h2", "h3", "h4", "p", "li", "dt", "dd", "blockquote", "tr"}
        self._heading_tags = {"h1", "h2", "h3", "h4"}
        self._in_article = False
        self._article_seen = False
        self._article_depth = 0
        self._current_tag: Optional[str] = None
        self._buf: List[str] = []
        self.blocks: List[Tuple[str, str]] = []  # (kind: 'heading'|'text', content)

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if tag in ("article", "main") and not self._in_article:
            self._in_article = True
            self._article_seen = True
            self._article_depth = 1
            return
        if self._in_article and tag in ("article", "main"):
            self._article_depth += 1

        if tag in self._skip_tags:
            self._skip_depth += 1
            return

        if self._skip_depth > 0:
            return

        if tag in self._block_tags:
            self._flush_buffer()
            self._current_tag = tag

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._in_article and tag in ("article", "main"):
            self._article_depth -= 1
            if self._article_depth <= 0:
                self._flush_buffer()
                self._in_article = False
            return

        if tag in self._skip_tags and self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if self._skip_depth > 0:
            return

        if tag in self._block_tags:
            self._flush_buffer()
            self._current_tag = None

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._article_seen and not self._in_article:
            return
        self._buf.append(data)

    def _flush_buffer(self) -> None:
        raw = html_lib.unescape("".join(self._buf))
        self._buf = []
        cleaned = _clean_line(raw)
        if not cleaned:
            return
        kind = "heading" if self._current_tag in self._heading_tags else "text"
        if self._current_tag == "li":
            cleaned = f"- {cleaned}"
        self.blocks.append((kind, cleaned))

    def finalize(self) -> List[Tuple[str, str]]:
        self._flush_buffer()
        return self.blocks


def extract_segments_from_bytes(
    raw_bytes: bytes,
    filename: str,
    mime_type: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Extract ordered document segments preserving pageNumber and sectionTitle.

    Returns (segments, extracted_format).
    Raises ValueError on empty, unsupported, or unreadable files.
    """
    if not raw_bytes:
        raise ValueError("Document payload is empty.")

    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_INGEST_EXTENSIONS:
        if mime_type == "application/pdf":
            ext = ".pdf"
        elif mime_type in ("text/plain", "text/markdown"):
            ext = ".txt"
        elif mime_type == "text/html":
            ext = ".html"
        else:
            raise ValueError(
                f"Unsupported knowledge document type '{ext or mime_type}'. Allowed: PDF, TXT, MD, HTML."
            )

    segments: List[Dict[str, Any]] = []

    if ext == ".pdf":
        try:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Could not parse PDF document: {exc}") from exc

        try:
            if doc.page_count == 0:
                raise ValueError("PDF document contains no pages.")
            for idx in range(doc.page_count):
                page = doc[idx]
                page_text = page.get_text("text") or ""
                section = f"Page {idx + 1}"
                paragraphs: List[str] = []
                for raw_line in page_text.splitlines():
                    line = _clean_line(raw_line)
                    if not line:
                        continue
                    # Heuristic heading detection on short title-like lines
                    if (
                        len(line) <= 72
                        and not line.endswith((".", ",", ";", ":"))
                        and (line.istitle() or line.isupper())
                        and len(line.split()) <= 9
                    ):
                        if paragraphs:
                            segments.append(
                                {
                                    "pageNumber": idx + 1,
                                    "sectionTitle": section,
                                    "text": "\n".join(paragraphs),
                                }
                            )
                            paragraphs = []
                        section = line
                    else:
                        paragraphs.append(line)
                if paragraphs:
                    segments.append(
                        {
                            "pageNumber": idx + 1,
                            "sectionTitle": section,
                            "text": "\n".join(paragraphs),
                        }
                    )
        finally:
            doc.close()

        if not segments:
            raise ValueError(
                "No selectable text was found in this PDF (scanned PDFs without text layer are not auto-OCRed in Stage 6 source ingestion)."
            )
        return segments, "pdf"

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1", errors="replace")

    if ext in (".html", ".htm"):
        parser = _StructuredHtmlExtractor()
        parser.feed(decoded)
        blocks = parser.finalize()
        if not blocks:
            # Fallback if article/main wrapper was missing or empty
            parser_fallback = _StructuredHtmlExtractor()
            parser_fallback._article_seen = False  # noqa: SLF001
            parser_fallback.feed(re.sub(r"<(article|main)[^>]*>|</(article|main)>", "", decoded, flags=re.I))
            blocks = parser_fallback.finalize()

        current_section = "Overview"
        buffer: List[str] = []
        for kind, content in blocks:
            if kind == "heading":
                if buffer:
                    segments.append(
                        {
                            "pageNumber": None,
                            "sectionTitle": current_section,
                            "text": "\n".join(buffer),
                        }
                    )
                    buffer = []
                current_section = content[:160]
            else:
                buffer.append(content)
        if buffer:
            segments.append(
                {
                    "pageNumber": None,
                    "sectionTitle": current_section,
                    "text": "\n".join(buffer),
                }
            )
        if not segments:
            raise ValueError("No readable medical prose could be extracted from HTML document.")
        return segments, "html"

    # Plain text / Markdown
    current_section = "Document Body"
    buffer = []
    for raw_line in decoded.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("#"):
            if buffer:
                segments.append({"pageNumber": None, "sectionTitle": current_section, "text": "\n".join(buffer)})
                buffer = []
            current_section = stripped.lstrip("#").strip()[:160] or current_section
            continue
        cleaned = _clean_line(stripped)
        if not cleaned:
            if buffer:
                segments.append({"pageNumber": None, "sectionTitle": current_section, "text": "\n".join(buffer)})
                buffer = []
            continue
        if len(cleaned) <= 72 and cleaned.endswith(":") and len(cleaned.split()) <= 8:
            if buffer:
                segments.append({"pageNumber": None, "sectionTitle": current_section, "text": "\n".join(buffer)})
                buffer = []
            current_section = cleaned.rstrip(":")
            continue
        buffer.append(cleaned)

    if buffer:
        segments.append({"pageNumber": None, "sectionTitle": current_section, "text": "\n".join(buffer)})

    if not segments or sum(len(s["text"]) for s in segments) < 20:
        raise ValueError("Text document contains insufficient readable content for indexing.")
    return segments, "text"


def _split_sentences(text: str) -> List[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(normalized) if p.strip()]
    return parts or [normalized]


def chunk_segments(
    segments: List[Dict[str, Any]],
    source_meta: Dict[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    source_content_hash: str = "",
) -> List[Dict[str, Any]]:
    """
    Sentence-aware, heading-aware chunking preserving source provenance metadata.
    """
    chunk_size = max(200, min(int(chunk_size), 1500))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size // 2))

    raw_chunks: List[Dict[str, Any]] = []
    current_sentences: List[str] = []
    current_section: Optional[str] = None
    current_page: Optional[int] = None

    def flush_chunk() -> None:
        nonlocal current_sentences
        if not current_sentences:
            return
        body = " ".join(current_sentences).strip()
        if body:
            raw_chunks.append(
                {
                    "sectionTitle": current_section or "Overview",
                    "pageNumber": current_page,
                    "text": body,
                }
            )
        # Retain tail sentences fitting within chunk_overlap for continuity
        if chunk_overlap > 0:
            overlap_sents: List[str] = []
            total = 0
            for sent in reversed(current_sentences):
                if total + len(sent) > chunk_overlap and overlap_sents:
                    break
                overlap_sents.insert(0, sent)
                total += len(sent) + 1
                if total >= chunk_overlap:
                    break
            current_sentences = overlap_sents
        else:
            current_sentences = []

    for seg in segments:
        seg_section = seg.get("sectionTitle") or "Overview"
        seg_page = seg.get("pageNumber")
        sentences = _split_sentences(seg.get("text", ""))
        if not sentences:
            continue

        # Always flush across PDF page boundaries so pageNumber attribution stays exact;
        # flush across section switches once meaningful prose has accumulated.
        if current_sentences and (
            seg_page != current_page
            or (seg_section != current_section and sum(len(s) for s in current_sentences) >= max(100, chunk_size // 4))
        ):
            flush_chunk()
            current_sentences = []  # Do not bleed overlap across page/section boundaries

        current_section = seg_section
        current_page = seg_page

        for sent in sentences:
            # Handle extra-long single sentences cleanly by hard splitting on word boundaries
            if len(sent) > chunk_size:
                if current_sentences:
                    flush_chunk()
                    current_sentences = []
                words = sent.split()
                piece: List[str] = []
                for w in words:
                    candidate = " ".join(piece + [w])
                    if len(candidate) > chunk_size and piece:
                        raw_chunks.append(
                            {
                                "sectionTitle": current_section,
                                "pageNumber": current_page,
                                "text": " ".join(piece),
                            }
                        )
                        piece = [w]
                    else:
                        piece.append(w)
                if piece:
                    current_sentences = [" ".join(piece)]
                continue

            projected = sum(len(s) + 1 for s in current_sentences) + len(sent)
            if current_sentences and projected > chunk_size:
                flush_chunk()
            current_sentences.append(sent)

    if current_sentences:
        body = " ".join(current_sentences).strip()
        if body and (not raw_chunks or body != raw_chunks[-1]["text"]):
            raw_chunks.append(
                {
                    "sectionTitle": current_section or "Overview",
                    "pageNumber": current_page,
                    "text": body,
                }
            )

    created_at = _utc_now_iso()
    source_id = str(source_meta.get("sourceId") or "")
    finalized: List[Dict[str, Any]] = []
    for idx, ch in enumerate(raw_chunks):
        chunk_id = f"{source_id}__c{idx:04d}"
        finalized.append(
            {
                "chunkId": chunk_id,
                "sourceId": source_id,
                "sourceTitle": source_meta.get("title") or source_meta.get("sourceTitle") or "",
                "sourceOrganization": source_meta.get("organizationOrAuthor") or source_meta.get("sourceOrganization") or "",
                "sourceUrl": source_meta.get("url") or source_meta.get("sourceUrl") or "",
                "publicationType": source_meta.get("publicationType") or "reference_manual",
                "topics": list(source_meta.get("topics") or []),
                "licenseInfo": source_meta.get("licenseInfo") or "",
                "reliabilityTier": source_meta.get("reliabilityTier") or "curated",
                "retrievalDate": source_meta.get("retrievalDate") or created_at,
                "version": source_meta.get("version") or "1.0",
                "pageNumber": ch["pageNumber"],
                "sectionTitle": ch["sectionTitle"],
                "chunkIndex": idx,
                "text": ch["text"],
                "contentHash": compute_sha256_text(ch["text"]),
                "sourceContentHash": source_content_hash,
                "createdAt": created_at,
            }
        )
    return finalized


class LocalEmbeddingBackend:
    """Thread-safe lazy loader for local CPU SentenceTransformer embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self._dim: Optional[int] = None

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name, device="cpu")
            dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(
                self._model, "get_sentence_embedding_dimension"
            )
            self._dim = int(dim_fn())
            return self._model

    @property
    def embedding_dim(self) -> int:
        if self._dim is None:
            self._load()
        return int(self._dim)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        model = self._load()
        vecs = model.encode(
            list(texts),
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        model = self._load()
        prompt = query.strip()
        if "bge" in self.model_name.lower() and not prompt.lower().startswith("represent this sentence"):
            prompt = f"Represent this sentence for searching relevant passages: {prompt}"
        vec = model.encode(
            [prompt],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype=np.float32)


class LocalRagVectorStore:
    """
    Persistent local FAISS (IndexIDMap2 + IndexFlatIP) + metadata store.

    All embeddings are L2-normalized so inner products match cosine similarity.
    """

    def __init__(
        self,
        index_dir: Optional[Path] = None,
        embedding_backend: Optional[LocalEmbeddingBackend] = None,
    ) -> None:
        self.index_dir = Path(index_dir or RAG_INDEX_DIR)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_path = self.index_dir / "faiss.index"
        self.meta_path = self.index_dir / "chunks_store.json"
        self.manifest_path = self.index_dir / "index_manifest.json"
        self.embedder = embedding_backend or LocalEmbeddingBackend()
        self._lock = threading.RLock()

        self._index: Optional[faiss.Index] = None
        self._dim: Optional[int] = None
        self._next_id: int = 1
        self._chunks_by_id: Dict[int, Dict[str, Any]] = {}
        self._source_to_ids: Dict[str, List[int]] = {}
        self._source_hashes: Dict[str, str] = {}
        self._source_meta: Dict[str, Dict[str, Any]] = {}
        self._load_from_disk()

    def _new_empty_index(self, dim: int) -> faiss.Index:
        base = faiss.IndexFlatIP(dim)
        return faiss.IndexIDMap2(base)

    def _load_from_disk(self) -> None:
        with self._lock:
            if self.meta_path.exists():
                payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self._next_id = int(payload.get("nextId", 1))
                self._dim = payload.get("embeddingDim")
                self._chunks_by_id = {int(k): v for k, v in (payload.get("chunksById") or {}).items()}
                self._source_to_ids = {k: list(v) for k, v in (payload.get("sourceToIds") or {}).items()}
                self._source_hashes = dict(payload.get("sourceHashes") or {})
                self._source_meta = dict(payload.get("sourceMeta") or {})
            if self.faiss_path.exists():
                self._index = faiss.read_index(str(self.faiss_path))
                self._dim = int(self._index.d)
            elif self._chunks_by_id:
                # Rehydrate index from stored chunks if faiss.index file was absent
                self.rebuild_from_chunks(list(self._chunks_by_id.values()))

    def _persist(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self._index is not None:
            faiss.write_index(self._index, str(self.faiss_path))
        meta_payload = {
            "nextId": self._next_id,
            "embeddingModel": self.embedder.model_name,
            "embeddingDim": self._dim,
            "chunksById": {str(k): v for k, v in self._chunks_by_id.items()},
            "sourceToIds": self._source_to_ids,
            "sourceHashes": self._source_hashes,
            "sourceMeta": self._source_meta,
        }
        self.meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        manifest = {
            "embeddingModel": self.embedder.model_name,
            "embeddingDim": self._dim,
            "similarityMetric": "cosine_similarity (L2-normalized inner product)",
            "totalChunks": len(self._chunks_by_id),
            "totalSources": len(self._source_to_ids),
            "faissTotal": int(self._index.ntotal) if self._index is not None else 0,
            "integrityOk": self.check_integrity()["ok"],
            "updatedAt": _utc_now_iso(),
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def check_integrity(self) -> Dict[str, Any]:
        with self._lock:
            faiss_count = int(self._index.ntotal) if self._index is not None else 0
            chunk_count = len(self._chunks_by_id)
            mapped_ids = sum(len(ids) for ids in self._source_to_ids.values())
            ok = faiss_count == chunk_count == mapped_ids
            return {
                "ok": ok,
                "faissVectors": faiss_count,
                "storedChunks": chunk_count,
                "mappedSourceLinks": mapped_ids,
            }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            integrity = self.check_integrity()
            return {
                "status": "ready" if len(self._chunks_by_id) > 0 else "empty",
                "embeddingModel": self.embedder.model_name,
                "embeddingDim": self._dim or (len(next(iter(self._chunks_by_id.values()), {})) and self.embedder.embedding_dim),
                "similarityMetric": "cosine_similarity",
                "indexPath": str(self.index_dir),
                "totalSources": len(self._source_to_ids),
                "totalChunks": len(self._chunks_by_id),
                "indexedSourceIds": list(self._source_to_ids.keys()),
                "integrity": integrity,
                "disclaimer": EVIDENCE_DISCLAIMER,
            }

    def find_duplicate_hash(self, content_hash: str, exclude_source_id: Optional[str] = None) -> Optional[str]:
        with self._lock:
            for sid, existing_hash in self._source_hashes.items():
                if existing_hash == content_hash and sid != exclude_source_id:
                    return sid
            return None

    def ingest_source_bytes(
        self,
        source_meta: Dict[str, Any],
        raw_bytes: bytes,
        filename: str,
        mime_type: Optional[str] = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        reject_duplicate_hash: bool = True,
    ) -> Dict[str, Any]:
        source_id = str(source_meta.get("sourceId") or "").strip()
        if not source_id:
            raise ValueError("sourceId is required for ingestion.")

        content_hash = compute_sha256_bytes(raw_bytes)
        with self._lock:
            dup_sid = self.find_duplicate_hash(content_hash, exclude_source_id=source_id)
            if reject_duplicate_hash and dup_sid:
                raise ValueError(
                    f"Duplicate knowledge content detected: matches already-indexed source '{dup_sid}' (SHA-256 {content_hash[:12]}...)."
                )

            segments, fmt = extract_segments_from_bytes(raw_bytes, filename=filename, mime_type=mime_type)
            chunks = chunk_segments(
                segments,
                source_meta=source_meta,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                source_content_hash=content_hash,
            )
            if not chunks:
                raise ValueError("Chunking produced zero passages from document.")

            vectors = self.embedder.encode_passages([c["text"] for c in chunks])
            dim = int(vectors.shape[1])

            # Remove previous vectors for this sourceId cleanly if updating/reprocessing
            if source_id in self._source_to_ids:
                self.remove_source(source_id, persist=False)

            if self._index is None:
                self._dim = dim
                self._index = self._new_empty_index(dim)
            elif self._dim != dim:
                raise ValueError(f"Embedding dimension mismatch: index uses {self._dim}, model produced {dim}.")

            assigned_ids: List[int] = []
            for ch in chunks:
                fid = self._next_id
                self._next_id += 1
                ch["faissId"] = fid
                assigned_ids.append(fid)
                self._chunks_by_id[fid] = ch

            id_arr = np.asarray(assigned_ids, dtype=np.int64)
            self._index.add_with_ids(vectors, id_arr)
            self._source_to_ids[source_id] = assigned_ids
            self._source_hashes[source_id] = content_hash
            self._source_meta[source_id] = {
                "sourceId": source_id,
                "title": source_meta.get("title") or "",
                "organizationOrAuthor": source_meta.get("organizationOrAuthor") or "",
                "url": source_meta.get("url") or "",
                "format": fmt,
                "contentHash": content_hash,
                "chunkCount": len(chunks),
                "indexedAt": _utc_now_iso(),
            }
            self._persist()

            return {
                "sourceId": source_id,
                "status": "indexed",
                "format": fmt,
                "contentHash": content_hash,
                "chunkCount": len(chunks),
                "embeddingModel": self.embedder.model_name,
                "embeddingDim": dim,
                "chunks": chunks,
            }

    def remove_source(self, source_id: str, persist: bool = True) -> Dict[str, Any]:
        with self._lock:
            ids = self._source_to_ids.pop(source_id, [])
            self._source_hashes.pop(source_id, None)
            self._source_meta.pop(source_id, None)
            if ids and self._index is not None:
                self._index.remove_ids(np.asarray(ids, dtype=np.int64))
            for fid in ids:
                self._chunks_by_id.pop(fid, None)
            if persist:
                self._persist()
            return {
                "sourceId": source_id,
                "removedChunks": len(ids),
                "totalRemainingChunks": len(self._chunks_by_id),
            }

    def get_source_chunks(self, source_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            ids = self._source_to_ids.get(source_id, [])
            chunks = [self._chunks_by_id[fid] for fid in ids if fid in self._chunks_by_id]
            chunks.sort(key=lambda c: c.get("chunkIndex", 0))
            return chunks

    def get_chunk_record(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """Read-only Stage 8B audit lookup verifying a chunkId inside the persisted store."""
        with self._lock:
            target = str(chunk_id or "").strip()
            if not target:
                return None
            for ch in self._chunks_by_id.values():
                if ch.get("chunkId") == target:
                    return dict(ch)
            return None

    def get_source_record(self, source_id: str) -> Optional[Dict[str, Any]]:
        """Read-only Stage 8B audit lookup returning canonical metadata for an indexed sourceId."""
        with self._lock:
            sid = str(source_id or "").strip()
            if not sid or sid not in self._source_meta:
                return None
            return dict(self._source_meta[sid])

    def rebuild_from_chunks(self, chunk_records: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        with self._lock:
            records = list(chunk_records) if chunk_records is not None else list(self._chunks_by_id.values())
            records.sort(key=lambda c: (str(c.get("sourceId", "")), int(c.get("chunkIndex", 0))))
            prev_meta = dict(self._source_meta)

            self._chunks_by_id = {}
            self._source_to_ids = {}
            self._source_hashes = {}
            self._source_meta = {}
            self._next_id = 1

            if not records:
                dim = self._dim or self.embedder.embedding_dim
                self._dim = dim
                self._index = self._new_empty_index(dim)
                self._persist()
                return self.get_status()

            vectors = self.embedder.encode_passages([r["text"] for r in records])
            dim = int(vectors.shape[1])
            self._dim = dim
            self._index = self._new_empty_index(dim)

            assigned_ids: List[int] = []
            for rec in records:
                fid = self._next_id
                self._next_id += 1
                copied = dict(rec)
                copied["faissId"] = fid
                self._chunks_by_id[fid] = copied
                sid = str(copied.get("sourceId", ""))
                self._source_to_ids.setdefault(sid, []).append(fid)
                if copied.get("sourceContentHash"):
                    self._source_hashes[sid] = copied["sourceContentHash"]
                if sid not in self._source_meta:
                    self._source_meta[sid] = prev_meta.get(
                        sid,
                        {
                            "sourceId": sid,
                            "title": copied.get("sourceTitle", ""),
                            "organizationOrAuthor": copied.get("sourceOrganization", ""),
                            "url": copied.get("sourceUrl", ""),
                            "contentHash": copied.get("sourceContentHash", ""),
                            "chunkCount": 0,
                            "indexedAt": _utc_now_iso(),
                        },
                    )
                assigned_ids.append(fid)

            for sid, ids in self._source_to_ids.items():
                if sid in self._source_meta:
                    self._source_meta[sid]["chunkCount"] = len(ids)

            self._index.add_with_ids(vectors, np.asarray(assigned_ids, dtype=np.int64))
            self._persist()
            return self.get_status()

    def _filtered_ids(self, source_id: Optional[str] = None, topic: Optional[str] = None) -> List[int]:
        topic_norm = (topic or "").strip().lower()
        matching: List[int] = []
        for fid, ch in self._chunks_by_id.items():
            if source_id and ch.get("sourceId") != source_id:
                continue
            if topic_norm and not any(topic_norm in str(t).lower() for t in (ch.get("topics") or [])):
                continue
            matching.append(fid)
        return matching

    def _keyword_scores(self, query: str, candidate_ids: List[int]) -> Dict[int, float]:
        if not candidate_ids:
            return {}
        texts = [self._chunks_by_id[fid]["text"] for fid in candidate_ids]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        try:
            doc_mat = vectorizer.fit_transform(texts)
            q_vec = vectorizer.transform([query])
            sims = cosine_similarity(q_vec, doc_mat).ravel()
        except ValueError:
            return {fid: 0.0 for fid in candidate_ids}
        return {fid: float(score) for fid, score in zip(candidate_ids, sims)}

    def _vector_scores(self, query: str, candidate_ids: Optional[List[int]] = None) -> Dict[int, float]:
        if self._index is None or self._index.ntotal == 0:
            return {}
        q_vec = self.embedder.encode_query(query)
        k = int(self._index.ntotal)
        scores, ids = self._index.search(q_vec, k)
        allowed = set(candidate_ids) if candidate_ids is not None else None
        out: Dict[int, float] = {}
        for raw_score, raw_id in zip(scores[0], ids[0]):
            fid = int(raw_id)
            if fid < 0 or fid not in self._chunks_by_id:
                continue
            if allowed is not None and fid not in allowed:
                continue
            out[fid] = float(raw_score)
        return out

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "vector",
        source_id: Optional[str] = None,
        topic: Optional[str] = None,
        min_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        cleaned_query = re.sub(r"\s+", " ", str(query or "")).strip()
        if len(cleaned_query) < 2:
            raise ValueError("Query must contain at least 2 non-whitespace characters.")

        bounded_k = max(1, min(int(top_k), MAX_RAG_TOP_K))
        mode_norm = str(mode or "vector").strip().lower()
        if mode_norm not in {"vector", "keyword", "hybrid"}:
            raise ValueError("Retrieval mode must be one of: vector, keyword, hybrid.")
        mode_norm = effective_retrieval_mode(mode_norm)

        with self._lock:
            if not self._chunks_by_id or self._index is None or self._index.ntotal == 0:
                return {
                    "query": cleaned_query,
                    "mode": mode_norm,
                    "topK": bounded_k,
                    "indexEmpty": True,
                    "totalIndexedChunks": 0,
                    "totalIndexedSources": 0,
                    "results": [],
                    "message": "Knowledge base vector index is currently empty. Ingest curated medical sources to enable evidence retrieval.",
                    "scoreType": "cosine_similarity",
                    "scoreExplanation": EVIDENCE_DISCLAIMER,
                }

            candidate_ids = self._filtered_ids(source_id=source_id, topic=topic)
            if not candidate_ids:
                return {
                    "query": cleaned_query,
                    "mode": mode_norm,
                    "topK": bounded_k,
                    "indexEmpty": False,
                    "totalIndexedChunks": len(self._chunks_by_id),
                    "totalIndexedSources": len(self._source_to_ids),
                    "results": [],
                    "message": "No indexed chunks matched the requested source/topic filters.",
                    "scoreType": "cosine_similarity" if mode_norm == "vector" else mode_norm,
                    "scoreExplanation": EVIDENCE_DISCLAIMER,
                }

            vec_scores = self._vector_scores(cleaned_query, candidate_ids) if mode_norm in {"vector", "hybrid"} else {}
            kw_scores = self._keyword_scores(cleaned_query, candidate_ids) if mode_norm in {"keyword", "hybrid"} else {}

            ranked_pairs: List[Tuple[int, float, Dict[str, Optional[float]]]] = []
            if mode_norm == "vector":
                for fid, sc in sorted(vec_scores.items(), key=lambda item: item[1], reverse=True):
                    ranked_pairs.append((fid, sc, {"vectorCosine": round(sc, 4), "keywordTfidf": None}))
                score_type = "cosine_similarity"
            elif mode_norm == "keyword":
                for fid, sc in sorted(kw_scores.items(), key=lambda item: item[1], reverse=True):
                    ranked_pairs.append((fid, sc, {"vectorCosine": None, "keywordTfidf": round(sc, 4)}))
                score_type = "tfidf_cosine_similarity"
            else:
                # Reciprocal Rank Fusion (RRF k=60) combining FAISS semantic rank + TF-IDF lexical rank
                vec_order = [fid for fid, _ in sorted(vec_scores.items(), key=lambda item: item[1], reverse=True)]
                kw_order = [
                    fid
                    for fid, sc in sorted(kw_scores.items(), key=lambda item: item[1], reverse=True)
                    if sc > 0
                ]
                vec_rank = {fid: idx + 1 for idx, fid in enumerate(vec_order)}
                kw_rank = {fid: idx + 1 for idx, fid in enumerate(kw_order)}
                rrf_k = 60.0
                fused: List[Tuple[int, float]] = []
                for fid in candidate_ids:
                    rrf = (1.0 / (rrf_k + vec_rank[fid]) if fid in vec_rank else 0.0) + (
                        1.0 / (rrf_k + kw_rank[fid]) if fid in kw_rank else 0.0
                    )
                    # Blend tie-breaker from dense cosine so semantic ordering remains deterministic
                    fused.append((fid, rrf + 0.01 * max(vec_scores.get(fid, 0.0), 0.0)))
                fused.sort(key=lambda item: item[1], reverse=True)
                for fid, sc in fused:
                    ranked_pairs.append(
                        (
                            fid,
                            sc,
                            {
                                "vectorCosine": round(vec_scores.get(fid, 0.0), 4),
                                "keywordTfidf": round(kw_scores.get(fid, 0.0), 4),
                            },
                        )
                    )
                score_type = "hybrid_rrf_score"

            results: List[Dict[str, Any]] = []
            for rank_idx, (fid, score, breakdown) in enumerate(ranked_pairs):
                if min_score is not None and score < min_score:
                    continue
                if len(results) >= bounded_k:
                    break
                ch = self._chunks_by_id[fid]
                results.append(
                    {
                        "rank": rank_idx + 1,
                        "chunkId": ch["chunkId"],
                        "text": ch["text"],
                        "relevanceScore": round(float(score), 4),
                        "scoreType": score_type,
                        "scoreBreakdown": breakdown,
                        "source": {
                            "sourceId": ch["sourceId"],
                            "title": ch["sourceTitle"],
                            "organizationOrAuthor": ch["sourceOrganization"],
                            "url": ch["sourceUrl"],
                            "publicationType": ch["publicationType"],
                            "licenseInfo": ch.get("licenseInfo", ""),
                            "reliabilityTier": ch.get("reliabilityTier", "curated"),
                            "retrievalDate": ch.get("retrievalDate", ""),
                            "version": ch.get("version", "1.0"),
                        },
                        "metadata": {
                            "pageNumber": ch.get("pageNumber"),
                            "sectionTitle": ch.get("sectionTitle"),
                            "chunkIndex": ch.get("chunkIndex"),
                            "topics": ch.get("topics", []),
                            "contentHash": ch.get("contentHash"),
                        },
                    }
                )

            return {
                "query": cleaned_query,
                "mode": mode_norm,
                "topK": bounded_k,
                "indexEmpty": False,
                "totalIndexedChunks": len(self._chunks_by_id),
                "totalIndexedSources": len(self._source_to_ids),
                "embeddingModel": self.embedder.model_name,
                "results": results,
                "scoreType": score_type,
                "scoreExplanation": EVIDENCE_DISCLAIMER,
            }


_DEFAULT_STORE: Optional[LocalRagVectorStore] = None
_STORE_LOCK = threading.Lock()


def get_rag_store() -> LocalRagVectorStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        with _STORE_LOCK:
            if _DEFAULT_STORE is None:
                _DEFAULT_STORE = LocalRagVectorStore()
    return _DEFAULT_STORE


def load_curated_corpus_manifest() -> List[Dict[str, Any]]:
    manifest_file = KNOWLEDGE_CORPUS_DIR / "corpus_manifest.json"
    if not manifest_file.exists():
        return []
    return json.loads(manifest_file.read_text(encoding="utf-8"))
