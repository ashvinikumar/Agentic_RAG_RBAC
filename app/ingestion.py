import hashlib
from pathlib import Path
from typing import Any, Dict, List

from app.config import settings
from app.rbac import parse_role_to_tier


def compute_chunk_id(source_name: str, page_number: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_name}:{page_number}:{text}".encode("utf-8")).hexdigest()[:20]
    return f"{Path(source_name).stem}_p{page_number}_{digest}"


def extract_pdf_pages(pdf_path: str | Path) -> List[Dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: List[Dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        content = (page.extract_text() or "").strip()
        if content:
            pages.append({"page": idx, "text": content})
    return pages


def chunk_pages_with_llamaindex(
    pages: List[Dict[str, Any]],
    source_name: str,
    required_role: str,
    department: str = "general",
) -> List[Dict[str, Any]]:
    """
    Chunk extracted PDF pages using LlamaIndex SentenceSplitter (with deterministic
    sliding-window fallback) and stamp hierarchical RBAC clearance metadata.
    """
    tier = int(parse_role_to_tier(required_role))
    chunks: List[Dict[str, Any]] = []

    try:
        from llama_index.core import Document as LlamaDocument
        from llama_index.core.node_parser import SentenceSplitter

        splitter = SentenceSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        for p in pages:
            doc = LlamaDocument(
                text=p["text"],
                metadata={"source": source_name, "page": p["page"]},
            )
            for node in splitter.get_nodes_from_documents([doc]):
                text = node.get_content().strip()
                if not text:
                    continue
                chunks.append(
                    {
                        "id": compute_chunk_id(source_name, p["page"], text),
                        "text": text,
                        "metadata": {
                            "source": source_name,
                            "page": int(p["page"]),
                            "required_role": required_role.lower(),
                            "clearance_level": tier,
                            "department": department.lower(),
                        },
                    }
                )
    except ImportError:
        step = max(1, settings.chunk_size - settings.chunk_overlap)
        for p in pages:
            raw = p["text"]
            for offset in range(0, len(raw), step):
                segment = raw[offset : offset + settings.chunk_size].strip()
                if not segment:
                    continue
                chunks.append(
                    {
                        "id": compute_chunk_id(source_name, p["page"], segment),
                        "text": segment,
                        "metadata": {
                            "source": source_name,
                            "page": int(p["page"]),
                            "required_role": required_role.lower(),
                            "clearance_level": tier,
                            "department": department.lower(),
                        },
                    }
                )

    return chunks


class ChromaIngestionPipeline:
    """Dense embedding & ChromaDB persistence pipeline with RBAC metadata indexing."""

    def __init__(self) -> None:
        self._client = None
        self._collection = None
        self._embedder = None

    def _ensure_initialized(self) -> None:
        if self._collection is not None:
            return
        import chromadb
        from langchain_huggingface import HuggingFaceEmbeddings

        Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        required_role: str = "junior",
        department: str = "general",
    ) -> Dict[str, Any]:
        self._ensure_initialized()
        source_name = Path(pdf_path).name
        pages = extract_pdf_pages(pdf_path)
        chunks = chunk_pages_with_llamaindex(
            pages=pages,
            source_name=source_name,
            required_role=required_role,
            department=department,
        )
        if not chunks:
            return {"source": source_name, "pages": len(pages), "indexed_chunks": 0}

        # Deduplicate chunk IDs within batch
        unique_by_id = {c["id"]: c for c in chunks}
        deduped = list(unique_by_id.values())

        texts = [c["text"] for c in deduped]
        embeddings = self._embedder.embed_documents(texts)
        self._collection.upsert(
            ids=[c["id"] for c in deduped],
            documents=texts,
            embeddings=embeddings,
            metadatas=[c["metadata"] for c in deduped],
        )
        return {
            "source": source_name,
            "pages": len(pages),
            "indexed_chunks": len(deduped),
            "clearance_level": int(parse_role_to_tier(required_role)),
            "department": department,
        }
