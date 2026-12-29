import time
from collections import defaultdict
from typing import Any, Dict, List

from app.audit import AuditLogger
from app.config import settings
from app.rbac import UserContext, build_chroma_rbac_filter, verify_and_filter_chunks


def reciprocal_rank_fusion(
    ranked_lists: List[List[Dict[str, Any]]], k: int = 60, top_n: int = 5
) -> List[Dict[str, Any]]:
    """Fuse multi-query dense retrieval results via Reciprocal Rank Fusion (RRF)."""
    rrf_scores: Dict[str, float] = defaultdict(float)
    chunk_lookup: Dict[str, Dict[str, Any]] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            cid = item["id"]
            rrf_scores[cid] += 1.0 / (k + rank)
            if cid not in chunk_lookup or item.get("similarity", 0.0) > chunk_lookup[cid].get("similarity", 0.0):
                chunk_lookup[cid] = dict(item)

    fused: List[Dict[str, Any]] = []
    for cid, score in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]:
        entry = chunk_lookup[cid]
        entry["rrf_score"] = round(score, 5)
        fused.append(entry)
    return fused


class AgenticRAGEngine:
    """
    Multi-stage Agentic RAG orchestrator:
    1. Query decomposition / expansion via LangChain + Ollama (LLaMA 3).
    2. Hierarchical RBAC metadata-filtered retrieval from ChromaDB + RRF fusion.
    3. Defense-in-depth post-retrieval clearance guard.
    4. Grounded answer generation with citations OR transparent general-LLM reasoning fallback.
    """

    def __init__(self, audit_logger: AuditLogger | None = None) -> None:
        self.audit = audit_logger or AuditLogger(settings.audit_log_path)
        self._llm = None
        self._embedder = None
        self._collection = None

    def _ensure_backends(self) -> None:
        if self._collection is not None:
            return
        import chromadb
        from langchain_community.llms import Ollama
        from langchain_huggingface import HuggingFaceEmbeddings

        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection = client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )
        self._llm = Ollama(
            base_url=settings.ollama_base_url,
            model=settings.llm_model,
            temperature=0.1,
        )

    def expand_query(self, query: str) -> List[str]:
        prompt = (
            "You are a search query optimizer for an enterprise RAG engine.\n"
            "Generate 2 concise semantic search variations for the question below, "
            "one per line, with no numbering or bullets.\n\n"
            f"Question: {query}\nVariations:"
        )
        try:
            raw = self._llm.invoke(prompt)
            variants = [
                line.strip(" -•1234567890.")
                for line in raw.splitlines()
                if len(line.strip()) > 5
            ][:2]
        except Exception:
            variants = []
        return [query] + [v for v in variants if v.lower() != query.lower()]

    def retrieve_for_user(
        self, expanded_queries: List[str], user: UserContext, department_scope: str | None = None
    ) -> tuple[List[Dict[str, Any]], int]:
        where_filter = build_chroma_rbac_filter(user, department_scope=department_scope)
        ranked_batches: List[List[Dict[str, Any]]] = []

        for sub_q in expanded_queries:
            q_vec = self._embedder.embed_query(sub_q)
            res = self._collection.query(
                query_embeddings=[q_vec],
                n_results=settings.retrieval_top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
            ids = (res.get("ids") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]

            batch: List[Dict[str, Any]] = []
            for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                similarity = max(0.0, 1.0 - float(dist))
                batch.append(
                    {
                        "id": cid,
                        "text": doc,
                        "metadata": meta or {},
                        "similarity": round(similarity, 4),
                    }
                )
            ranked_batches.append(batch)

        fused = reciprocal_rank_fusion(ranked_batches, top_n=settings.retrieval_top_k)
        return verify_and_filter_chunks(fused, user)

    def answer(
        self,
        query: str,
        user: UserContext,
        department_scope: str | None = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_backends()

        expanded = self.expand_query(query)
        chunks, blocked_count = self.retrieve_for_user(
            expanded_queries=expanded,
            user=user,
            department_scope=department_scope,
        )

        best_similarity = max((c["similarity"] for c in chunks), default=0.0)
        fallback_triggered = len(chunks) == 0 or best_similarity < settings.confidence_threshold

        if not fallback_triggered:
            context_block = "\n\n".join(
                f"[Source: {c['metadata'].get('source', 'doc')}, Page {c['metadata'].get('page', '?')}]\n{c['text']}"
                for c in chunks
            )
            synth_prompt = (
                "You are an enterprise AI assistant enforcing strict citation grounding.\n"
                "Answer the user question ONLY using the authorized context below and cite "
                "[Source: filename, Page X] inline.\n\n"
                f"Authorized Context:\n{context_block}\n\n"
                f"Question: {query}\nAnswer:"
            )
            response_text = self._llm.invoke(synth_prompt).strip()
            mode = "grounded_rag"
        else:
            fallback_prompt = (
                "No sufficiently relevant authorized internal documents were found for the user's "
                f"clearance tier ({user.role.upper()}). Provide a helpful, transparent general reasoning "
                "response without fabricating internal company citations, and note that internal "
                "documents may require higher clearance or ingestion.\n\n"
                f"Question: {query}\nResponse:"
            )
            response_text = self._llm.invoke(fallback_prompt).strip()
            mode = "agentic_llm_fallback"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        sources = [
            f"{c['metadata'].get('source', 'unknown')}#p{c['metadata'].get('page', '?')}"
            for c in chunks
        ]

        self.audit.log_event(
            event_type="rag_query",
            user_id=user.user_id,
            role=user.role,
            clearance_level=int(user.clearance),
            query=query,
            expanded_queries=expanded,
            retrieved_sources=sources,
            blocked_chunks=blocked_count,
            fallback_triggered=fallback_triggered,
            latency_ms=latency_ms,
            extra={"best_similarity": best_similarity, "mode": mode},
        )

        return {
            "answer": response_text,
            "mode": mode,
            "role": user.role,
            "clearance_level": int(user.clearance),
            "expanded_queries": expanded,
            "best_similarity": best_similarity,
            "fallback_triggered": fallback_triggered,
            "sources": chunks,
            "latency_ms": round(latency_ms, 2),
        }
