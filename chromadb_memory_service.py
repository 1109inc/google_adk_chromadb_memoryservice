# chroma_memory_service.py

# import logging
from datetime import datetime

import chromadb
from chromadb.config import Settings

from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import Session
from google.genai import types

try:
    from .session_memory_embedding_service import SessionMemoryEmbeddingService
except ImportError:
    from session_memory_embedding_service import SessionMemoryEmbeddingService

try:
    from .session_summary_service import SessionSummaryService
except ImportError:
    from session_summary_service import SessionSummaryService


# logger = logging.getLogger(__name__)


class ChromaMemoryService(BaseMemoryService):
    """
    Persistent memory service backed by ChromaDB (local, on-disk).
    Uses Gemini embeddings + Gemini session summarization.
    
    ChromaDB stores vectors + metadata on disk, persisting across restarts.
    search_memory() does real semantic (cosine) similarity search —
    same as what Vertex AI Memory Bank does, just locally.
    """

    def __init__(
        self,
        persist_dir: str = "./chroma_memory",
        collection_name: str = "agent_memory",
        embedding_model: str = "gemini-embedding-001",
        n_results: int = 5,
        summary_model: str = "gemini-2.5-flash",
    ):
        super().__init__()
        self.n_results = n_results
        self.embedding_model = embedding_model

        # Persistent ChromaDB client — data survives restarts
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        # Get or create the collection (ChromaDB handles embeddings internally
        # if you use its embedding_function, but we embed manually for control)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # cosine similarity
        )

        self._embedding_service = SessionMemoryEmbeddingService(model=embedding_model)
        self._summary_service = SessionSummaryService(model=summary_model)
        # logger.info(
        #     "ChromaMemoryService initialized collection=%s embedding_model=%s summary_model=%s",
        #     collection_name,
        #     embedding_model,
        #     summary_model,
        # )

    def _make_doc_id(self, app_name: str, user_id: str, session_id: str) -> str:
        return f"{app_name}__{user_id}__{session_id}__session_summary"

    # ------------------------------------------------------------------
    # REQUIRED: Ingest a completed session into ChromaDB
    # ------------------------------------------------------------------

    async def add_session_to_memory(self, session: Session) -> None:
        """
        Called at end of each agent turn via after_agent_callback.
        Summarizes the session into one compact memory entry and stores that
        summary in ChromaDB with embeddings + metadata for filtering.
        """
        # logger.info(
        #     "Starting memory ingestion for session_id=%s app_name=%s user_id=%s event_count=%s",
        #     getattr(session, "id", "unknown"),
        #     getattr(session, "app_name", "unknown"),
        #     getattr(session, "user_id", "unknown"),
        #     len(getattr(session, "events", []) or []),
        # )
        summary = await self._summary_service.summarize_session(session)
        if not summary:
            # logger.warning(
            #     "Skipping memory ingest because summary was empty for session_id=%s",
            #     getattr(session, "id", "unknown"),
            # )
            return

        embedding = await self._embedding_service.embed_document(
            summary,
            title=f"Session summary for {session.app_name}",
        )
        created_at = self._extract_created_at(session)
        doc_id = self._make_doc_id(session.app_name, session.user_id, session.id)
        # logger.info(
        #     "Upserting session summary doc_id=%s session_id=%s created_at=%s summary_chars=%s embedding_dims=%s",
        #     doc_id,
        #     getattr(session, "id", "unknown"),
        #     created_at,
        #     len(summary),
        #     len(embedding),
        # )

        self._collection.upsert(
            documents=[summary],
            embeddings=[embedding],
            metadatas=[{
                "app_name": session.app_name,
                "user_id": session.user_id,
                "session_id": session.id,
                "author": "session_summary",
                "memory_type": "session_summary",
                "created_at": created_at,
                "year": created_at[:4],
                "summary_model": self._summary_service.model,
                "embedding_model": self.embedding_model,
                "event_count": len(getattr(session, "events", []) or []),
            }],
            ids=[doc_id],
        )
        # logger.info(
        #     "Session summary stored for session_id=%s collection_count=%s",
        #     getattr(session, "id", "unknown"),
        #     self._collection.count(),
        # )

    def _extract_created_at(self, session: Session) -> str:
        for attr_name in ("updated_at", "created_at", "last_update_time"):
            value = getattr(session, attr_name, None)
            if value is None:
                continue
            if isinstance(value, datetime):
                return value.isoformat()
            return str(value)

        return self._summary_service.memory_timestamp()

    # ------------------------------------------------------------------
    # REQUIRED: Semantic search — called by LoadMemoryTool/PreloadMemoryTool
    # ------------------------------------------------------------------

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        """
        Embeds the query and does cosine similarity search in ChromaDB,
        filtered to this app + user. Returns top-n results as MemoryEntry list.
        """
        # logger.info(
        #     "Searching memory for app_name=%s user_id=%s query=%s",
        #     app_name,
        #     user_id,
        #     query,
        # )
        query_embedding = await self._embedding_service.embed_query(query)

        # Check how many docs exist for this user first
        # (ChromaDB throws if n_results > total docs in collection)
        total = self._collection.count()
        if total == 0:
            # logger.info("Memory search skipped because collection is empty")
            return SearchMemoryResponse(memories=[])

        n = min(self.n_results, total)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            where={
                "$and": [
                    {"app_name": {"$eq": app_name}},
                    {"user_id": {"$eq": user_id}},
                ]
            },
            include=["documents", "metadatas", "distances"],
        )
        # logger.info("Chroma query returned up to %s results from total=%s", n, total)

        entries = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        for doc, meta in zip(docs, metas):
            entries.append(
                MemoryEntry(
                    content=types.Content(
                        role=meta.get("author", "user"),
                        parts=[types.Part(text=doc)],
                    ),
                    author=meta.get("author", ""),
                    custom_metadata={
                        "session_id": meta.get("session_id", ""),
                        "app_name": meta.get("app_name", ""),
                        "user_id": meta.get("user_id", ""),
                    },
                )
            )

        # logger.info("Returning %s memory entries for query", len(entries))
        return SearchMemoryResponse(memories=entries)
