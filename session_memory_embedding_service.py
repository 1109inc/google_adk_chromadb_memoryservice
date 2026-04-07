import asyncio
# import logging
import os
from typing import Optional

from google.genai import Client, types


# logger = logging.getLogger(__name__)


class SessionMemoryEmbeddingService:
    """Embeds session-memory text for Chroma storage and retrieval."""

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        api_key: Optional[str] = None,
    ):
        self.model = model
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY is required for Gemini embeddings.")

        self._client = Client(api_key=self.api_key)
        # logger.info("SessionMemoryEmbeddingService initialized with model=%s", self.model)

    def _embed_sync(
        self,
        text: str,
        *,
        task_type: str,
        title: str | None = None,
    ) -> list[float]:
        # logger.info(
        #     "Requesting embedding with model=%s task_type=%s text_chars=%s title=%s",
        #     self.model,
        #     task_type,
        #     len(text),
        #     title,
        # )
        config = types.EmbedContentConfig(task_type=task_type)
        if title:
            config.title = title

        response = self._client.models.embed_content(
            model=self.model,
            contents=text,
            config=config,
        )

        embeddings = getattr(response, "embeddings", None)
        if embeddings:
            # logger.info(
            #     "Embedding created with %s dimensions using batch response",
            #     len(embeddings[0].values),
            # )
            return embeddings[0].values

        embedding = getattr(response, "embedding", None)
        if embedding and getattr(embedding, "values", None):
            # logger.info(
            #     "Embedding created with %s dimensions using single response",
            #     len(embedding.values),
            # )
            return embedding.values

        raise RuntimeError("Gemini embedding response did not contain values.")

    async def embed_document(self, text: str, *, title: str | None = None) -> list[float]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._embed_sync(text, task_type="RETRIEVAL_DOCUMENT", title=title),
        )

    async def embed_query(self, text: str) -> list[float]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._embed_sync(text, task_type="RETRIEVAL_QUERY"),
        )
