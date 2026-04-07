import asyncio
# import logging
import os
from datetime import datetime, timezone
from typing import Optional

from google.adk.sessions import Session
from google.genai import Client


# logger = logging.getLogger(__name__)


class SessionSummaryService:
    """Summarize a completed ADK session into a compact memory entry."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        fallback_char_limit: int = 4000,
    ):
        self.model = model
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.fallback_char_limit = fallback_char_limit
        self._client = Client(api_key=self.api_key) if self.api_key else None

    def _format_session(self, session: Session) -> str:
        lines: list[str] = []

        for event in getattr(session, "events", []) or []:
            author = getattr(event, "author", None) or "unknown"
            content = getattr(event, "content", None)
            parts = getattr(content, "parts", None) or []

            text_parts: list[str] = []
            for part in parts:
                text = getattr(part, "text", None)
                if text and text.strip():
                    text_parts.append(text.strip())

            if text_parts:
                lines.append(f"{author}: {' '.join(text_parts)}")

        formatted = "\n".join(lines).strip()
        # logger.info(
        #     "Formatted session_id=%s into %s text lines",
        #     getattr(session, "id", "unknown"),
        #     len(lines),
        # )
        return formatted

    def _fallback_summary(self, session_text: str) -> str:
        trimmed = session_text[: self.fallback_char_limit].strip()
        if len(session_text) > self.fallback_char_limit:
            trimmed += "\n...[truncated]"
        return trimmed

    def _build_prompt(self, session: Session, session_text: str) -> str:
        session_id = getattr(session, "id", "unknown")
        app_name = getattr(session, "app_name", "unknown")
        user_id = getattr(session, "user_id", "unknown")

        return f"""
You summarize completed user-assistant sessions for long-term memory retrieval.

Return a short factual summary that preserves durable context from the conversation.
Focus on:
- user goals
- preferences
- ongoing projects
- decisions made
- important facts worth remembering later

Do not include filler or conversational niceties.
Do not invent facts.
Write in plain text as one compact paragraph.

Session metadata:
- app_name: {app_name}
- user_id: {user_id}
- session_id: {session_id}

Conversation:
{session_text}
""".strip()

    def _summarize_sync(self, prompt: str) -> str:
        if not self._client:
            raise RuntimeError("GOOGLE_API_KEY is not configured.")

        # logger.info("Requesting Gemini summary with model=%s", self.model)
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if not text or not text.strip():
            raise RuntimeError("Gemini returned an empty summary.")
        # logger.info("Gemini summary generated with %s characters", len(text.strip()))
        return text.strip()

    async def summarize_session(self, session: Session) -> Optional[str]:
        session_text = self._format_session(session)
        if not session_text:
            # logger.warning(
            #     "Session_id=%s had no text content to summarize",
            #     getattr(session, "id", "unknown"),
            # )
            return None

        prompt = self._build_prompt(session, session_text)
        # logger.info(
        #     "Starting summary generation for session_id=%s with %s input characters",
        #     getattr(session, "id", "unknown"),
        #     len(session_text),
        # )

        if not self._client:
            # logger.warning("GOOGLE_API_KEY missing, using fallback summary")
            return self._fallback_summary(session_text)

        loop = asyncio.get_event_loop()
        try:
            summary = await loop.run_in_executor(None, self._summarize_sync, prompt)
            # logger.info(
            #     "Summary ready for session_id=%s: %s",
            #     getattr(session, "id", "unknown"),
            #     summary,
            # )
            return summary
        except Exception:
            # logger.exception(
            #     "Summary generation failed for session_id=%s, using fallback: %s",
            #     getattr(session, "id", "unknown"),
            #     exc,
            # )
            return self._fallback_summary(session_text)

    @staticmethod
    def memory_timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()
