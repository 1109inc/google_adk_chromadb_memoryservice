from __future__ import annotations

# import logging
import time
from typing import Any, Optional

from fastapi import FastAPI, Query
from google.genai import types

from agent import APP_NAME, runner


USER_ID = "user"
# logger = logging.getLogger(__name__)

app = FastAPI(
    title="Simple Chroma Memory API",
    version="1.0.0",
    description="Minimal API for chatting and checking saved sessions.",
)


def _extract_text(content: types.Content | None) -> str:
    if not content or not content.parts:
        return ""
    return "".join(
        part.text for part in content.parts if getattr(part, "text", None)
    ).strip()


@app.get("/health")
async def health() -> dict[str, Any]:
    memory_service = runner.memory_service
    memory_count = None
    if memory_service and hasattr(memory_service, "_collection"):
        memory_count = memory_service._collection.count()
    # logger.info("Health check requested memory_count=%s", memory_count)

    return {
        "ok": True,
        "app_name": APP_NAME,
        "user_id": USER_ID,
        "memory_count": memory_count,
    }


@app.post("/chat")
async def chat(
    message: str = Query(...),
    session_id: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    active_session_id = session_id
    # logger.info(
    #     "Received chat request requested_session_id=%s message=%s",
    #     session_id,
    #     message,
    # )

    if active_session_id:
        try:
            await runner.session_service.get_session(
                app_name=APP_NAME,
                user_id=USER_ID,
                session_id=active_session_id,
            )
            # logger.info("Reusing existing session_id=%s", active_session_id)
        except Exception:
            # logger.warning(
            #     "Provided session_id=%s was not found, creating a new session",
            #     active_session_id,
            # )
            active_session_id = None

    if not active_session_id:
        new_session = await runner.session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
        )
        active_session_id = new_session.id
        # logger.info("Created session session_id=%s for user_id=%s", active_session_id, USER_ID)

    user_message = types.Content(
        role="user",
        parts=[types.Part(text=message)],
    )

    final_text = ""
    usage_metadata = None
    start_time = time.perf_counter()
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=active_session_id,
        new_message=user_message,
    ):
        text = _extract_text(event.content)
        # logger.info(
        #     "Runner event session_id=%s author=%s final=%s text=%s",
        #     active_session_id,
        #     getattr(event, "author", "unknown"),
        #     event.is_final_response(),
        #     text,
        # )
        if event.author != "user" and event.is_final_response() and text:
            final_text = text
        if getattr(event, "is_final_response", None) and event.is_final_response():
            usage_metadata = getattr(event, "usage_metadata", None)

    if not final_text:
        final_text = "Task completed, but no text response was generated."

    duration = time.perf_counter() - start_time
    total_tokens = 0
    if usage_metadata is not None:
        total_tokens = getattr(usage_metadata, "total_token_count", 0) or 0

    # logger.info(
    #     "Completed chat session_id=%s total_tokens=%s duration=%.3f final_response=%s",
    #     active_session_id,
    #     total_tokens,
    #     duration,
    #     final_text,
    # )

    return {
        "reply": final_text,
        "session_id": active_session_id,
        "total_tokens": total_tokens,
        "time_taken_sec": round(duration, 3),
    }


@app.get("/sessions")
async def list_sessions() -> dict[str, Any]:
    response = await runner.session_service.list_sessions(
        app_name=APP_NAME,
        user_id=USER_ID,
    )
    # logger.info("Listing sessions for user_id=%s count=%s", USER_ID, len(response.sessions))
    return {
        "user_id": USER_ID,
        "sessions": [session.id for session in response.sessions],
    }
