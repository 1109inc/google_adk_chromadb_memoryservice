# agent.py

# import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.adk.tools.preload_memory_tool import PreloadMemoryTool   # auto-injects memories each turn
from google.adk.tools.load_memory_tool import LoadMemoryTool         # agent calls it on-demand

try:
    from .chromadb_memory_service import ChromaMemoryService
except ImportError:
    from chromadb_memory_service import ChromaMemoryService


# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
# )
# logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_NAME = "test_chromadbmemory"
SESSION_DB_PATH = str(BASE_DIR / "my_agent_session.db")
SESSION_DB_URL = f"sqlite+aiosqlite:///{SESSION_DB_PATH}"
MEMORY_DIR = str(BASE_DIR / "my_agent_memory")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if GOOGLE_API_KEY:
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY


# --- Callback: save session to ChromaDB after every agent turn ---
async def save_to_memory_callback(callback_context):
    ctx = callback_context._invocation_context
    if hasattr(ctx, "memory_service") and hasattr(ctx, "session"):
        # logger.info(
        #     "After-agent callback triggered for session_id=%s with %s events",
        #     getattr(ctx.session, "id", "unknown"),
        #     len(getattr(ctx.session, "events", []) or []),
        # )
        await ctx.memory_service.add_session_to_memory(ctx.session)
        # logger.info(
        #     "Memory ingestion finished for session_id=%s",
        #     getattr(ctx.session, "id", "unknown"),
        # )
    # else:
    #     logger.warning("Callback context missing memory_service or session")
    return None


# --- Agent ---
root_agent = Agent(
    model="gemini-2.5-flash",
    name="root_agent",
    instruction="""
        You are a helpful assistant with long-term memory.
        You remember things users told you in past conversations.
    """,
    tools=[
        PreloadMemoryTool(),   # auto-fetches relevant memories before each turn
        # LoadMemoryTool(),    # OR use this if you want agent to decide when to search
    ],
    after_agent_callback=save_to_memory_callback,
)

# Backward-compatible alias for any local imports that still expect `agent`.
agent = root_agent

# --- Runner ---
runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=DatabaseSessionService(db_url=SESSION_DB_URL),
    memory_service=ChromaMemoryService(
        persist_dir=MEMORY_DIR,            # folder where ChromaDB writes to disk
        n_results=5,                        # how many memories to retrieve per search
    ),
)

# logger.info(
#     "Agent runner initialized for app_name=%s with memory_dir=%s",
#     APP_NAME,
#     MEMORY_DIR,
# )
