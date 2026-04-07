# ChromaDB Memory Service for Google ADK

This project shows how to build a custom Google ADK memory backend that:

- summarizes each session with `gemini-2.5-flash`
- embeds the summary with `gemini-embedding-001`
- stores the summary in ChromaDB
- retrieves relevant memories across sessions with ADK memory tools

It is a local, customizable alternative to `VertexAiMemoryBankService`.

## What It Does

The current flow is:

`chat request -> ADK session -> session summary -> Gemini embedding -> ChromaDB upsert -> semantic retrieval`

Important behavior:

- one session stores one summary document
- if the same `session_id` is used again, the summary is updated in place
- summaries are stored per session, not full raw transcripts
- retrieval can bring relevant memories from older sessions into the current one

## Files To Keep

If someone wants to reuse this in another project, these are the main files to copy into the same folder:

- `chromadb_memory_service.py`
- `session_summary_service.py`
- `session_memory_embedding_service.py`

Optional example files in this repo:

- `agent.py`
- `main.py`

## Install

Install the required libraries:

```bash
pip install -r requirements.txt
```

Current `requirements.txt` includes:

- `chromadb`
- `google-adk`
- `google-genai`
- `fastapi`
- `uvicorn`
- `python-dotenv`

## Environment Variables

Create a `.env` file:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

## How To Use

Put these files in the same folder:

- `chromadb_memory_service.py`
- `session_summary_service.py`
- `session_memory_embedding_service.py`

Then wire them into your ADK agent.

## Example Agent Snippet

```python
import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.adk.tools.preload_memory_tool import PreloadMemoryTool  # Automatically fetches relevant memories before each turn.
from google.adk.tools.load_memory_tool import LoadMemoryTool  # Lets the agent explicitly decide when to search memory.

from chromadb_memory_service import ChromaMemoryService


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_NAME = "my_app"
SESSION_DB_PATH = str(BASE_DIR / "my_agent_session.db")
SESSION_DB_URL = f"sqlite+aiosqlite:///{SESSION_DB_PATH}"
MEMORY_DIR = str(BASE_DIR / "my_agent_memory")


async def save_to_memory_callback(callback_context):
    ctx = callback_context._invocation_context
    if hasattr(ctx, "memory_service") and hasattr(ctx, "session"):
        await ctx.memory_service.add_session_to_memory(ctx.session)
    return None


root_agent = Agent(
    model="gemini-2.5-flash",
    name="root_agent",
    instruction="You are a helpful assistant with long-term memory.",
    tools=[
        PreloadMemoryTool(),
        # LoadMemoryTool(),
    ],
    after_agent_callback=save_to_memory_callback,
)


runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=DatabaseSessionService(db_url=SESSION_DB_URL),
    memory_service=ChromaMemoryService(
        persist_dir=MEMORY_DIR,
        n_results=5,
    ),
)
```

## `PreloadMemoryTool` vs `LoadMemoryTool`

### `PreloadMemoryTool`

Use this when you want memory search to happen automatically on every turn.

- before the agent answers
- ADK searches memory for relevant results
- the relevant memories are injected into the current turn context

Best when:

- you want seamless memory recall
- you want older sessions to influence the current response automatically

### `LoadMemoryTool`

Use this when you want the agent to decide when to search memory.

- the tool is available to the agent
- the agent can call it only when needed

Best when:

- you want more explicit memory usage
- you do not want memory retrieval on every turn

Use one or the other depending on the behavior you want.

## Current API Example

This repo includes a small FastAPI app in `main.py`.

Run it with:

```bash
uvicorn main:app --reload
```

Available endpoints:

- `GET /health`
- `POST /chat`
- `GET /sessions`

### Start a new session

```bash
curl -X POST "http://127.0.0.1:8000/chat?message=hello"
```

Example response:

```json
{
  "reply": "Hello! How can I help?",
  "session_id": "abc123",
  "total_tokens": 52,
  "time_taken_sec": 1.214
}
```

### Continue the same session

```bash
curl -X POST "http://127.0.0.1:8000/chat?message=what did I just say&session_id=abc123"
```

This is important because:

- if the same `session_id` is reused, ADK continues that conversation
- the memory service regenerates the whole session summary
- ChromaDB `upsert()` updates the same summary document for that session

## How Memory Storage Works

The custom memory service receives the ADK `Session` object and:

1. reads `session.events`
2. creates a session summary with `gemini-2.5-flash`
3. embeds the summary with `gemini-embedding-001`
4. stores it in ChromaDB with metadata

The Chroma document id is deterministic:

`app_name__user_id__session_id__session_summary`

That means:

- same session id -> updates the same memory entry
- different session id -> creates a separate memory entry

## Metadata Stored

Each stored memory currently includes:

- `app_name`
- `user_id`
- `session_id`
- `author`
- `memory_type`
- `created_at`
- `year`
- `summary_model`
- `embedding_model`
- `event_count`

## Current Design Choice

This project currently stores one summary per session.

That means:

- it is session-centric
- it does not yet extract separate long-term memories like facts, preferences, or tasks
- it is simpler than Vertex Memory Bank

This is intentional for now.

## Limitations

- Only one embedding model should be used per Chroma collection.
- If you switch embedding models, old vectors in that collection will not be compatible with new vectors.
- If you change embedding models, use a new Chroma collection or rebuild the memory store.
- This version stores session summaries, not distinct memory facts.
- Search is semantic only right now.
- There is no hybrid keyword plus metadata ranking yet.
- There is no memory consolidation layer like Vertex Memory Bank.
- There is no automated test suite yet.

## What Is Different From Vertex Memory Bank

Vertex Memory Bank is more memory-centric.

It takes sessions as input, but it is designed to extract and consolidate durable memories across time.

This project is simpler:

- session in
- one summary out
- store that summary in Chroma
- retrieve relevant summaries later

So this project is closer to:

- summarized session memory

not yet:

- extracted fact memory
- preference consolidation
- contradiction resolution
- memory revision across sessions

## Future Improvements

Natural next steps:

- extract distinct facts instead of only one session summary
- consolidate new facts with existing memories
- add richer date metadata like month and day
- add hybrid retrieval
- support pluggable vector databases
- add tests

## Git Ignore

The current `.gitignore` excludes:

- `.env`
- `__pycache__`
- `.adk`
- `.venv`
- `my_agent_session.db`
- `my_agent_memory`

That is a good baseline for GitHub.
