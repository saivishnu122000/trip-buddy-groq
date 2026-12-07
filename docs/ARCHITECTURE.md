# Architecture

## Request flow (one chat turn)

1. The user sends a message in the Gradio UI.
2. `run_agent` builds the system prompt from:
   - **Recalled long-term memory** (`ltm.recall`): all facts, all rules and the top 2 similar past trips.
   - **RAG context** (`retrieve_context`): the top 3 relevant travel notes.
3. Chat history is trimmed to the last 10 messages (`SHORT_TERM_LIMIT`).
4. The Groq model (temperature 0, tools bound) runs a tool-calling loop for up to 10 steps (`MAX_STEPS`). A `tool_use_failed` error from Groq is retried once.
5. The final answer is returned to the UI.

## Components

### Destination database
In-memory SQLite with three tables (`places`, `stays`, `costs`) covering 10 Indian destinations priced from Bengaluru. It is created with `check_same_thread=False` so Gradio worker threads can read it.

### RAG travel notebook
13 rules and tips tagged `money`, `trip_type` or `travel_tip`, embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in an ephemeral ChromaDB collection using cosine distance.

### Tools
`db_lookup`, `list_destinations`, `compute_trip_cost`, `local_guide`. Arithmetic is done in code so the LLM never has to calculate money.

### Long-term memory (`trip_memory.py`)
- **Semantic**: SQLite `facts` (key, value, updated date).
- **Episodic**: persistent ChromaDB collection of trip summaries.
- **Procedural**: SQLite `rules`.
- `forget_everything()` clears all three.

### End-of-chat pipeline
`extract_memories` uses structured output into a Pydantic `MemoryList` (`type`, `key`, `content`). `store_memories` applies each item and reports `ADD`, `UPDATE` or `SKIP` to the UI.

## Design decisions

| Decision | Reason |
| :--- | :--- |
| Costs computed by a tool | LLMs are unreliable at arithmetic; code is exact and testable |
| Separate base and tool-bound LLM | Memory extraction needs structured output without tool calls |
| Three memory types | Facts, experiences and rules have different retrieval needs |
| Extraction at end of chat | Avoids an extra LLM call on every turn |
| Local guide in-process | Replaced an earlier A2A / MCP guide agent to cut moving parts |
| Skip sensitive details in extraction | Avoids persisting passwords, cards, phone numbers and IDs |
