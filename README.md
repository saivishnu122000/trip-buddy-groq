# Trip Buddy (Groq Edition)

A conversational trip-planning assistant for groups of friends travelling from Bengaluru. It combines **LLM tool calling**, a **RAG travel notebook**, and a **three-layer persistent memory** system, served through a Gradio chat UI on top of the Groq API. All prices are in ₹.

> Built to explore how an agent can stay grounded (database + tools instead of guessing prices), remember users across sessions, and stay cheap and fast enough to run locally.

<!-- Add a screenshot or GIF here: ![Trip Buddy demo](assets/demo.png) -->

## Features

- **Grounded answers**: destination prices come from a SQLite database via tools, and costs are computed by code, not by the LLM.
- **RAG travel notebook**: 13 travel rules and tips embedded in ChromaDB; the top 3 relevant notes are injected into the prompt every turn.
- **Tool-calling agent**: 4 LangChain tools with a bounded agent loop (max 10 steps) and a retry for Groq `tool_use_failed` errors.
- **Persistent long-term memory**: semantic, episodic and procedural memory that survives restarts.
- **Memory you control**: live memory viewer in the UI, plus a "Forget everything" button.
- **Fast, low-cost inference**: Groq-hosted Llama (`llama-3.3-70b-versatile` by default, `llama-3.1-8b-instant` as a fallback).

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Gradio chat UI]
    UI --> A[run_agent]
    A -->|recall| LTM[(Long-term memory<br/>SQLite + ChromaDB)]
    A -->|retrieve_context| RAG[(RAG notebook<br/>ChromaDB, in-memory)]
    A <-->|tool calls| T[Tools]
    T --> DB[(Destinations<br/>SQLite, in-memory)]
    T --> G[Local guide notes]
    A <--> LLM[Groq LLM]
    UI -->|End chat| S[save_session]
    S --> LLM
    S --> LTM
```

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Agent tools

| Tool | What it does |
| :--- | :--- |
| `db_lookup(place)` | Returns pricing and metadata for a destination |
| `list_destinations()` | Lists all 10 destinations grouped by trip type |
| `compute_trip_cost(...)` | Computes per-person cost (travel + shared rooms + daily spend) and checks it against a budget |
| `local_guide(place)` | Returns curated things to do and local dishes |

Cost logic: rooms fit 2 people (`ceil(people / 2)`), the room cost is split across the group, and travel costs are return trips per person.

## Memory design

| Layer | Storage | Holds |
| :--- | :--- | :--- |
| Semantic | SQLite `facts` table | Stable facts such as home city, budget, group size, dietary needs |
| Episodic | ChromaDB (persistent), `all-MiniLM-L6-v2` embeddings | Summaries of past trips, searched by similarity |
| Procedural | SQLite `rules` table | Planning rules the user has stated |

- **Short-term**: the last 10 chat messages.
- **End-of-chat pipeline**: the LLM extracts memories with structured output (Pydantic), skips small talk and sensitive details (passwords, cards, phone numbers, IDs), then each item is written as `ADD`, `UPDATE` or `SKIP`.
- **Dedup**: facts are compared case-insensitively; episodes are skipped when the nearest neighbour distance is below 0.08.

## Tech stack

Python, LangChain (`langchain-core`, `langchain-groq`, `langchain-huggingface`), Groq API, ChromaDB, sentence-transformers, SQLite, Gradio, Pydantic.

## Quick start

```bash
git clone https://github.com/<your-username>/trip-buddy-groq.git
cd trip-buddy-groq

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # Windows: copy .env.example .env
# edit .env and add your GROQ_API_KEY (free key at https://console.groq.com)

python app.py
```

Open http://127.0.0.1:7860.

### Configuration

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | none | Required |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Use `llama-3.1-8b-instant` if you hit rate limits |

## Tests

```bash
pip install pytest
python -m pytest
```

The cost logic lives in `trip_costing.py` so it can be tested without an API key or model downloads.

## Try it

- "Plan a 3-night trip for 4 friends under ₹15,000 each."
- "Compare Goa and Gokarna for a long weekend."
- Click **End chat & save to memory**, restart the app, and ask for a trip again to see the saved preferences used.

## Project structure

```
trip-buddy-groq/
├── app.py              # DB, RAG notebook, tools, agent loop, Gradio UI
├── trip_memory.py      # Short/long-term memory and extraction pipeline
├── trip_costing.py     # Pure cost arithmetic (no LLM/DB imports, unit tested)
├── tests/              # pytest suite for the cost logic
├── .github/workflows/  # CI: runs pytest on every push
├── requirements.txt
├── .env.example        # Placeholder config (never commit a real key)
├── docs/
│   └── ARCHITECTURE.md
├── assets/             # Screenshots / demo GIF
├── LICENSE
└── README.md
```

## Limitations and roadmap

- Destination data is a 10-place demo dataset that lives in memory and resets on every launch; prices are illustrative, not live.
- Memory is saved only when **End chat & save to memory** is clicked.
- Local, single-user app; no authentication.
- Planned: tests for the memory store, auto-save on session end, live pricing data, Docker support.

## License

MIT, see [LICENSE](LICENSE).
