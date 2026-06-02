# ⚔️ OpenBuff

> Terminal-based AI coding assistant — a lightweight, privacy-focused alternative to Cursor or Devin.

OpenBuff is an open-source, model-agnostic CLI tool that reads your local codebase and executes natural language instructions to modify, create, or refactor code. It uses a multi-agent pipeline powered by LangGraph to plan, code, execute, and self-correct.

## ✨ Features

- **Model-agnostic** — Use OpenAI, Anthropic, Groq, or local models (Ollama) via [litellm](https://github.com/BerriAI/litellm)
- **Self-correcting** — Agent validates its own output with linters and syntax checks; retries up to 3× with error context
- **Safe by default** — Directory traversal protection, atomic file writes, idempotent `str_replace`
- **Beautiful terminal UI** — Colour-coded agent messages, execution plan tables, styled result panels via [rich](https://github.com/Textualize/rich)
- **Modular architecture** — Add new agents (e.g. Documentation Writer) by adding a node and wiring it in the graph
- **Privacy-first** — Runs entirely on your machine; your code never leaves your terminal

## 📦 Installation

### Prerequisites

- Python 3.11+
- An API key for your chosen LLM provider (OpenAI, Anthropic, etc.)

### Install from source

```bash
git clone https://github.com/openbuff/openbuff.git
cd openbuff
pip install -e .
```

### Or install dependencies directly

```bash
pip install langgraph litellm rich pydantic
```

## ⚙️ Configuration

Copy the example environment file and fill in your values:

```bash
cp .env.example .env
```

Edit `.env`:

```bash
# Choose your model (see litellm docs for all supported providers)
LITELLM_MODEL=openai/gpt-4o

# Your API key (not needed for local models like Ollama)
API_KEY=sk-your-key-here
```

### Supported models

| Provider | Model string | Notes |
|----------|-------------|-------|
| OpenAI | `openai/gpt-4o` | Default, requires API key |
| Anthropic | `anthropic/claude-sonnet-4-20250514` | Requires API key |
| Groq | `groq/llama-3.3-70b-versatile` | Free tier available |
| Ollama | `ollama/llama3.1` | Local, no API key needed |

## 🚀 Usage

### Interactive mode

```bash
python main.py
```

You'll be prompted for:
1. **Workspace path** — the project root (defaults to current directory)
2. **What to build** — your natural language instruction

### With arguments

```bash
# Specify workspace and prompt directly
python main.py --workspace ./my-project --prompt "Add type hints to all functions in utils.py"

# Short flags
python main.py -w ./src -p "Refactor the database layer to use async/await"
```

### As a console script (after `pip install -e .`)

```bash
openbuff -w ./my-project -p "Add error handling to the API client"
```

## 🏗️ Architecture

OpenBuff uses a multi-agent `StateGraph` powered by LangGraph:

```
START → Planner → Coder ↻ (step loop) → Executor → Reviewer
                                                      ↓
                                        ┌── pass ──→ END ✅
                                        └── fail ──→ Coder (retry ×3) 🔄
```

### Agents

| Agent | Role | What it does |
|-------|------|-------------|
| **Planner** | Architect | Analyses your prompt + codebase, produces an ordered execution plan |
| **Coder** | Engineer | Reads target files, generates code or `str_replace` operations |
| **Executor** | DevOps | Applies file changes to disk atomically |
| **Reviewer** | QA / Tester | Validates with linters + syntax checks; routes retry on failure |

### Project structure

```
OpenBuff/
├── main.py                 # CLI entry point
├── pyproject.toml          # Project config & dependencies
├── .env.example            # Environment template
└── src/
    ├── constants.py        # Shared constants
    ├── agents/
    │   ├── llm.py          # Shared litellm wrapper
    │   ├── planner.py      # Planner agent node
    │   ├── coder.py        # Coder agent node
    │   └── reviewer.py     # Reviewer agent node (with Command retry)
    ├── tools/
    │   ├── file_tools.py   # Safe read/write/str_replace operations
    │   └── validation_tools.py  # Linter & syntax check runners
    ├── models/
    │   ├── state.py        # Pydantic state + structured output schemas
    │   └── sops.py         # System prompts (SOPs) for each agent
    └── graph/
        └── builder.py      # LangGraph orchestration & conditional edges
```

## 🔧 How it works

1. **Plan** — The Planner walks your workspace tree and asks the LLM to produce a step-by-step execution plan
2. **Code** — The Coder processes each step one at a time, reading target files and generating precise code changes
3. **Execute** — The Executor applies all file writes and `str_replace` operations atomically
4. **Validate** — The Reviewer runs language-appropriate linters (`py_compile`, `node --check`, `tsc`) and feeds errors back to the Coder for self-correction (up to 3 retries)

## 🛡️ Safety

- **Directory traversal protection** — All file operations validate that paths stay within the workspace
- **Atomic writes** — Files are written to temp files first, then renamed — no corruption on crash
- **Idempotent operations** — `str_replace` gracefully handles missing targets without modifying the file
- **Sandboxed validation** — Linters run with timeouts to prevent hangs

## 📝 License

MIT License. See [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions welcome! OpenBuff is designed to be modular — adding a new agent is as simple as:

1. Create `src/agents/my_agent.py`
2. Define your node function
3. Add it to `src/graph/builder.py`

```python
# Example: adding a Documentation Writer agent
from src.agents.docs_writer import docs_writer_node

builder.add_node("docs_writer", docs_writer_node)
builder.add_edge("reviewer", "docs_writer")  # Wire it in
```

## 🙏 Acknowledgments

- [LangGraph](https://github.com/langchain-ai/langgraph) — Multi-agent orchestration
- [litellm](https://github.com/BerriAI/litellm) — Universal LLM API
- [rich](https://github.com/Textualize/rich) — Beautiful terminal formatting
- [Pydantic](https://github.com/pydantic/pydantic) — Data validation
