# Campus Mart Customer Assistant

A small AI agent for Campus Mart supermarket.
It answers store-policy questions with RAG and stock or price questions with an MCP tool.
If neither tool has the answer, it says it does not know.

| Name | Roll number | Class |
| --- | --- | --- |
| Muhammad Maroof | 1234 | HCCDA-AI evening batch 02 |

## How it works

| File | What it does |
| --- | --- |
| `data/store_policy.txt` | Store policy text. It is the source for RAG. |
| `stock_server.py` | FastMCP server (stdio) with one tool: `check_stock(item)`. It returns stock and price from a small dictionary. |
| `agent.py` | RAG tool `search_policy`, the agent, and 5 test questions. |

`agent.py` splits the policy into chunks of up to 300 characters with up to 50 characters of overlap.
It embeds the chunks with `nomic-embed-text` and keeps them in an in-memory vector store.
On a question it returns the 3 most similar chunks.

The agent is `create_agent` with two tools: `search_policy` and the MCP tools from `stock_server.py`.
The system prompt tells it when to use each tool and to answer from the returned evidence. If no tool runs, or a stock-only question yields no matching record, the agent prints `I don't know. Please ask at the customer counter.` A known product with zero quantity still has a valid stock record and price.

## Setup

```bash
pip install "langchain[mcp]" langchain-text-splitters fastmcp langchain-ollama langchain-google-genai
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
```

## Run

Run from inside this folder:

```bash
python agent.py
```

The script prints the five lab questions, the tools used, and each answer.

To test the MCP server alone:

```bash
python stock_server.py
```

## Models

The default chat model is `qwen3.5:4b`. Policy retrieval uses the local `nomic-embed-text` model for both indexing and queries.
To use Gemini, change `CHAT_MODEL` and `CHAT_PROVIDER` at the top of `agent.py`,
then set the `GOOGLE_API_KEY` environment variable. Do not put the key in the code.

## Lab questions and run screenshots

The [FastMCP startup screenshot](screenshots/01.png) shows `stock-server` running over stdio. The next five terminal screenshots show each question, the tools used, and the answer.

| Question | Expected tools | Output |
| --- | --- | --- |
| Can I return an opened packet of biscuits? | `search_policy` | [Returns](screenshots/02.png) |
| Is rice in stock, and what is its price? | `check_stock` | [Rice](screenshots/03.png) |
| My order is Rs. 2,500. Is home delivery free? | `search_policy` | [Delivery](screenshots/04.png) |
| Is milk available, and can I pay with JazzCash? | `check_stock` and `search_policy` | [Milk and payment](screenshots/05.png) |
| Who is the owner of Campus Mart? | No tool | [Unknown answer](screenshots/06.png) |

## Secrets

No API keys or other secrets are in this repository. `.env` files and caches are in `.gitignore`.
