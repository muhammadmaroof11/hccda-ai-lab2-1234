"""Campus Mart assistant: one RAG tool + one MCP tool + a grounded agent.

Run from this folder:  python agent.py
"""
import asyncio
from pathlib import Path

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain.mcp import MCPAdapter
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).resolve().parent

# ---- Models: use the same ones as your course project --------------------
# Ollama (local):  ollama pull qwen3.5:4b   and   ollama pull nomic-embed-text
# Gemini (cloud):  CHAT_PROVIDER = "google_genai", set the GOOGLE_API_KEY variable
CHAT_MODEL = "qwen3.5:4b"
CHAT_PROVIDER = "ollama"
EMBED_MODEL = "nomic-embed-text"
EMBED_PROVIDER = "ollama"

# ---- Step 2: RAG over the store policy -----------------------------------
text = (HERE / "data" / "store_policy.txt").read_text(encoding="utf-8")
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_text(text)
embeddings = init_embeddings(model=EMBED_MODEL, provider=EMBED_PROVIDER)
store = InMemoryVectorStore.from_texts(chunks, embeddings)


@tool
def search_policy(query: str) -> str:
    """Search the Campus Mart store policy: opening hours, returns, refunds,
    home delivery and fees, payment methods, loyalty points, damaged products."""
    docs = store.similarity_search(query, k=3)
    return "\n---\n".join(doc.page_content for doc in docs)


# ---- Step 4: the agent -----------------------------------------------------
UNKNOWN_ANSWER = "I don't know. Please ask at the customer counter."
SYSTEM_PROMPT = f"""You are the customer assistant of Campus Mart supermarket.
- Store rules (hours, returns, refunds, delivery, payment, loyalty, damaged items): call search_policy.
- Stock or price of a product: call check_stock with the product name.
- For a mixed question, call both tools before answering. Pass only the product
  name to check_stock and only the policy part to search_policy.
- For topics outside these tools' descriptions (such as ownership), call no tool.
- An unknown item or an irrelevant policy excerpt provides no answer.
- Use only facts returned by the tools. Copy numbers and prices exactly.
- Keep answers to 1-2 short sentences.
- If the tools do not contain the answer, do not guess. Your reply must be exactly:
  {UNKNOWN_ANSWER}"""

QUESTIONS = [
    "Can I return an opened packet of biscuits?",
    "Is rice in stock, and what is its price?",
    "My order is Rs. 2,500. Is home delivery free?",
    "Is milk available, and can I pay with JazzCash?",
    "Who is the owner of Campus Mart?",
]


def has_evidence(message: ToolMessage) -> bool:
    if message.status == "error":
        return False
    if message.name == "check_stock":
        record = (message.artifact or {}).get("structured_content", {})
        return "price_rs" in record
    return message.name == "search_policy" and bool(message.text.strip())


async def ask(agent, question: str) -> None:
    result = await agent.ainvoke({"messages": [HumanMessage(question)]})
    tools_used = []
    answer = UNKNOWN_ANSWER
    for message in result["messages"]:
        if isinstance(message, ToolMessage):
            tools_used.append(message.name)
            if has_evidence(message):
                answer = result["messages"][-1].text

    print(f"\nQ: {question}")
    print(f"Tools used: {tools_used or 'none'}")
    print(f"A: {answer}")


async def main() -> None:
    async with MCPAdapter(HERE / "stock_server.py") as mcp:
        mcp_tools = await mcp.list_tools()
        agent = create_agent(
            model=init_chat_model(
                CHAT_MODEL,
                model_provider=CHAT_PROVIDER,
                temperature=0,
                **({"reasoning": False} if CHAT_PROVIDER == "ollama" else {}),
            ),
            tools=[search_policy, *mcp_tools],
            system_prompt=SYSTEM_PROMPT,
        )
        for question in QUESTIONS:
            await ask(agent, question)


if __name__ == "__main__":
    asyncio.run(main())
