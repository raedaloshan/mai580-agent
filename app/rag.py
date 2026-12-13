from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings

load_dotenv()   # rag.py can be imported before app/llm.py, so load the API key here too

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def load_chunks(folder=POLICY_DIR, size=800, overlap=150) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text()
        for i in range(0, len(text), size - overlap):
            docs.append(Document(text[i:i + size], metadata={"source": path.name, "start": i}))
    return docs


store = InMemoryVectorStore(OpenAIEmbeddings(model="text-embedding-3-small"))
store.add_documents(load_chunks())


def retrieve_docs(query: str, k: int | None = None) -> list[dict]:
    from app import config                                # Stage 16: k comes from the config
    k = k or config.CURRENT.get("retrieval_k", 4)
    return [{"source": d.metadata["source"], "text": d.page_content}
            for d in store.similarity_search(query, k=k)]


@tool
def search_policies(query: str) -> list[dict]:
    """Search university regulations. Returns passages with their source file names."""
    from app.guards import sanitize_tool_output          # Stage 14 (lazy: avoids an import cycle)
    return [{"source": d["source"], "text": sanitize_tool_output(d["text"])}
            for d in retrieve_docs(query)]
