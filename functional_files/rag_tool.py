# rag_tool.py
from Utility.rag_chain_pipeline import build_rag_chain
from crewai.tools import tool

rag_chain = build_rag_chain()


@tool("rag_query_tool")
def rag_query_tool(query: str) -> str:
    """
    Query the RAG system to retrieve answers from documents.
    Input: a natural language question.
    Output: Answer with sources.
    """
    result = rag_chain.invoke({"query": query})
    answer = result["result"]
    sources = [doc.metadata.get("source", "N/A")
               for doc in result["source_documents"]]
    return f"Answer: {answer}\nSources: {sources}"
