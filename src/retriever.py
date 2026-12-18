from typing import Any, Dict, List

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import (
    HYBRID_WEIGHTS,
    LLM_MODEL,
    TOP_K_DENSE,
    TOP_K_SPARSE,
)

SYSTEM_PROMPT = """You are the official AI Research Assistant for the **Invest Telangana Global Summit 2026**.
Answer the user's question accurately using ONLY the provided context from the summit report.
If the answer cannot be found in the context, respond clearly with:
"I could not find this information in the Invest Telangana Global Summit 2026 Report."

Always be concise, factual, and cite the relevant page numbers when available.

Context:
{context}

Question: {question}
"""


class HybridEnsembleRetriever(BaseRetriever):
    """Combines dense vector retrieval and sparse BM25 retrieval via Reciprocal Rank Fusion."""

    dense_retriever: BaseRetriever
    sparse_retriever: BaseRetriever
    weights: List[float] = [0.6, 0.4]
    rrf_k: int = 60

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        dense_docs = self.dense_retriever.invoke(query)
        sparse_docs = self.sparse_retriever.invoke(query)

        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for retriever_docs, weight in [
            (dense_docs, self.weights[0]),
            (sparse_docs, self.weights[1]),
        ]:
            for rank, doc in enumerate(retriever_docs, start=1):
                key = f"{doc.metadata.get('chunk_id', '')}:{doc.page_content[:120]}"
                doc_map[key] = doc
                scores[key] = scores.get(key, 0.0) + weight * (1.0 / (self.rrf_k + rank))

        ranked_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
        return [doc_map[k] for k in ranked_keys]


def create_hybrid_retriever(
    vector_store: FAISS,
    chunks: List[Document],
    dense_weight: float = HYBRID_WEIGHTS[0],
    sparse_weight: float = HYBRID_WEIGHTS[1],
    top_k_dense: int = TOP_K_DENSE,
    top_k_sparse: int = TOP_K_SPARSE,
) -> HybridEnsembleRetriever:
    """Build a Hybrid Retriever combining FAISS (semantic) and BM25 (keyword)."""
    if not chunks:
        raise ValueError("Cannot initialize BM25Retriever with empty document chunks.")

    dense_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k_dense},
    )

    sparse_retriever = BM25Retriever.from_documents(chunks)
    sparse_retriever.k = top_k_sparse

    return HybridEnsembleRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        weights=[dense_weight, sparse_weight],
    )


def format_docs(docs: List[Document]) -> str:
    """Format retrieved documents with page citations for the LLM prompt."""
    formatted = []
    for doc in docs:
        page = doc.metadata.get("page", "N/A")
        page_display = page + 1 if isinstance(page, int) else page
        chunk_id = doc.metadata.get("chunk_id", "N/A")
        formatted.append(f"[Page {page_display} | Chunk {chunk_id}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def query_rag_pipeline(
    question: str,
    retriever: BaseRetriever,
    api_key: str,
) -> Dict[str, Any]:
    """Execute the hybrid retrieval and generate a grounded response via LCEL."""
    if not question or not question.strip():
        raise ValueError("Query cannot be empty.")

    try:
        retrieved_docs = retriever.invoke(question)

        llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            google_api_key=api_key,
            temperature=0.2,
        )

        prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)

        chain = (
            {
                "context": lambda _: format_docs(retrieved_docs),
                "question": RunnablePassthrough(),
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        answer = chain.invoke(question)
        return {
            "answer": answer,
            "sources": retrieved_docs,
        }
    except Exception as exc:
        raise RuntimeError(f"Error during RAG query execution: {exc}") from exc
