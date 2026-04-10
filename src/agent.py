from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        # TODO: store references to store and llm_fn
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        # TODO: retrieve chunks, build prompt, call llm_fn
        # Retrieve top-k relevant chunks
        relevant_chunks = self.store.search(query=question, top_k=top_k)

        # Build the prompt with the retrieved chunks as context
        context = "\n".join(chunk["content"] for chunk in relevant_chunks)
        prompt = f"Answer the following question using the provided context:\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"

        # Call the LLM to generate an answer
        return self.llm_fn(prompt)
