"""
Retrieves relevant document chunks from ChromaDB and formats them into
an augmented prompt context block with verified citations.

Defends against:
- Threat #16: Citation & Source Attribution Hallucination (via structured source tags)
- Threat #15: Hallucination from Poor Retrieval (via similarity threshold gating)
- Threat #17: Context Window Overload (via top-k truncation)
"""

from typing import List, Dict, Any, Optional
from rag.embedder import DocumentEmbedder
from rag.vector_store import ProjectVectorStore


class DocumentRetriever:
    """
    Coordinates query embedding, vector similarity search, threshold filtering,
    and prompt augmentation with source citations.
    """

    def __init__(
        self,
        embedder: Optional[DocumentEmbedder] = None,
        vector_store: Optional[ProjectVectorStore] = None,
        default_min_similarity: float = 0.20
    ):
        """
        Initializes the retriever with an embedder and vector store.

        Args:
            embedder: DocumentEmbedder instance (creates new one if None).
            vector_store: ProjectVectorStore instance (creates new one if None).
            default_min_similarity: Score cutoff (0.0 to 1.0) below which chunks are discarded.
        """
        self.embedder = embedder or DocumentEmbedder()
        self.vector_store = vector_store or ProjectVectorStore()
        self.default_min_similarity = default_min_similarity

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_similarity: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves the top-k most semantically relevant chunks above the similarity threshold.

        Args:
            query (str): The user's question or search phrase.
            top_k (int): Maximum number of chunks to return (default: 3).
            min_similarity (float, optional): Custom similarity cutoff (overrides default).

        Returns:
            List[Dict[str, Any]]: Relevant chunk dictionaries with similarity scores.
        """
        cleaned_query = query.strip() if query else ""
        if not cleaned_query:
            return []

        threshold = min_similarity if min_similarity is not None else self.default_min_similarity

        # 1. Convert query to vector embedding
        query_vector = self.embedder.embed_query(cleaned_query)

        # 2. Search ChromaDB
        raw_results = self.vector_store.search(query_vector, n_results=top_k)

        # 3. Filter out low-confidence chunks (similarity threshold gating)
        filtered_results = [
            chunk for chunk in raw_results
            if chunk["similarity"] >= threshold
        ]

        return filtered_results

    def format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Formats retrieved chunks into a clean context block with explicit source citations.

        Args:
            chunks: List of chunk dictionaries returned by retrieve().

        Returns:
            str: Formatted context block.
        """
        if not chunks:
            return "No relevant project context found above the similarity threshold."

        formatted_blocks = []
        for i, chunk in enumerate(chunks, start=1):
            source = chunk.get("metadata", {}).get("source_file", "Unknown Document")
            chunk_idx = chunk.get("metadata", {}).get("chunk_index", 0)
            score = chunk.get("similarity", 0.0)
            text = chunk.get("text", "").strip()

            block = (
                f"[Source {i}: {source} | Chunk: {chunk_idx} | Relevance: {score:.2%}]\n"
                f"{text}"
            )
            formatted_blocks.append(block)

        delimiter = "\n" + "-" * 50 + "\n"
        return delimiter.join(formatted_blocks)

    def build_augmented_prompt(
        self,
        query: str,
        top_k: int = 3,
        min_similarity: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Constructs the complete RAG prompt ready for future LLM consumption.

        Args:
            query: The user's question.
            top_k: Number of chunks to retrieve.
            min_similarity: Confidence cutoff.

        Returns:
            dict containing:
                - query (str)
                - chunks (list)
                - context_text (str)
                - augmented_prompt (str)
        """
        chunks = self.retrieve(query, top_k=top_k, min_similarity=min_similarity)
        context = self.format_context(chunks)

        prompt_template = (
            "You are an AI Project Intelligence Advisor. Answer the question using ONLY "
            "the retrieved project context below. If the context does not contain enough "
            "information, clearly state that the uploaded project documents do not mention it.\n\n"
            f"=== RETRIEVED PROJECT CONTEXT ===\n"
            f"{context}\n\n"
            f"=== USER QUESTION ===\n"
            f"{query}\n\n"
            f"=== GROUNDED ANSWER ==="
        )

        return {
            "query": query,
            "chunks": chunks,
            "context_text": context,
            "augmented_prompt": prompt_template
        }
