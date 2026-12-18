"""
Coordinates semantic query retrieval between DocumentEmbedder and ProjectVectorStore.
Implements:
- Query embedding generation
- Nearest-neighbor similarity search
- Relevance score thresholding to filter low-confidence matches
- Structured citation and context-block formatting for grounded prompt generation
"""

from typing import Dict, Any, List, Optional
from backend.rag.embedder import DocumentEmbedder
from backend.rag.vector_store import ProjectVectorStore


class DocumentRetriever:
    """
    Retrieves and formats grounded context chunks from the vector store
    for answering user queries.
    """

    def __init__(
        self,
        embedder: DocumentEmbedder,
        vector_store: ProjectVectorStore
    ):
        """
        Initializes the retriever with an embedder and vector store instance.

        Args:
            embedder (DocumentEmbedder): Initialized embedding wrapper.
            vector_store (ProjectVectorStore): Initialized persistent vector store.
        """
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        similarity_threshold: float = 0.25,
        source_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes semantic search for a query and constructs a cited context block.

        Args:
            query (str): The search question or topic.
            top_k (int): Maximum number of matching chunks to return.
            similarity_threshold (float): Minimum cosine similarity (0.0 to 1.0)
                                          required to consider a chunk relevant.
            source_file (str, optional): Restrict search to a single indexed file.

        Returns:
            Dict[str, Any]: A retrieval payload containing:
                - query (str)
                - total_matches (int)
                - results (List[Dict])
                - context_block (str): Formatted prompt-ready context with citations
                - has_relevant_context (bool)
        """
        # 1. Embed query
        query_vector = self.embedder.embed_query(query)

        # 2. Query vector store
        raw_results = self.vector_store.search(
            query_embedding=query_vector,
            n_results=top_k,
            source_file=source_file,
        )

        # 3. Filter using similarity threshold to suppress out-of-domain noise
        filtered_results = [
            r for r in raw_results
            if r["similarity"] >= similarity_threshold
        ]

        # 4. Build cited context block for prompt augmentation
        context_parts = []
        for i, item in enumerate(filtered_results, start=1):
            source = item["metadata"].get("source_file", "unknown")
            chunk_idx = item["metadata"].get("chunk_index", 0)
            score = item["similarity"]

            header = f"--- [Citation {i} | Source: {source} | Chunk: {chunk_idx} | Relevance: {score:.2f}] ---"
            body = item["text"]
            context_parts.append(f"{header}\n{body}")

        context_block = "\n\n".join(context_parts)

        return {
            "query": query,
            "total_matches": len(filtered_results),
            "results": filtered_results,
            "context_block": context_block,
            "has_relevant_context": len(filtered_results) > 0
        }
