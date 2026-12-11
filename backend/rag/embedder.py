"""
Generates dense vector embeddings using Sentence Transformers (all-MiniLM-L6-v2).
Provides:
- Batch encoding for document chunks during indexing
- Single encoding for user questions during retrieval
- Normalized vectors (L2 norm) for fast dot-product cosine similarity
"""

from typing import List
from sentence_transformers import SentenceTransformer


class DocumentEmbedder:
    """
    Centralized wrapper for the Sentence Transformers embedding model.
    Loads model weights into memory ONCE during initialization.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the embedding model.

        Args:
            model_name (str): HuggingFace model identifier.
                              Defaults to 'all-MiniLM-L6-v2' (384 dimensions).
        """
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        # Use get_embedding_dimension or fallback for compatibility
        if hasattr(self._model, "get_embedding_dimension"):
            self.dimension = self._model.get_embedding_dimension()
        else:
            self.dimension = self._model.get_sentence_embedding_dimension()

    def embed_chunks(self, texts: List[str]) -> List[List[float]]:
        """
        Generates normalized vector embeddings for a list of document chunk texts.

        Args:
            texts (List[str]): List of chunk text strings.

        Returns:
            List[List[float]]: List of 384-dimensional float vectors.
        """
        if not texts:
            return []

        # Batch encoding is significantly faster than one-by-one encoding
        embeddings = self._model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Generates a normalized vector embedding for a single user query string.

        Args:
            query (str): The search query or question.
        Returns:
            List[float]: A single 384-dimensional float vector.
    Raises:
            ValueError: If query is empty or whitespace.
        """
        cleaned_query = query.strip() if query else ""
        if not cleaned_query:
            raise ValueError("Query cannot be empty for embedding generation.")

        embedding = self._model.encode(
            cleaned_query,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return embedding.tolist()
