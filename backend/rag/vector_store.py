"""
Manages persistent vector storage and similarity retrieval using ChromaDB.
Stores:
- Unique chunk IDs
- Dense vector embeddings (384 dimensions)
- Raw document text
- Document metadata (source file, chunk index, etc.)
Configured with cosine distance ("hnsw:space": "cosine").
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings

from backend.config import CHROMA_DIR


class ProjectVectorStore:
    """
    Persistent ChromaDB vector store wrapper for project documents.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: str = "project_knowledge_base"
    ):
        """
        Initializes persistent ChromaDB client and gets or creates the collection.

        Args:
            persist_dir (str, optional): Folder path on disk where database files are saved.
                                         Defaults to `data/chroma_db`.
            collection_name (str): The name of the collection.
        """
        self.persist_dir = Path(persist_dir) if persist_dir else CHROMA_DIR
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        # Initialize persistent client pointing to local folder
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False)
        )

        # Create or retrieve collection configured with cosine similarity
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]]
    ) -> int:
        """
        Indexes document chunks and their corresponding embeddings into ChromaDB.

        Args:
            chunks (List[Dict[str, Any]]): List of chunk dictionaries from chunker.py.
            embeddings (List[List[float]]): List of 384-dim float vectors from embedder.py.

        Returns:
            int: Number of chunks successfully indexed.

        Raises:
            ValueError: If chunks and embeddings lengths do not match.
        """
        if not chunks:
            return 0

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Count mismatch: got {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            ids.append(chunk["chunk_id"])
            documents.append(chunk["text"])
            # ChromaDB metadata values must be str, int, float, or bool
            metadatas.append({
                "source_file": str(chunk.get("source_file", "unknown")),
                "chunk_index": int(chunk.get("chunk_index", 0)),
                "char_count": int(chunk.get("char_count", len(chunk["text"])))
            })

        # Use upsert so re-indexing an updated file updates existing chunks cleanly
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

        return len(ids)

    def search(
        self,
        query_embedding: List[float],
        n_results: int = 3,
        source_file: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Performs nearest-neighbor semantic search against the collection.

        Args:
            query_embedding (List[float]): 384-dim query vector from embedder.py.
            n_results (int): Number of top similar chunks to return (default: 3).
            source_file (str, optional): Restrict search to chunks from a single source file.

        Returns:
            List[Dict[str, Any]]: List of matching results sorted by similarity:
                - chunk_id (str)
                - text (str)
                - metadata (dict)
                - distance (float, lower = closer)
                - similarity (float, 0.0 to 1.0, higher = closer)
        """
        # Ensure we do not request more results than available in the collection
        total_items = self._collection.count()
        if total_items == 0:
            return []

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, total_items),
            "include": ["documents", "metadatas", "distances"],
        }
        if source_file:
            matching = self._collection.get(where={"source_file": source_file}, include=[])
            matched_count = len(matching.get("ids") or [])
            if matched_count == 0:
                return []
            query_kwargs["where"] = {"source_file": source_file}
            query_kwargs["n_results"] = min(n_results, matched_count)

        results = self._collection.query(**query_kwargs)

        formatted_results = []
        if not results["ids"] or not results["ids"][0]:
            return []

        ids = results["ids"][0]
        docs = results["documents"][0] if results.get("documents") else []
        metas = results["metadatas"][0] if results.get("metadatas") else []
        dists = results["distances"][0] if results.get("distances") else []

        for i in range(len(ids)):
            distance = dists[i] if i < len(dists) else 1.0
            # For cosine distance: distance is in [0, 2]; similarity is 1.0 - distance
            similarity = round(max(0.0, 1.0 - distance), 4)

            formatted_results.append({
                "chunk_id": ids[i],
                "text": docs[i] if i < len(docs) else "",
                "metadata": metas[i] if i < len(metas) else {},
                "distance": round(distance, 4),
                "similarity": similarity
            })

        return formatted_results

    def count(self) -> int:
        """Returns the total number of chunks currently stored in the collection."""
        return self._collection.count()

    def list_sources(self) -> List[str]:
        """Returns sorted unique source filenames indexed in the collection."""
        data = self._collection.get(include=["metadatas"])
        metas = data.get("metadatas") or []
        return sorted({
            str(m["source_file"])
            for m in metas
            if isinstance(m, dict) and m.get("source_file")
        })

    def delete_by_source(self, source_file: str) -> int:
        """Removes all indexed chunks originating from a specific source filename."""
        clean_name = (source_file or "").strip()
        if not clean_name:
            return 0
        existing = self._collection.get(where={"source_file": clean_name}, include=[])
        matched_ids = existing.get("ids") or []
        if matched_ids:
            self._collection.delete(ids=matched_ids)
        return len(matched_ids)

    def clear(self) -> None:
        """Deletes all items in the collection (useful for fresh resets)."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
