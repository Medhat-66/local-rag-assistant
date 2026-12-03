from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


def load_collection(settings):
    path = Path(settings.vector_store_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    if not (path / "pipeline_config.json").exists():
        raise FileNotFoundError(f"Vector store is not prepared at {path}. Run notebooks/rag_pipeline.ipynb first.")
    client = chromadb.PersistentClient(path=str(path))
    embedding = SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
    return client.get_collection(name=settings.collection_name, embedding_function=embedding)


def retrieve(collection, question: str, top_k: int) -> list[dict]:
    result = collection.query(query_texts=[question], n_results=top_k, include=["documents", "metadatas"])
    documents = (result.get("documents") or [[]])[0]
    metadata = (result.get("metadatas") or [[]])[0]
    matches = []
    for text, meta in zip(documents, metadata):
        meta = meta or {}
        source = meta.get("source", "unknown")
        page = meta.get("page", "n/a")
        chunk_id = meta.get("chunk_id", "unknown")
        matches.append({"text": text, "citation": f"{source} (page {page}, chunk {chunk_id})", "metadata": meta})
    return matches
