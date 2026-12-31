from functools import lru_cache
import os

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


@lru_cache(maxsize=4)
def _get_qdrant_client(
    url: str | None,
    api_key: str | None,
    path: str,
) -> QdrantClient:
    if url:
        return QdrantClient(url=url, api_key=api_key, timeout=30)
    return QdrantClient(path=path)


class QdrantStorage:
    def __init__(
        self,
        url: str | None = None,
        collection: str = "docs",
        dim: int = 384,
        api_key: str | None = None,
        path: str | None = None,
    ):
        resolved_url = url or os.getenv("QDRANT_URL")
        resolved_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY")
        resolved_path = path or os.getenv("QDRANT_PATH", "./qdrant_storage")
        self.client = _get_qdrant_client(resolved_url, resolved_key, resolved_path)
        self.collection = collection

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert(self, ids, vectors, payloads):
        if not ids:
            return

        points = [
            PointStruct(
                id=ids[i],
                vector=vectors[i].tolist() if hasattr(vectors[i], "tolist") else vectors[i],
                payload=payloads[i],
            )
            for i in range(len(ids))
        ]

        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector, top_k: int = 5):
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        contexts = []
        sources: dict[str, None] = {}

        for r in results.points:
            payload = r.payload or {}
            text = payload.get("text", "")
            source = payload.get("source", "")

            if text:
                contexts.append(text)
                if source:
                    sources[source] = None

        return {"contexts": contexts, "sources": list(sources.keys())}