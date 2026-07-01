from pathlib import Path
from .embeddings import cosine, get_embedder
import json
import uuid


class LocalVectorStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = self._load()

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")

    def add(self, texts: list[str], metadatas: list[dict]) -> list[str]:
        vectors = get_embedder().encode(texts)
        ids = []
        for text, metadata, vector in zip(texts, metadatas, vectors):
            record_id = str(uuid.uuid4())
            ids.append(record_id)
            self.records.append(
                {
                    "id": record_id,
                    "text": text,
                    "metadata": metadata,
                    "embedding": vector.tolist(),
                }
            )
        self._save()
        return ids

    def query(self, text: str, top_k: int = 5, where: dict | None = None) -> list[dict]:
        query_vector = get_embedder().encode([text])[0]
        hits = []
        for record in self.records:
            if where and any(record["metadata"].get(k) != v for k, v in where.items()):
                continue
            score = cosine(query_vector, get_embedder().encode([record["text"]])[0])
            hit = {k: v for k, v in record.items() if k != "embedding"}
            hit["score"] = score
            hits.append(hit)
        return sorted(hits, key=lambda item: item["score"], reverse=True)[:top_k]

    def delete_document(self, document_id: str) -> int:
        before = len(self.records)
        self.records = [r for r in self.records if r["metadata"].get("document_id") != document_id]
        self._save()
        return before - len(self.records)

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for record in self.records:
            metadata = record["metadata"]
            document_id = metadata.get("document_id")
            docs.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "filename": metadata.get("filename"),
                    "chunks": 0,
                },
            )
            docs[document_id]["chunks"] += 1
        return list(docs.values())

